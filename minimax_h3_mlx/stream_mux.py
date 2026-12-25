"""Stream decoded video into ffmpeg while the VAE is still decoding (``--stream-mux``).

The one-shot route decodes every frame, post-processes all of them on the CPU and only then
starts ffmpeg with the whole raw stream on stdin, so the CPU conversion and the x264 encode run after
the GPU has finished. Here ffmpeg starts as soon as the audio is decoded, with the **same argv**
(built by :func:`minimax_h3_mlx.media.mp4_command`) and the same WAV, and each temporal chunk of
frames is converted and written to its stdin by a worker thread while the GPU decodes the next one.

Why the MP4 is byte-identical:

* ffmpeg reads the same bytes on stdin, only split into several writes; the rawvideo demuxer
  cuts packets by frame size and x264's output does not depend on arrival timing.
* The float -> uint8 conversion is the same element-wise NumPy arithmetic as
  ``MiniMaxH3Pipeline._decode_video`` (``x * std + mean``, clip to [0, 1], ``x * 255 + 0.5``,
  truncate), applied per chunk in channels-last layout, which only changes where each value lands.
* The WAV is fitted to the picture's length (:func:`minimax_h3_mlx.media.fit_sound`), which needs the frame
  count up front; it is derived from the latent geometry and checked against the frames actually written. A mismatch (or any ffmpeg failure) is reported
  by :meth:`StreamMux.finish`, and the caller falls back to the one-shot mux with the full video,
  which this class assembles as it goes.

The WAV and the MP4 are written under hidden temporary names next to ``output`` (same folder, so the rename is
atomic) and take their real names only when :meth:`StreamMux.finish` succeeds. An error, an out-of-memory exit or
Ctrl-C removes the temporary files and leaves any earlier clip of the same name untouched. The container does not
record file names, so the bytes are the same as writing to ``output`` directly.
"""

from __future__ import annotations

import os
import queue
import subprocess
import threading
import weakref
from pathlib import Path

import numpy as np

from .media import fit_sound, mp4_command, save_wav

_STOP = object()


def _discard(process_box: list, paths: tuple[Path, ...]) -> None:
    """Stop ffmpeg if it still runs and remove the temporary files (error paths and interpreter exit)."""
    process = process_box[0]
    if process is not None and process.poll() is None:
        process.kill()
        process.wait()
    for path in paths:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def frames_to_uint8(frames_cl: np.ndarray, pixel_mean: np.ndarray, pixel_std: np.ndarray) -> np.ndarray:
    """``(1, F, H, W, 3)`` float32 decoder output (ImageNet-normalized) -> ``(F, H, W, 3)`` uint8.

    Element for element the arithmetic of ``MiniMaxH3Pipeline._decode_video``; only the layout the
    per-channel constants broadcast over differs (channels last here, channels first there).
    """
    mean = np.asarray(pixel_mean, np.float32).reshape(1, 1, 1, 1, 3)
    std = np.asarray(pixel_std, np.float32).reshape(1, 1, 1, 1, 3)
    frames = frames_cl * std + mean
    frames = np.clip(frames, 0.0, 1.0)[0]
    return (frames * 255.0 + 0.5).astype(np.uint8)


class StreamMux:
    """One streamed MP4: ``begin`` (WAV + ffmpeg), ``push`` float chunks, ``wait_video``, ``finish``.

    ``push`` only enqueues; a single worker thread converts and writes chunks in order, so the GPU
    thread never waits on the CPU conversion or the pipe. The worker also keeps every uint8 chunk and
    joins them into the whole clip once the last one is written (while ffmpeg encodes the tail), so
    the pipeline returns exactly the video the one-shot route would.
    """

    def __init__(self, output: str | Path, ffmpeg: str, fps: int, crf: int = 18, sharpen: float | None = None):
        self.output = Path(output)
        self.ffmpeg = str(ffmpeg)
        self.fps = int(fps)
        self.crf = int(crf)
        self.sharpen = sharpen
        self.started = False
        self.video: np.ndarray | None = None
        self.frames_written = 0
        self._expected_frames = 0
        self._shape: tuple[int, int] = (0, 0)
        self._process: subprocess.Popen | None = None
        self._queue: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr = bytearray()
        self._error: str | None = None
        self._pixel = (None, None)
        self._chunks: list[np.ndarray] = []
        stem = f".{self.output.name}.{os.getpid()}.partial"
        self._partial_mp4 = self.output.with_name(stem + self.output.suffix)
        self._partial_wav = self.output.with_name(stem + ".wav")
        self._process_box: list = [None]
        self._discard = weakref.finalize(self, _discard, self._process_box, (self._partial_mp4, self._partial_wav))

    # -- producer side (pipeline thread) -------------------------------------------------------

    def begin(self, audio: np.ndarray, sample_rate: int, frames: int, height: int, width: int,
              pixel_mean, pixel_std) -> None:
        """Write the WAV and start ffmpeg for a ``frames`` x ``height`` x ``width`` clip (temporary names)."""
        audio_path = self._partial_wav
        save_wav(audio_path, fit_sound(audio, int(frames), self.fps, int(sample_rate)), sample_rate)
        self._expected_frames = int(frames)
        self._shape = (int(height), int(width))
        self._pixel = (np.asarray(pixel_mean, np.float32), np.asarray(pixel_std, np.float32))
        cmd = mp4_command(self.ffmpeg, self._partial_mp4, width=int(width), height=int(height), fps=self.fps,
                          audio_path=audio_path, crf=self.crf, sharpen=self.sharpen)
        self._process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.PIPE)
        self._process_box[0] = self._process
        self._stderr_thread = threading.Thread(target=self._drain_stderr, name="h3-mux-stderr", daemon=True)
        self._stderr_thread.start()
        self._worker = threading.Thread(target=self._run, name="h3-mux-writer", daemon=True)
        self._worker.start()
        self.started = True

    def push(self, frames_cl: np.ndarray) -> None:
        """Queue ``(1, F, H, W, 3)`` float32 decoder frames, or ``(F, H, W, 3)`` uint8 frames already converted
        (final, in clip order)."""
        self._queue.put(frames_cl)

    def wait_video(self) -> np.ndarray:
        """Block until every pushed chunk is converted and written; the whole uint8 clip."""
        self._queue.put(_STOP)
        if self._worker is not None:
            self._worker.join()
            self._worker = None
        return self.video

    def finish(self) -> Path:
        """Wait for ffmpeg and give the WAV and MP4 their real names; raise ``RuntimeError`` (temporary files
        removed, earlier files kept) if the stream differed from the plan or failed."""
        try:
            if self._worker is not None:
                self.wait_video()
            returncode = self._process.wait() if self._process is not None else -1
            if self._stderr_thread is not None:
                self._stderr_thread.join()
            if self._error is None and self.frames_written != self._expected_frames:
                self._error = f"streamed {self.frames_written} frames, planned {self._expected_frames}"
            if self._error is None and returncode != 0:
                self._error = f"ffmpeg failed: {bytes(self._stderr).decode(errors='replace')[:500]}"
            if self._error is not None:
                raise RuntimeError(self._error)
            os.replace(self._partial_wav, self.output.with_suffix(".wav"))
            os.replace(self._partial_mp4, self.output)
        except BaseException:
            self._discard()
            raise
        self._discard.detach()
        return self.output

    def abort(self) -> None:
        """Stop ffmpeg without waiting for the stream and remove the temporary files (error paths)."""
        if self._process is not None and self._process.poll() is None:
            self._process.kill()
        if self._worker is not None:
            self._queue.put(_STOP)
            self._worker.join(timeout=10)
            self._worker = None
        self._discard()

    # -- worker side ---------------------------------------------------------------------------

    def _drain_stderr(self) -> None:
        stream = self._process.stderr
        for chunk in iter(lambda: stream.read(4096), b""):
            self._stderr += chunk

    def _run(self) -> None:
        # Whatever happens, stdin is closed at the end (so ffmpeg exits and finish() cannot hang) and
        # the converted chunks are joined into the clip; any failure is recorded for finish().
        mean, std = self._pixel
        pipe_open = True
        converted_all = True
        try:
            while True:
                item = self._queue.get()
                if item is _STOP:
                    break
                try:
                    # decoded chunks can arrive as strided views; the pipe needs C order. uint8 chunks were
                    # converted on the GPU already (--video-vae-gpu-post)
                    frames = np.ascontiguousarray(item if item.dtype == np.uint8 else frames_to_uint8(item, mean, std))
                except Exception as exc:  # pragma: no cover - defensive
                    converted_all = False
                    pipe_open = self._fail(f"frame conversion failed: {type(exc).__name__}: {exc}", pipe_open)
                    continue
                if frames.ndim != 4 or frames.shape[1:] != (*self._shape, 3):
                    converted_all = False
                    pipe_open = self._fail(f"streamed frames {frames.shape[1:]} differ from the planned "
                                           f"{(*self._shape, 3)}", pipe_open)
                    continue
                self._chunks.append(frames)
                self.frames_written += frames.shape[0]
                if pipe_open:
                    try:
                        self._process.stdin.write(memoryview(frames).cast("B"))
                    except (BrokenPipeError, OSError) as exc:
                        pipe_open = self._fail(f"ffmpeg pipe closed: {exc}", pipe_open)
        except BaseException as exc:  # pragma: no cover - defensive
            converted_all = False
            self._fail(f"stream writer failed: {type(exc).__name__}: {exc}", pipe_open)
        finally:
            try:
                self._process.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            if self._chunks and converted_all:
                self.video = self._chunks[0] if len(self._chunks) == 1 else np.concatenate(self._chunks)
            self._chunks = []

    def _fail(self, message: str, pipe_open: bool) -> bool:
        """Record the first failure and stop feeding ffmpeg (its output is discarded by finish())."""
        if self._error is None:
            self._error = message
        if pipe_open and self._process is not None and self._process.poll() is None:
            self._process.kill()
        return False
