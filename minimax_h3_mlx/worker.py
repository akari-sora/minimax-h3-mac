"""One process, several clips: the command-line generator run once per request, its pipeline loaded once.

Each request is the argument list ``scripts/generate.py`` would get for that clip, parsed by the same parser and
run by the same ``generate_cli.main``. Only the first request loads the pipeline; later ones reuse it with its
streamed DiT (and resident blocks), its audio VAE and, if asked, its text-encoder layers kept loaded
(``MiniMaxH3Pipeline.set_keep_loaded``). Same graph, same weights: a clip's output is the file a single run
writes. A request whose process-level arguments (anything but the clip's own: prompt, seed, duration, output,
reference audio, profile file) differ from the first request's is refused, not run.

Protocol (``scripts/generate_worker.py``): one JSON object per line on stdin,
``{"argv": [...], "log": "clip.log"}``; the clip's output goes to ``log`` (both file descriptors, so native
messages too), ending with a ``peak memory footprint`` line in ``/usr/bin/time -l``'s format: the highest
footprint during that clip (what the kept parts hold included; macOS footprint intervals), or the process's lifetime
maximum where intervals are not available. One JSON line per request on stdout:
``{"n": 1, "rc": 0, "seconds": 6.1, "peak_bytes": ...}``, or ``{"n": 2, "rc": 2, "refused": "..."}``.
End of input ends the process.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback

# a clip's own arguments; everything else must equal the first request's. The canvas is per clip too: nothing a
# worker keeps depends on it (text encoder, DiT blocks and statics, both VAEs' weights)
PER_CLIP = frozenset({"prompt", "seed", "duration", "output", "ref_audio", "forward_profile_json", "ai_label",
                      "resolution", "width", "height", "aspect", "draft_resolution", "save_tail", "hold_tail",
                      "sharpen", "picture_prompt",
                      "dit_cache_mb"})  # the cache: set anew by every run, and empty between two forwards


def _rusage_v4():
    import ctypes

    class RusageInfoV4(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16), ("v", ctypes.c_uint64 * 35)]

    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    info = RusageInfoV4()
    if libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) != 0:  # RUSAGE_INFO_V4
        return None
    return info.v


def lifetime_peak_footprint() -> int | None:
    """``ri_lifetime_max_phys_footprint`` of this process (bytes), the figure ``/usr/bin/time -l`` prints."""
    try:
        v = _rusage_v4()
        return int(v[28]) if v is not None else None
    except Exception:
        return None


def reset_clip_peak() -> bool:
    """Start a new footprint interval (``proc_reset_footprint_interval``): the next ``clip_peak_footprint`` is the
    highest footprint since now, so each clip of a worker reports its own peak, not the process's lifetime one."""
    try:
        import ctypes

        return ctypes.CDLL("/usr/lib/libproc.dylib").proc_reset_footprint_interval(os.getpid()) == 0
    except Exception:
        return False


def clip_peak_footprint() -> int | None:
    """``ri_interval_max_phys_footprint`` (bytes): the peak since the last ``reset_clip_peak``."""
    try:
        v = _rusage_v4()
        return int(v[33]) if v is not None else None
    except Exception:
        return None


def process_arguments(args) -> dict:
    return {key: value for key, value in vars(args).items() if key not in PER_CLIP}


class Worker:
    def __init__(self, *, keep_text_encoder: bool = False, keep_video_vae: bool = False):
        import minimax_h3_mlx.pipeline as pipeline_module

        self.keep_text_encoder = bool(keep_text_encoder)
        self.keep_video_vae = bool(keep_video_vae)
        self.pipe = None
        self.loaded_args: dict | None = None
        cls = pipeline_module.MiniMaxH3Pipeline
        original = cls.from_pretrained.__func__
        worker = self

        def from_pretrained(klass, *args, **kwargs):
            if worker.pipe is None:
                worker.pipe = original(klass, *args, **kwargs)
                worker.pipe.set_keep_loaded(dit=True, audio_vae=True, text_encoder=worker.keep_text_encoder,
                                            video_vae=worker.keep_video_vae)
            return worker.pipe

        cls.from_pretrained = classmethod(from_pretrained)

    def run(self, argv: list[str]) -> tuple[int, str | None]:
        """Run one clip. Returns ``(exit code, refusal or None)``."""
        from minimax_h3_mlx import generate_cli

        try:
            args = generate_cli.parse_args(argv)
        except SystemExit as exc:
            return int(exc.code or 2), "arguments rejected by the parser"
        process = process_arguments(args)
        if self.loaded_args is None:
            self.loaded_args = process
        elif process != self.loaded_args:
            changed = sorted(k for k in process if process[k] != self.loaded_args.get(k))
            return 2, f"process-level arguments differ from the loaded pipeline's: {', '.join(changed)}"
        try:
            code = int(generate_cli.main(argv) or 0)
            if code == 2 and self.pipe is None:  # refused before it set or loaded anything: the next clip may differ
                self.loaded_args = None
            return code, None
        except SystemExit as exc:
            if isinstance(exc.code, str):
                print(exc.code, file=sys.stderr, flush=True)
                return 1, None
            return int(exc.code or 0), None
        except Exception:
            traceback.print_exc()
            return 1, None


def run_logged(worker: "Worker", argv: list[str], log: str | None) -> dict:
    """Run one clip with its output in ``log`` (both file descriptors); the reply dict for the client."""
    # the clip's output never reaches the reply channel: its log file, or this process's stderr
    sys.stdout.flush(), sys.stderr.flush()
    saved = (os.dup(1), os.dup(2))
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644) if log else os.dup(2)
    os.dup2(fd, 1), os.dup2(fd, 2)
    os.close(fd)
    # Python-level writes too (sys.stdout may not be fd 1, e.g. under a capturing test runner)
    py_out, py_err = sys.stdout, sys.stderr
    clip_log = os.fdopen(os.dup(1), "w", buffering=1)
    sys.stdout = sys.stderr = clip_log
    started = time.perf_counter()
    interval = reset_clip_peak()
    try:
        rc, refused = worker.run(list(argv))
        seconds = time.perf_counter() - started
        # this clip's own peak (the kept parts included); the lifetime figure where intervals are not available
        peak = (clip_peak_footprint() if interval else None) or lifetime_peak_footprint()
        if refused:
            print(f"refused: {refused}", file=sys.stderr, flush=True)
        elif peak is not None:
            print(f"{seconds:13.2f} real\n{peak:20d}  peak memory footprint", flush=True)
    finally:
        clip_log.flush()
        sys.stdout, sys.stderr = py_out, py_err
        clip_log.close()
        os.dup2(saved[0], 1), os.dup2(saved[1], 2)
        os.close(saved[0]), os.close(saved[1])
    out = {"rc": rc, "seconds": round(seconds, 3)}
    if refused:
        out["refused"] = refused
    elif peak is not None:
        out["peak_bytes"] = peak
    return out


def serve(stdin=None, stdout=None, *, keep_text_encoder: bool = False, keep_video_vae: bool = False) -> int:
    stdin = stdin or sys.stdin
    reply = os.fdopen(os.dup(1), "w", buffering=1) if stdout is None else stdout
    worker = Worker(keep_text_encoder=keep_text_encoder, keep_video_vae=keep_video_vae)
    for n, line in enumerate(stdin, 1):
        if not line.strip():
            continue
        request = json.loads(line)
        out = {"n": n, **run_logged(worker, request["argv"], request.get("log"))}
        reply.write(json.dumps(out) + "\n")
        reply.flush()
    return 0
