"""--ai-label: the AI-generated marker changes container bytes only.

- Off by default: the CLI namespace of every existing command line has no ``ai_label`` key and generation runs the
  same writes as before, so the reference fox clip (examples/m6-24gb-fox-fast, sha256 d18ea0d1...) is untouched.
- On: the labelled MP4 decodes to the same video and audio (whole-stream md5 and every packet's md5), the comment
  and the XMP read back, labelling twice gives the same bytes, and chunk offsets move when moov sits before mdat.
- PNG, JPEG and WAV keep their pixels and samples.

CPU and ffmpeg only (no MLX, no GPU, no network). Run: python -m pytest tests/test_ai_label.py
"""
from __future__ import annotations

import hashlib
import os
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx import ai_label  # noqa: E402
from minimax_h3_mlx import media  # noqa: E402

FOX = ROOT / "examples" / "m6-24gb-fox-fast" / "fox-864x480-fast.mp4"
FOX_SHA256 = "d18ea0d14f0af0f099f8c979c399f5d11220a3908fe7091e47452096dd196af2"
FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="decoding the MP4 needs ffmpeg on PATH")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ffmpeg_out(*args: str) -> str:
    return subprocess.run([FFMPEG, "-nostdin", "-v", "error", *args], check=True, capture_output=True,
                          text=True).stdout


def decoded(path: Path) -> dict[str, str]:
    """md5 of the decoded video and audio streams, and of every packet as stored (stream copy)."""
    packets = [line for line in ffmpeg_out("-i", str(path), "-map", "0", "-c", "copy", "-f", "framemd5", "-")
               .splitlines() if not line.startswith("#")]
    return {
        "video": ffmpeg_out("-i", str(path), "-map", "0:v", "-f", "md5", "-").strip(),
        "audio": ffmpeg_out("-i", str(path), "-map", "0:a", "-f", "md5", "-").strip(),
        "packets": hashlib.sha256("\n".join(packets).encode()).hexdigest(),
        "count": str(len(packets)),
    }


def ffmpeg_comment(path: Path) -> str | None:
    for line in ffmpeg_out("-i", str(path), "-f", "ffmetadata", "-").splitlines():
        if line.startswith("comment="):
            return line.split("=", 1)[1]
    return None


def synthetic_clip(path: Path) -> Path:
    """A short stereo clip through media.save_mp4, the writer generation uses."""
    rng = np.random.default_rng(7)
    video = rng.integers(0, 256, size=(25, 48, 64, 3), dtype=np.uint8)
    t = np.arange(round(25 / 24 * 32000)) / 32000
    audio = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 660 * t)]).astype(np.float32) * 0.3
    return media.save_mp4(path, video, 24, audio, 32000, ffmpeg=FFMPEG)


def assert_same_streams(before: Path, after: Path) -> None:
    assert sha256(before) != sha256(after)
    assert decoded(before) == decoded(after)
    assert ffmpeg_comment(before) is None or ffmpeg_comment(before) != ai_label.LABEL
    assert ffmpeg_comment(after) == ai_label.LABEL
    info = ai_label.read_label(after)
    assert info == {"format": "mp4", "comment": ai_label.LABEL, "xmp_source_type": ai_label.DIGITAL_SOURCE_TYPE}


# --- off by default ---------------------------------------------------------------------------------------------


def test_reference_fox_clip_is_the_published_one():
    assert sha256(FOX) == FOX_SHA256
    assert ai_label.read_label(FOX)["comment"] is None


def test_cli_namespace_has_no_ai_label_unless_given():
    from minimax_h3_mlx import generate_cli as g

    base = ["A fox runs through a forest.", "--checkpoint", "models/MiniMax-H3/FL2VA"]
    assert "ai_label" not in vars(g.parse_args(base, env={}))
    assert vars(g.parse_args(base + ["--ai-label"], env={}))["ai_label"] is True
    assert vars(g.parse_args(base + ["--audio-only", "--ai-label", "-o", "line.wav"], env={}))["ai_label"] is True
    with pytest.raises(SystemExit):
        g.parse_args(base + ["--ai-label", "-o", "clip.mkv"], env={})


def test_the_worker_takes_the_flag_per_clip():
    from minimax_h3_mlx import worker  # standard library only at import

    assert "ai_label" in worker.PER_CLIP  # a batch may mix labelled and plain clips


def test_the_image_cli_reports_a_labelling_failure_and_exits_75():
    text = (Path(__file__).resolve().parents[1] / "minimax_h3_mlx" / "image_cli.py").read_text()
    assert "except (OSError, LabelError) as exc:" in text and "return 75 if label_errors else 0" in text


# The real CLI with a stand-in for the model, in its own process because main() sets process-wide switches.
_GENERATE = """
import sys
from types import SimpleNamespace
import mlx.core as mx
mx.set_default_device(mx.cpu)
import numpy as np
from minimax_h3_mlx import ai_label, generate_cli, pipeline

video = np.zeros((25, 48, 64, 3), np.uint8)
audio = np.full((2, 33333), 0.1, np.float32)

class Pipe:
    _audio_config = SimpleNamespace(sampling_rate=32000)
    def __call__(self, prompt, video_sink=None, **kwargs):
        if video_sink is not None:
            video_sink.begin(audio, 32000, len(video), 48, 64, [0.0] * 3, [1.0] * 3)
            video_sink.push(video)
            video_sink.wait_video()
        return SimpleNamespace(video=video, audio=audio, fps=24, sample_rate=32000, seconds_per_step=0.0,
                               total_seconds=0.0, block_cache_stats=None)

pipeline.MiniMaxH3Pipeline.from_pretrained = lambda *args, **kwargs: Pipe()
broken, label_file = sys.argv[1], ai_label.label_file

def label(path, *args):
    if broken and str(path).endswith(broken):
        raise ai_label.LabelError("stand-in failure")
    return label_file(path, *args)

ai_label.label_file = label
raise SystemExit(generate_cli.main(sys.argv[2:]))
"""


def generate(tmp_path: Path, *flags: str, broken: str = "") -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", _GENERATE, broken, "A fox.", "-c", "none", "--ffmpeg", FFMPEG,
                           "-o", str(tmp_path / "clip.mp4"), *flags], cwd=tmp_path, capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(ROOT)}, timeout=120)


@needs_ffmpeg
@pytest.mark.parametrize("mux", [[], ["--stream-mux"]])
def test_the_wav_beside_the_mp4_is_marked_too(tmp_path, mux):
    mp4, wav = tmp_path / "clip.mp4", tmp_path / "clip.wav"
    done = generate(tmp_path, *mux)
    assert done.returncode == 0, done.stderr
    assert ai_label.read_label(mp4)["comment"] is None and ai_label.read_label(wav)["comment"] is None
    plain, samples = decoded(mp4), wav_frames(wav)
    done = generate(tmp_path, *mux, "--ai-label")
    assert done.returncode == 0 and "marked 2 file(s)" in done.stdout, done.stderr
    assert ai_label.read_label(mp4)["comment"] == ai_label.read_label(wav)["comment"] == ai_label.LABEL
    assert decoded(mp4) == plain and wav_frames(wav) == samples


@needs_ffmpeg
def test_your_own_recording_is_not_marked_as_ai_generated(tmp_path):
    recording = tmp_path / "me.wav"
    media.save_wav(recording, np.full((2, 40000), 0.2, np.float32), 32000)
    before = recording.read_bytes()
    done = generate(tmp_path, "--ai-label", "--drive-audio", str(recording))
    assert done.returncode == 0 and "marked 1 file(s)" in done.stdout, done.stderr
    assert ai_label.read_label(tmp_path / "clip.mp4")["comment"] == ai_label.LABEL
    assert ai_label.read_label(tmp_path / "clip.wav")["comment"] is None and recording.read_bytes() == before


@needs_ffmpeg
@pytest.mark.parametrize("broken, other", [(".mp4", ".wav"), (".wav", ".mp4")])
def test_a_label_that_fails_names_its_file_and_the_other_is_marked(tmp_path, broken, other):
    done = generate(tmp_path, "--ai-label", broken=broken)
    assert done.returncode == 75 and "marked 1 file(s)" in done.stdout
    assert f"{tmp_path / 'clip'}{broken} is NOT labelled" in done.stderr
    assert ai_label.read_label(tmp_path / f"clip{other}")["comment"] == ai_label.LABEL


def test_preset_command_carries_the_flag_only_when_given():
    from minimax_h3_mlx import generate_cli as g

    _, plain = g.resolve_args(["A fox.", "--preset", "fast-24gb", "--print-argv"], env={})
    _, labelled = g.resolve_args(["A fox.", "--preset", "fast-24gb", "--print-argv", "--ai-label"], env={})
    assert "--ai-label" not in plain.argv
    assert labelled.argv.count("--ai-label") == 1
    assert [a for a in labelled.argv if a != "--ai-label"] == plain.argv


# --- MP4 --------------------------------------------------------------------------------------------------------


@needs_ffmpeg
def test_fox_clip_label_changes_container_bytes_only(tmp_path):
    copy = tmp_path / "fox.mp4"
    shutil.copyfile(FOX, copy)
    assert ai_label.label_file(copy) == "mp4"
    assert_same_streams(FOX, copy)
    assert sha256(FOX) == FOX_SHA256
    again = tmp_path / "again.mp4"
    shutil.copyfile(copy, again)
    ai_label.label_file(again)
    assert again.read_bytes() == copy.read_bytes()


@needs_ffmpeg
def test_synthetic_clip_from_save_mp4(tmp_path):
    clip = synthetic_clip(tmp_path / "clip.mp4")
    plain = tmp_path / "plain.mp4"
    shutil.copyfile(clip, plain)
    ai_label.label_file(clip)
    assert_same_streams(plain, clip)


@needs_ffmpeg
def test_moov_before_mdat_moves_chunk_offsets(tmp_path):
    clip = synthetic_clip(tmp_path / "clip.mp4")
    fast = tmp_path / "fast.mp4"
    subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-i", str(clip), "-map", "0", "-c", "copy", "-movflags",
                    "+faststart", str(fast)], check=True)
    kinds = [k for k, *_ in ai_label._boxes(fast.read_bytes(), 0, fast.stat().st_size)]
    assert kinds.index(b"moov") < kinds.index(b"mdat")
    labelled = tmp_path / "labelled.mp4"
    shutil.copyfile(fast, labelled)
    ai_label.label_file(labelled)
    assert_same_streams(fast, labelled)


def test_foreign_xmp_in_an_mp4_is_refused():
    ftyp = ai_label._box(b"ftyp", b"isom" + bytes(4) + b"isom")
    moov = ai_label._box(b"moov", ai_label._box(b"mvhd", bytes(100)))
    foreign = struct.pack(">I4s", 8 + 16 + 5, b"uuid") + ai_label.XMP_UUID + b"<x/>\n"
    with pytest.raises(ai_label.LabelError):
        ai_label.label_mp4_bytes(ftyp + moov + foreign)
    labelled = ai_label.label_mp4_bytes(ftyp + moov)
    assert ai_label.label_mp4_bytes(labelled) == labelled


def test_fragmented_mp4_is_refused():
    ftyp = ai_label._box(b"ftyp", b"isom" + bytes(4) + b"isom")
    moov = ai_label._box(b"moov", ai_label._box(b"mvex", b""))
    with pytest.raises(ai_label.LabelError):
        ai_label.label_mp4_bytes(ftyp + moov + ai_label._box(b"moof", b"") + ai_label._box(b"mdat", b"x"))


# --- PNG, JPEG, WAV ---------------------------------------------------------------------------------------------


def png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    out, pos = [], 8
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos:pos + 4])
        out.append((data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]))
        pos += 12 + n
    return out


def test_png_keeps_pixels_and_image_data(tmp_path):
    from PIL import Image

    pixels = np.random.default_rng(3).integers(0, 256, size=(40, 56, 3), dtype=np.uint8)
    out = tmp_path / "pic.png"
    Image.fromarray(pixels).save(out)  # what image_cli writes
    before = out.read_bytes()
    ai_label.label_file(out)
    after = out.read_bytes()
    assert before != after
    assert [c for c in png_chunks(before) if c[0] == b"IDAT"] == [c for c in png_chunks(after) if c[0] == b"IDAT"]
    with Image.open(out) as im:
        assert np.array_equal(np.asarray(im), pixels)
        assert im.text["Comment"] == ai_label.LABEL
        assert ai_label.DIGITAL_SOURCE_TYPE in im.info["XML:com.adobe.xmp"]
    assert ai_label.read_label(out)["xmp_source_type"] == ai_label.DIGITAL_SOURCE_TYPE
    ai_label.label_file(out)
    assert out.read_bytes() == after


def test_png_with_a_foreign_xmp_is_refused(tmp_path):
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    info.add_itxt("XML:com.adobe.xmp", "<x:xmpmeta xmlns:x='adobe:ns:meta/'/>")
    out = tmp_path / "pic.png"
    Image.new("RGB", (8, 8)).save(out, pnginfo=info)
    with pytest.raises(ai_label.LabelError):
        ai_label.label_file(out)


def test_jpeg_keeps_pixels(tmp_path):
    from PIL import Image

    pixels = np.random.default_rng(5).integers(0, 256, size=(32, 48, 3), dtype=np.uint8)
    out = tmp_path / "pic.jpg"
    Image.fromarray(pixels).save(out)
    with Image.open(out) as im:
        before = np.asarray(im).copy()
    ai_label.label_file(out)
    with Image.open(out) as im:
        assert np.array_equal(np.asarray(im), before)
        assert im.info.get("comment") == ai_label.LABEL.encode()
    assert ai_label.read_label(out) == {"format": "jpeg", "comment": ai_label.LABEL,
                                        "xmp_source_type": ai_label.DIGITAL_SOURCE_TYPE}
    once = out.read_bytes()
    ai_label.label_file(out)
    assert out.read_bytes() == once


def wav_frames(path: Path) -> tuple[tuple, bytes]:
    with wave.open(str(path), "rb") as fh:
        return fh.getparams(), fh.readframes(fh.getnframes())


def test_wav_keeps_samples(tmp_path):
    out = tmp_path / "line.wav"
    audio = np.random.default_rng(9).uniform(-0.5, 0.5, size=(2, 3201)).astype(np.float32)
    media.save_wav(out, audio, 32000)  # what --audio-only writes
    before = wav_frames(out)
    ai_label.label_file(out)
    assert wav_frames(out) == before
    assert ai_label.read_label(out)["comment"] == ai_label.LABEL
    if FFMPEG:
        assert ffmpeg_comment(out) == ai_label.LABEL
    once = out.read_bytes()
    ai_label.label_file(out)
    assert out.read_bytes() == once


@needs_ffmpeg
def test_wav_written_by_ffmpeg_keeps_its_other_info(tmp_path):
    src = tmp_path / "src.wav"
    media.save_wav(src, np.zeros((1, 800), dtype=np.float32), 16000)
    out = tmp_path / "ff.wav"
    subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-i", str(src), "-metadata", "title=line",
                    "-c", "pcm_s16le", str(out)], check=True)
    before = wav_frames(out)
    ai_label.label_file(out)
    assert wav_frames(out) == before
    meta = ffmpeg_out("-i", str(out), "-f", "ffmetadata", "-")
    assert "title=line" in meta and f"comment={ai_label.LABEL}" in meta


def test_unknown_format_is_refused(tmp_path):
    out = tmp_path / "clip.webm"
    out.write_bytes(b"\x1a\x45\xdf\xa3" + bytes(40))
    with pytest.raises(ai_label.LabelError):
        ai_label.label_file(out)
    assert out.read_bytes() == b"\x1a\x45\xdf\xa3" + bytes(40)


def test_module_cli_check_and_label(tmp_path, capsys):
    from PIL import Image

    out = tmp_path / "pic.png"
    Image.new("RGB", (4, 4)).save(out)
    assert ai_label.main([str(out)]) == 0
    assert ai_label.main(["--check", str(out)]) == 0
    assert ai_label.LABEL in capsys.readouterr().out


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
