"""``--audio-loudness-lufs``: BS.1770 loudness, the true-peak ceiling, the gain limit, and an untouched default path."""
from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from minimax_h3_mlx.audio_vae import AudioVAE, AudioVAEConfig
from minimax_h3_mlx.loudness import integrated_loudness, loudness_gain, true_peak_db
from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline
from test_low_memory_init import write_metadata

RATE = 32000


def sine(amplitude: float, seconds: float = 5.0, hz: float = 997.0) -> np.ndarray:
    t = np.arange(int(RATE * seconds)) / RATE
    s = amplitude * np.sin(2 * np.pi * hz * t)
    return np.stack([s, s]).astype(np.float32)


def test_sine_reads_its_level() -> None:
    # BS.1770: a 997 Hz sine at A dBFS in both channels reads A LUFS; in one channel A - 3.01
    for amplitude in (1.0, 0.1, 0.01):
        expected = 20 * math.log10(amplitude)
        both = integrated_loudness(sine(amplitude), RATE)
        one = integrated_loudness(sine(amplitude) * np.array([[1.0], [0.0]], np.float32), RATE)
        assert abs(both - expected) < 0.1, (amplitude, both)
        assert abs(one - (expected - 3.01)) < 0.1, (amplitude, one)


def test_gain_lands_on_target() -> None:
    audio = sine(0.05)  # about -26 LUFS
    gain = loudness_gain(audio, RATE, target_lufs=-16.0, ceiling_db=-1.0)
    assert not gain.peak_limited
    out = audio * np.float32(gain.gain)
    assert abs(integrated_loudness(out, RATE) - (-16.0)) < 0.5


def test_true_peak_ceiling_holds() -> None:
    rng = np.random.default_rng(0)
    audio = (0.01 * rng.standard_normal((2, RATE * 4))).astype(np.float32)
    audio[:, RATE] = 0.9  # one spike: loud peak, quiet programme
    gain = loudness_gain(audio, RATE, target_lufs=-10.0, ceiling_db=-1.0)
    assert gain.peak_limited
    out = audio * np.float32(gain.gain)
    assert true_peak_db(out) <= -1.0 + 1e-3, true_peak_db(out)
    assert integrated_loudness(out, RATE) < -10.0
    # silence: no blocks pass the gates, so no gain
    assert loudness_gain(np.zeros((2, RATE), np.float32), RATE, -16.0).gain_db == 0.0


def test_a_limit_stops_the_gain_and_the_log_line_says_so() -> None:
    quiet = sine(0.003)  # about -50.4 LUFS: -16 LUFS takes +34.4 dB
    free = loudness_gain(quiet, RATE, -16.0)
    assert 34.0 < free.gain_db < 35.0 and not free.gain_limited and "maximum gain" not in free.describe()
    limited = loudness_gain(quiet, RATE, -16.0, max_gain_db=20.0)
    assert limited.gain_db == 20.0 and limited.gain_limited and not limited.peak_limited
    assert "gain +20.00 dB, limited to the +20.0 dB maximum gain -> -30.44 LUFS" in limited.describe(), limited.describe()

    # a limit that the gain does not reach changes nothing, for a clip that is raised and for one that is lowered
    for amplitude in (0.05, 0.9):
        audio = sine(amplitude)
        assert loudness_gain(audio, RATE, -16.0, max_gain_db=20.0).gain_db == loudness_gain(audio, RATE, -16.0).gain_db
    lowered = loudness_gain(sine(0.9), RATE, -16.0, max_gain_db=0.0)  # a limit on raising never stops lowering
    assert lowered.gain_db == loudness_gain(sine(0.9), RATE, -16.0).gain_db < -14.0 and not lowered.gain_limited

    # the lower of the two limits decides, and the log line names that one
    spike = sine(0.003)
    spike[:, RATE] = 0.2  # the ceiling allows about +13 dB
    ceiling = loudness_gain(spike, RATE, -16.0, max_gain_db=20.0)
    assert ceiling.peak_limited and not ceiling.gain_limited and "dBTP ceiling" in ceiling.describe()
    limit = loudness_gain(spike, RATE, -16.0, max_gain_db=6.0)
    assert limit.gain_db == 6.0 and limit.gain_limited and not limit.peak_limited
    assert "maximum gain" in limit.describe() and "dBTP ceiling" not in limit.describe()


def tiny_audio_vae() -> AudioVAE:
    cfg = AudioVAEConfig(
        encoder_dim=8, encoder_rates=(4, 4), latent_dim=64, latent_channels=8, num_attention_heads=2,
        decoder_dim=32, decoder_rates=(4, 4), decoder_kernel_sizes=(8, 8), resblock_kernel_sizes=(3, 7),
        resblock_dilation_sizes=((1, 3), (1, 3)), sampling_rate=RATE,
        latents_mean=(0.0,) * 8, latents_std=(1.0,) * 8,
    )
    mx.random.seed(0)
    vae = AudioVAE(cfg)
    mx.eval(vae.parameters())
    return vae


def test_switch_off_is_bit_identical_and_on_scales_before_the_clamp() -> None:
    vae = tiny_audio_vae()
    pipe = MiniMaxH3Pipeline(None, None, None, vae)
    pipe._audio_config = vae.config
    num_latents = RATE // 16  # 1 s of audio
    rows = (mx.random.normal((2 * num_latents, 8)) * 4.0).astype(mx.float32)

    latents = rows.reshape(2, num_latents, 8).transpose(0, 2, 1)
    stock = np.array(vae.decode(latents))[:, 0, :].astype(np.float32)
    off = pipe._decode_audio(rows, num_latents)
    assert np.array_equal(off, stock)

    raw = np.array(vae.decode(latents, clamp=False))[:, 0, :]
    assert np.array_equal(np.clip(raw, -1.0, 1.0), stock)

    pipe._audio_loudness_lufs = -30.0
    pipe._audio_true_peak_db = -1.0
    on = pipe._decode_audio(rows, num_latents)
    gain = loudness_gain(raw, RATE, -30.0, -1.0)
    assert np.allclose(on, np.clip(raw * np.float32(gain.gain), -1.0, 1.0))
    assert not gain.peak_limited
    assert abs(integrated_loudness(on, RATE) + 30.0) < 0.5

    # --audio-loudness-max-gain-db reaches the decode: this clip needs a gain above the limit
    needed = loudness_gain(raw, RATE, -1.0, 60.0).gain_db
    pipe._audio_loudness_lufs, pipe._audio_true_peak_db = -1.0, 60.0
    pipe._audio_loudness_max_gain_db = needed - 3.0
    held = pipe._decode_audio(rows, num_latents)
    assert np.allclose(held, np.clip(raw * np.float32(10 ** ((needed - 3.0) / 20)), -1.0, 1.0))


# The real CLI and loader up to the first denoising step, in its own process: main() sets process-wide switches.
_HAND_OVER = """
import sys
import mlx.core as mx
mx.set_default_device(mx.cpu)
from minimax_h3_mlx import generate_cli, load, pipeline, streaming, text_encoder

def start(self, prompt, **kwargs):
    print("GOT", self._low_memory, self._audio_loudness_lufs, self._audio_true_peak_db, self._audio_loudness_max_gain_db)
    raise SystemExit(0)

pipeline.MiniMaxH3Pipeline.__call__ = start
# with --no-low-memory the loader reads the weights first; the hand-over does not need them
text_encoder.MiniMaxH3TextEncoder = load.load_dit = load.load_audio_vae = lambda *args, **kwargs: None
pipeline._load_decode_video_vae = lambda *args, **kwargs: None
streaming.load_streaming_dit = lambda *args, **kwargs: (None, None)
generate_cli.main(sys.argv[1:])
"""


@pytest.mark.parametrize("low_memory", [True, False])
@pytest.mark.parametrize("flags, got", [
    ([], "None -1.0 None"),
    (["--audio-loudness-lufs", "-16"], "-16.0 -1.0 None"),
    (["--audio-loudness-lufs", "-16", "--audio-true-peak-db", "-2", "--audio-loudness-max-gain-db", "20"], "-16.0 -2.0 20.0"),
])
def test_the_flags_reach_the_pipeline_by_both_ways_to_load(tmp_path, low_memory, flags, got) -> None:
    """From the command line to the attributes that the decode above reads."""
    text, dit = write_metadata(tmp_path)
    argv = ["a prompt", "--checkpoint", str(tmp_path), "--transformer", str(dit), "--text-encoder", str(text),
            "-o", str(tmp_path / "clip.mp4"), "--low-memory" if low_memory else "--no-low-memory", *flags]
    done = subprocess.run([sys.executable, "-c", _HAND_OVER, *argv], env={**os.environ, "PYTHONPATH": str(ROOT)},
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert f"GOT {low_memory} {got}" in done.stdout.splitlines()


def main() -> None:
    test_sine_reads_its_level()
    test_gain_lands_on_target()
    test_true_peak_ceiling_holds()
    test_a_limit_stops_the_gain_and_the_log_line_says_so()
    test_switch_off_is_bit_identical_and_on_scales_before_the_clamp()
    print("audio loudness: sine levels, target within 0.5 LU, true-peak ceiling, gain limit, switch off bit-identical")


if __name__ == "__main__":
    main()
