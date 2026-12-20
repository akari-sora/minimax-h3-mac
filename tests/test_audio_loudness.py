"""``--audio-loudness-lufs``: BS.1770 loudness, the true-peak ceiling, and an untouched default path."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx.audio_vae import AudioVAE, AudioVAEConfig
from minimax_h3_mlx.loudness import integrated_loudness, loudness_gain, true_peak_db
from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline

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


def main() -> None:
    test_sine_reads_its_level()
    test_gain_lands_on_target()
    test_true_peak_ceiling_holds()
    test_switch_off_is_bit_identical_and_on_scales_before_the_clamp()
    print("audio loudness: sine levels, target within 0.5 LU, true-peak ceiling, switch off bit-identical")


if __name__ == "__main__":
    main()
