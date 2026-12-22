"""Static loudness normalization of the decoded audio (ITU-R BS.1770-4 integrated loudness).

Numpy only. :func:`integrated_loudness` follows BS.1770-4:
- K-weighting: a high shelf then a high pass. The coefficients are recomputed for any sample rate
  with libebur128's parametrisation, which reproduces the 48 kHz table of the standard.
- 400 ms blocks with 75 % overlap.
- An absolute gate at -70 LUFS and a relative gate at -10 LU.
- Channel weights of 1 (the output is stereo L/R).

:func:`true_peak_db` takes the peak of a 4x-oversampled copy (windowed-sinc interpolation), as in
Annex 2 of the standard.

:func:`loudness_gain` returns one static gain: the one that moves the integrated loudness to the
target, lowered if needed so the true peak stays at or below a ceiling. No compressor and no
limiter, so the waveform is only scaled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_ABSOLUTE_GATE = -70.0
_RELATIVE_GATE = -10.0


def _k_weighting(sample_rate: float) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """The two biquads ``(b, a)`` of the K-weighting filter at ``sample_rate`` (libebur128's design)."""
    f0, gain_db, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / sample_rate)
    vh = 10.0 ** (gain_db / 20.0)
    vb = vh**0.4996667741545416
    a0 = 1.0 + k / q + k * k
    shelf = (
        ((vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0),
        (1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0),
    )
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / sample_rate)
    a0 = 1.0 + k / q + k * k
    high_pass = ((1.0, -2.0, 1.0), (1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0))
    return [shelf, high_pass]


def _biquad(x: np.ndarray, b: tuple[float, float, float], a: tuple[float, float, float]) -> np.ndarray:
    """Direct form II transposed, one channel, float64."""
    b0, b1, b2 = b
    _, a1, a2 = a
    out = np.empty(len(x), np.float64)
    z1 = z2 = 0.0
    for i, xi in enumerate(x.tolist()):
        yi = b0 * xi + z1
        z1 = b1 * xi - a1 * yi + z2
        z2 = b2 * xi - a2 * yi
        out[i] = yi
    return out


def integrated_loudness(audio: np.ndarray, sample_rate: int) -> float:
    """Integrated loudness in LUFS of ``(channels, samples)`` audio; ``-inf`` if every block is gated."""
    audio = np.atleast_2d(np.asarray(audio, np.float64))
    filtered = []
    for channel in audio:
        y = channel
        for b, a in _k_weighting(sample_rate):
            y = _biquad(y, b, a)
        filtered.append(y)
    block = int(round(0.4 * sample_rate))
    step = int(round(0.1 * sample_rate))
    n = audio.shape[1]
    if n < block:
        return float("-inf")
    starts = np.arange(0, n - block + 1, step)
    # mean square per channel and block, via cumulative sums
    power = np.zeros(len(starts))
    for y in filtered:
        csum = np.concatenate([[0.0], np.cumsum(y * y)])
        power += (csum[starts + block] - csum[starts]) / block
    with np.errstate(divide="ignore"):
        block_loudness = -0.691 + 10.0 * np.log10(power)
    gated = block_loudness > _ABSOLUTE_GATE
    if not gated.any():
        return float("-inf")
    relative = -0.691 + 10.0 * np.log10(power[gated].mean()) + _RELATIVE_GATE
    gated &= block_loudness > relative
    if not gated.any():
        return float("-inf")
    return float(-0.691 + 10.0 * np.log10(power[gated].mean()))


def _interpolation_filter(factor: int = 4, taps_per_phase: int = 32) -> np.ndarray:
    n = factor * taps_per_phase
    t = (np.arange(n) - (n - 1) / 2.0) / factor
    h = np.sinc(t) * np.kaiser(n, 8.0)
    return h * (factor / h.sum())


def true_peak_db(audio: np.ndarray, factor: int = 4) -> float:
    """Peak of the ``factor``-times oversampled signal in dBTP (never below the sample peak)."""
    audio = np.atleast_2d(np.asarray(audio, np.float64))
    h = _interpolation_filter(factor)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    for channel in audio:
        up = np.zeros(len(channel) * factor)
        up[::factor] = channel
        peak = max(peak, float(np.max(np.abs(np.convolve(up, h, mode="same")))))
    return 20.0 * math.log10(peak) if peak > 0 else float("-inf")


@dataclass
class LoudnessGain:
    gain_db: float
    measured_lufs: float
    true_peak_db: float
    target_lufs: float
    ceiling_db: float
    peak_limited: bool
    max_gain_db: float | None = None
    gain_limited: bool = False

    @property
    def gain(self) -> float:
        return 10.0 ** (self.gain_db / 20.0)

    def describe(self) -> str:
        after_lufs = self.measured_lufs + self.gain_db
        after_peak = self.true_peak_db + self.gain_db
        note = f", capped by the {self.ceiling_db:+.1f} dBTP ceiling" if self.peak_limited else ""
        if self.gain_limited:
            note = f", limited to the {self.max_gain_db:+.1f} dB maximum gain"
        return (
            f"audio loudness {self.measured_lufs:.2f} LUFS, true peak {self.true_peak_db:+.2f} dBTP -> "
            f"gain {self.gain_db:+.2f} dB{note} -> {after_lufs:.2f} LUFS, {after_peak:+.2f} dBTP "
            f"(target {self.target_lufs:.1f} LUFS)"
        )


def loudness_gain(
    audio: np.ndarray, sample_rate: int, target_lufs: float, ceiling_db: float = -1.0, max_gain_db: float | None = None
) -> LoudnessGain:
    """One static gain that brings ``audio`` to ``target_lufs`` with its true peak at most ``ceiling_db``.

    ``max_gain_db`` limits how far a quiet clip is raised, because its noise floor rises by the same gain.
    """
    measured = integrated_loudness(audio, sample_rate)
    peak = true_peak_db(audio)
    if not math.isfinite(measured) or not math.isfinite(peak):
        return LoudnessGain(0.0, measured, peak, target_lufs, ceiling_db, False, max_gain_db)
    gain_db = target_lufs - measured
    limited = peak + gain_db > ceiling_db
    if limited:
        gain_db = ceiling_db - peak
    gain_limited = max_gain_db is not None and gain_db > max_gain_db
    if gain_limited:
        gain_db = max_gain_db
    return LoudnessGain(
        gain_db, measured, peak, target_lufs, ceiling_db, limited and not gain_limited, max_gain_db, gain_limited
    )
