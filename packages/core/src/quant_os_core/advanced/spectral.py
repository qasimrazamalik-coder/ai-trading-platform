"""Spectral tools: FFT cycles, band-pass filtering and a hand-written Haar/db2 wavelet transform.

The discrete wavelet transform uses periodic extension: every level treats its input as one
period of a periodic signal, so the transform is orthogonal and `idwt(dwt(x))` reconstructs `x`
exactly (to floating-point error). This needs the input length to be divisible by
``2**level``; `dwt` raises otherwise. `wavelet_denoise` pads by symmetric reflection up to the
next valid length, then crops the result back to the original length.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from quant_os_core.quant._validation import FloatArray, as_float_array

WaveletName = Literal["haar", "db2"]
ThresholdMode = Literal["soft", "hard"]

_SQRT3 = math.sqrt(3.0)
_LOWPASS: dict[str, FloatArray] = {
    "haar": np.array([1.0, 1.0], dtype=np.float64) / math.sqrt(2.0),
    "db2": np.array([1.0 + _SQRT3, 3.0 + _SQRT3, 3.0 - _SQRT3, 1.0 - _SQRT3], dtype=np.float64)
    / (4.0 * math.sqrt(2.0)),
}
_MAD_TO_SIGMA = 0.6745
# Deeper soft thresholding shrinks low-frequency signal along with the noise.
_DEFAULT_MAX_LEVEL = 4


def dominant_cycles(
    values: ArrayLike, top_k: int = 3, detrend: bool = True
) -> list[tuple[float, float]]:
    """Return up to ``top_k`` (period in samples, power) pairs, strongest first."""
    x = as_float_array(values, min_size=4)
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    x = _detrend_linear(x) if detrend else x - np.mean(x)
    power = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(x.size)
    order = np.argsort(power[1:])[::-1][:top_k] + 1
    return [(float(1.0 / freqs[i]), float(power[i])) for i in order]


def fft_bandpass(values: ArrayLike, min_period: float, max_period: float) -> FloatArray:
    """Keep only cycles with ``min_period <= period <= max_period`` (in samples)."""
    x = as_float_array(values, min_size=4)
    if not (np.isfinite(min_period) and np.isfinite(max_period)):
        raise ValueError("periods must be finite")
    if min_period < 2.0 or max_period <= min_period:
        raise ValueError("need 2 <= min_period < max_period")
    spectrum = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(x.size)
    keep = (freqs >= 1.0 / max_period) & (freqs <= 1.0 / min_period)
    return np.fft.irfft(np.where(keep, spectrum, 0.0), n=x.size)


def dwt(values: ArrayLike, wavelet: WaveletName = "haar", level: int = 1) -> list[FloatArray]:
    """Multi-level periodic DWT; returns ``[approx_L, detail_L, ..., detail_1]``."""
    lowpass = _lowpass(wavelet)
    x = as_float_array(values, min_size=2)
    _check_level(x.size, level, lowpass.size)
    highpass = _highpass(lowpass)
    details: list[FloatArray] = []
    approx = x
    for _ in range(level):
        approx, detail = _analysis_step(approx, lowpass, highpass)
        details.append(detail)
    return [approx, *reversed(details)]


def idwt(coeffs: list[FloatArray], wavelet: WaveletName = "haar") -> FloatArray:
    """Invert `dwt` exactly (periodic extension)."""
    lowpass = _lowpass(wavelet)
    if len(coeffs) < 2:
        raise ValueError("coeffs must hold an approximation and at least one detail")
    highpass = _highpass(lowpass)
    approx = as_float_array(coeffs[0], name="approximation")
    for detail_raw in coeffs[1:]:
        detail = as_float_array(detail_raw, name="detail")
        if detail.size != approx.size:
            raise ValueError("detail length must match the approximation length at each level")
        approx = _synthesis_step(approx, detail, lowpass, highpass)
    return approx


def wavelet_denoise(
    values: ArrayLike,
    wavelet: WaveletName = "db2",
    level: int | None = None,
    mode: ThresholdMode = "soft",
) -> FloatArray:
    """Denoise with the universal threshold ``sigma * sqrt(2 ln n)``, sigma = MAD(d1) / 0.6745.

    ``level=None`` uses ``min(floor(log2(n / (filter_len - 1))), 4)``, at least 1.
    """
    lowpass = _lowpass(wavelet)
    if mode not in ("soft", "hard"):
        raise ValueError("mode must be 'soft' or 'hard'")
    x = as_float_array(values, min_size=lowpass.size)
    if level is None:
        deepest = math.floor(math.log2(x.size / (lowpass.size - 1)))
        level = max(1, min(deepest, _DEFAULT_MAX_LEVEL))
    if level < 1:
        raise ValueError("level must be >= 1")
    block = 2**level
    padded_size = -(-x.size // block) * block
    padded = np.pad(x, (0, padded_size - x.size), mode="symmetric")
    coeffs = dwt(padded, wavelet, level)
    sigma = float(np.median(np.abs(coeffs[-1]))) / _MAD_TO_SIGMA
    threshold = sigma * math.sqrt(2.0 * math.log(x.size))
    shrunk = [coeffs[0]] + [_threshold(d, threshold, mode) for d in coeffs[1:]]
    return idwt(shrunk, wavelet)[: x.size]


def _detrend_linear(x: FloatArray) -> FloatArray:
    t = np.arange(x.size, dtype=np.float64)
    slope, intercept = np.polyfit(t, x, 1)
    trend: FloatArray = slope * t + intercept
    return x - trend


def _lowpass(wavelet: str) -> FloatArray:
    if wavelet not in _LOWPASS:
        raise ValueError("wavelet must be 'haar' or 'db2'")
    return _LOWPASS[wavelet]


def _highpass(lowpass: FloatArray) -> FloatArray:
    signs = np.where(np.arange(lowpass.size) % 2 == 0, 1.0, -1.0)
    return signs * lowpass[::-1]


def _check_level(size: int, level: int, filter_size: int) -> None:
    if level < 1:
        raise ValueError("level must be >= 1")
    if size % (2**level) != 0:
        raise ValueError("length must be divisible by 2**level (periodic DWT)")
    if size // (2 ** (level - 1)) < filter_size:
        raise ValueError("level too deep: the last level input is shorter than the filter")


def _window_indices(half: int, size: int, filter_size: int) -> np.ndarray:
    starts = 2 * np.arange(half)[:, None]
    return (starts + np.arange(filter_size)[None, :]) % size


def _analysis_step(
    x: FloatArray, lowpass: FloatArray, highpass: FloatArray
) -> tuple[FloatArray, FloatArray]:
    windows = x[_window_indices(x.size // 2, x.size, lowpass.size)]
    return windows @ lowpass, windows @ highpass


def _synthesis_step(
    approx: FloatArray, detail: FloatArray, lowpass: FloatArray, highpass: FloatArray
) -> FloatArray:
    size = 2 * approx.size
    out = np.zeros(size, dtype=np.float64)
    contrib = np.outer(approx, lowpass) + np.outer(detail, highpass)
    np.add.at(out, _window_indices(approx.size, size, lowpass.size), contrib)
    return out


def _threshold(detail: FloatArray, threshold: float, mode: str) -> FloatArray:
    if mode == "hard":
        return np.where(np.abs(detail) > threshold, detail, 0.0)
    return np.sign(detail) * np.maximum(np.abs(detail) - threshold, 0.0)
