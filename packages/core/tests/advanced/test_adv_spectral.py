from __future__ import annotations

import numpy as np
import pytest

from quant_os_core.advanced.spectral import (
    dominant_cycles,
    dwt,
    fft_bandpass,
    idwt,
    wavelet_denoise,
)


def _noisy_sine(n: int = 400, period: float = 20.0, seed: int = 1) -> np.ndarray:
    t = np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sin(2 * np.pi * t / period) + 0.3 * rng.standard_normal(n)


def test_dominant_cycles_finds_period_20() -> None:
    cycles = dominant_cycles(_noisy_sine(), top_k=3)
    assert len(cycles) == 3
    period, power = cycles[0]
    assert period == pytest.approx(20.0)
    assert power > 10 * cycles[1][1]


def test_dominant_cycles_with_trend_and_without_detrend() -> None:
    t = np.arange(400)
    x = np.sin(2 * np.pi * t / 25) + 0.01 * t
    assert dominant_cycles(x, top_k=1)[0][0] == pytest.approx(25.0)
    raw = dominant_cycles(np.sin(2 * np.pi * t / 25), top_k=1, detrend=False)
    assert raw[0][0] == pytest.approx(25.0)


def test_dominant_cycles_caps_at_available_bins() -> None:
    assert len(dominant_cycles([1.0, 2.0, 0.5, 3.0], top_k=10)) == 2


@pytest.mark.parametrize("top_k", [0, -1])
def test_dominant_cycles_rejects_bad_top_k(top_k: int) -> None:
    with pytest.raises(ValueError, match="top_k"):
        dominant_cycles(_noisy_sine(), top_k=top_k)


def test_fft_bandpass_isolates_band() -> None:
    t = np.arange(400)
    target = np.sin(2 * np.pi * t / 20)
    x = target + np.sin(2 * np.pi * t / 4) + 0.5 * np.sin(2 * np.pi * t / 200)
    out = fft_bandpass(x, 15, 25)
    assert out.shape == x.shape
    assert np.corrcoef(out, target)[0, 1] > 0.99


@pytest.mark.parametrize(
    ("lo", "hi"), [(1.0, 10.0), (10.0, 10.0), (12.0, 5.0), (float("nan"), 5.0), (3.0, np.inf)]
)
def test_fft_bandpass_rejects_bad_periods(lo: float, hi: float) -> None:
    with pytest.raises(ValueError):
        fft_bandpass(_noisy_sine(), lo, hi)


@pytest.mark.parametrize("wavelet", ["haar", "db2"])
@pytest.mark.parametrize("level", [1, 3, 5])
def test_dwt_idwt_round_trip(wavelet: str, level: int) -> None:
    x = _noisy_sine(n=256, seed=level)
    coeffs = dwt(x, wavelet, level)  # type: ignore[arg-type]
    assert len(coeffs) == level + 1
    assert coeffs[0].size == 256 // 2**level
    assert [c.size for c in coeffs[1:]] == [256 // 2 ** (level - i) for i in range(level)]
    np.testing.assert_allclose(idwt(coeffs, wavelet), x, atol=1e-10)  # type: ignore[arg-type]


@pytest.mark.parametrize("wavelet", ["haar", "db2"])
def test_dwt_preserves_energy(wavelet: str) -> None:
    x = _noisy_sine(n=128)
    coeffs = dwt(x, wavelet, 3)  # type: ignore[arg-type]
    energy = sum(float(np.sum(c * c)) for c in coeffs)
    assert energy == pytest.approx(float(np.sum(x * x)))


def test_haar_known_coefficients() -> None:
    approx, detail = dwt([1.0, 3.0, 5.0, 7.0], "haar", 1)
    np.testing.assert_allclose(approx, np.array([4.0, 12.0]) / np.sqrt(2))
    np.testing.assert_allclose(detail, np.array([-2.0, -2.0]) / np.sqrt(2))


def test_dwt_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="wavelet"):
        dwt(np.ones(8), "db4", 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="level"):
        dwt(np.ones(8), "haar", 0)
    with pytest.raises(ValueError, match="divisible"):
        dwt(np.ones(10), "haar", 2)
    with pytest.raises(ValueError, match="too deep"):
        dwt(np.ones(8), "db2", 3)


def test_idwt_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="wavelet"):
        idwt([np.ones(2), np.ones(2)], "sym4")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one detail"):
        idwt([np.ones(2)], "haar")
    with pytest.raises(ValueError, match="length"):
        idwt([np.ones(2), np.ones(3)], "haar")


@pytest.mark.parametrize("wavelet", ["haar", "db2"])
@pytest.mark.parametrize("mode", ["soft", "hard"])
def test_wavelet_denoise_reduces_mse(wavelet: str, mode: str) -> None:
    n = 1000
    clean = np.sin(2 * np.pi * np.arange(n) / 64)
    noisy = clean + 0.4 * np.random.default_rng(2).standard_normal(n)
    out = wavelet_denoise(noisy, wavelet, mode=mode)  # type: ignore[arg-type]
    assert out.shape == noisy.shape
    assert np.mean((out - clean) ** 2) < 0.6 * np.mean((noisy - clean) ** 2)


def test_wavelet_denoise_explicit_level_and_short_input() -> None:
    out = wavelet_denoise(_noisy_sine(n=100), "db2", level=2)
    assert out.shape == (100,)
    assert wavelet_denoise([1.0, 2.0, 3.0, 4.0], "db2").shape == (4,)


def test_wavelet_denoise_rejects_bad_inputs() -> None:
    x = _noisy_sine(n=64)
    with pytest.raises(ValueError, match="mode"):
        wavelet_denoise(x, mode="garrote")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="level"):
        wavelet_denoise(x, level=0)
    with pytest.raises(ValueError, match="wavelet"):
        wavelet_denoise(x, "coif1")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        wavelet_denoise([1.0, 2.0], "db2")
