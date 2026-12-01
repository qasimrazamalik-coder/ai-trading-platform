"""Streaming concept-drift detectors: Page-Hinkley and ADWIN2.

Both expose ``update(x) -> bool``; True means a change was detected at this observation.
Page-Hinkley is two-sided (detects upward and downward mean shifts) and resets after a
detection. ADWIN keeps an adaptive window as an exponential histogram (Bifet & Gavaldà, 2007)
and drops the stale part of the window when its two sub-windows differ significantly.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Protocol

from numpy.typing import ArrayLike

from quant_os_core.quant._validation import as_float_array


class DriftDetector(Protocol):
    def update(self, x: float) -> bool: ...


class PageHinkley:
    """Two-sided Page-Hinkley test with a fading factor ``alpha`` on the cumulative sums."""

    def __init__(
        self,
        delta: float = 0.005,
        threshold: float = 50.0,
        alpha: float = 1.0 - 1e-4,
        min_samples: int = 30,
    ) -> None:
        if not (math.isfinite(delta) and delta >= 0.0):
            raise ValueError("delta must be finite and >= 0")
        if not (math.isfinite(threshold) and threshold > 0.0):
            raise ValueError("threshold must be finite and > 0")
        if not (math.isfinite(alpha) and 0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0, 1]")
        if min_samples < 1:
            raise ValueError("min_samples must be >= 1")
        self.delta = delta
        self.threshold = threshold
        self.alpha = alpha
        self.min_samples = min_samples
        self._n_seen = 0
        self._n_detections = 0
        self.reset()

    def reset(self) -> None:
        """Forget the running statistics (detection counts are kept)."""
        self._n = 0
        self._mean = 0.0
        self._sum_up = 0.0
        self._min_up = 0.0
        self._sum_down = 0.0
        self._min_down = 0.0

    def update(self, x: float) -> bool:
        value = _finite(x)
        self._n_seen += 1
        self._n += 1
        self._mean += (value - self._mean) / self._n
        self._sum_up = self.alpha * self._sum_up + (value - self._mean - self.delta)
        self._sum_down = self.alpha * self._sum_down + (self._mean - value - self.delta)
        self._min_up = min(self._min_up, self._sum_up)
        self._min_down = min(self._min_down, self._sum_down)
        if self._n < self.min_samples:
            return False
        stat = max(self._sum_up - self._min_up, self._sum_down - self._min_down)
        if stat > self.threshold:
            self._n_detections += 1
            self.reset()
            return True
        return False

    @property
    def n_samples(self) -> int:
        """Observations since the last reset."""
        return self._n

    @property
    def n_seen(self) -> int:
        """Observations since construction."""
        return self._n_seen

    @property
    def n_detections(self) -> int:
        return self._n_detections


class ADWIN:
    """ADWIN2: adaptive windowing with an exponential histogram of at most ``max_buckets``
    buckets per size. The cut test runs every ``clock`` updates and uses the Bernstein-style
    bound of the paper: ``eps = sqrt(2/m * var * ln(2/d')) + 2/(3m) * ln(2/d')`` with
    ``m = 1 / (1/n0 + 1/n1)`` and ``d' = delta / ln(width)``.
    """

    _MIN_SUBWINDOW = 5

    def __init__(self, delta: float = 0.002, max_buckets: int = 5, *, clock: int = 32) -> None:
        if not (math.isfinite(delta) and 0.0 < delta < 1.0):
            raise ValueError("delta must be strictly between 0 and 1")
        if max_buckets < 2:
            raise ValueError("max_buckets must be >= 2")
        if clock < 1:
            raise ValueError("clock must be >= 1")
        self.delta = delta
        self.max_buckets = max_buckets
        self.clock = clock
        # rows[i] holds (total, m2) buckets of size 2**i, oldest first; higher rows are older.
        self._rows: list[list[tuple[float, float]]] = []
        self._width = 0
        self._total = 0.0
        self._m2 = 0.0
        self._ticks = 0
        self._n_detections = 0

    @property
    def width(self) -> int:
        return self._width

    @property
    def mean(self) -> float:
        return self._total / self._width if self._width else 0.0

    @property
    def variance(self) -> float:
        return self._m2 / self._width if self._width else 0.0

    @property
    def n_detections(self) -> int:
        return self._n_detections

    def update(self, x: float) -> bool:
        value = _finite(x)
        self._insert(value)
        self._ticks += 1
        if self._ticks % self.clock != 0:
            return False
        changed = False
        while self._cut_once():
            changed = True
        if changed:
            self._n_detections += 1
        return changed

    def _insert(self, value: float) -> None:
        if self._width > 0:
            prev_mean = self._total / self._width
            self._m2 += self._width * (value - prev_mean) ** 2 / (self._width + 1)
        self._width += 1
        self._total += value
        if not self._rows:
            self._rows.append([])
        self._rows[0].append((value, 0.0))
        self._compress()

    def _compress(self) -> None:
        level = 0
        while level < len(self._rows) and len(self._rows[level]) > self.max_buckets:
            size = float(2**level)
            (t1, v1), (t2, v2) = self._rows[level][0], self._rows[level][1]
            del self._rows[level][:2]
            merged_m2 = v1 + v2 + size * size * (t1 / size - t2 / size) ** 2 / (2.0 * size)
            if level + 1 == len(self._rows):
                self._rows.append([])
            self._rows[level + 1].append((t1 + t2, merged_m2))
            level += 1

    def _cut_once(self) -> bool:
        if self._width < 2 * self._MIN_SUBWINDOW:
            return False
        log_term = math.log(2.0 * math.log(self._width) / self.delta)
        var = self.variance
        n0, sum0 = 0, 0.0
        for level in range(len(self._rows) - 1, -1, -1):
            size = 2**level
            for total, _ in self._rows[level]:
                n0 += size
                sum0 += total
                n1 = self._width - n0
                if n1 < self._MIN_SUBWINDOW:
                    return False
                if n0 < self._MIN_SUBWINDOW:
                    continue
                m = 1.0 / (1.0 / n0 + 1.0 / n1)
                eps = math.sqrt(2.0 / m * var * log_term) + 2.0 / (3.0 * m) * log_term
                if abs(sum0 / n0 - (self._total - sum0) / n1) > eps:
                    self._drop_oldest()
                    return True
        return False  # pragma: no cover - the n1 guard always returns first

    def _drop_oldest(self) -> None:
        level = len(self._rows) - 1
        total, m2 = self._rows[level].pop(0)
        if not self._rows[level]:
            self._rows.pop()
        size = 2**level
        self._width -= size
        self._total -= total
        rest_mean = self._total / self._width
        self._m2 -= m2 + size * self._width * (total / size - rest_mean) ** 2 / (size + self._width)
        self._m2 = max(self._m2, 0.0)


def detect_drift_points(
    values: ArrayLike, detector_factory: Callable[[], DriftDetector]
) -> list[int]:
    """Run a fresh detector over ``values`` and return the indices where it fired."""
    x = as_float_array(values, min_size=1)
    detector = detector_factory()
    return [i for i, value in enumerate(x) if detector.update(float(value))]


def _finite(x: float) -> float:
    value = float(x)
    if not math.isfinite(value):
        raise ValueError("x must be finite")
    return value
