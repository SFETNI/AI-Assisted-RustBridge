"""Numba baseline for examples/byof/signal_features.py: same contract, one compiled call per function."""
import math

import numpy as np
from numba import njit

R = 6371.0088


def _array(x, ndim: int, what: str) -> np.ndarray:
    a = np.ascontiguousarray(x, dtype=np.float64)
    if a.ndim != ndim or a.size == 0:
        raise ValueError(f"{what}: wrong shape or empty")
    return a


def _strict_int(value, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not lo <= int(value) <= hi:
        raise ValueError(f"{name}: expected an integer in [{lo}, {hi}]")
    return int(value)


@njit(cache=True)
def _in_range(a, lo, hi):
    for v in a:
        if not (lo <= v <= hi):  # also false for NaN
            return False
    return True


@njit(cache=True)
def _peaks(a, thr, gap):
    if not _in_range(a, -1e6, 1e6):
        raise ValueError("x: expected finite values in [-1e6, 1e6]")
    n = a.size
    out = np.empty(n, dtype=np.int64)
    count = 0
    last = -gap - 1
    for i in range(n):
        v = a[i]
        if v <= thr:
            continue
        left = a[i - 1] if i > 0 else -np.inf
        right = a[i + 1] if i < n - 1 else -np.inf
        if v >= left and v > right and i - last > gap:
            out[count] = i
            count += 1
            last = i
    return out[:count].copy()


def detect_peaks(x, threshold, refractory):
    a = _array(x, 1, "x")
    thr = float(threshold)
    if not (math.isfinite(thr) and abs(thr) <= 1e6):
        raise ValueError("threshold: expected a finite number with abs <= 1e6")
    return _peaks(a, thr, _strict_int(refractory, "refractory", 0, a.size))


@njit(cache=True)
def _haversine(lat1, lon1, lat2, lon2):
    if not (_in_range(lat1, -90.0, 90.0) and _in_range(lat2, -90.0, 90.0) and _in_range(lon1, -180.0, 180.0) and _in_range(lon2, -180.0, 180.0)):
        raise ValueError("coordinates out of range or not finite")
    out = np.empty(lat1.size)
    for i in range(lat1.size):
        p1, p2 = math.radians(lat1[i]), math.radians(lat2[i])
        dl = math.radians(lon2[i] - lon1[i])
        h = math.sin((p2 - p1) / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
        out[i] = 2.0 * R * math.asin(math.sqrt(min(max(h, 0.0), 1.0)))
    return out


def haversine_km(lat1, lon1, lat2, lon2):
    arrays = [_array(v, 1, name) for v, name in ((lat1, "lat1"), (lon1, "lon1"), (lat2, "lat2"), (lon2, "lon2"))]
    if len({a.size for a in arrays}) != 1:
        raise ValueError("all coordinate vectors must have the same length")
    return _haversine(*arrays)


@njit(cache=True)
def _knn(p, k):
    if not _in_range(p.reshape(-1), -1e3, 1e3):
        raise ValueError("points: values must be finite with abs <= 1e3")
    n, d = p.shape
    out = np.empty(n)
    dist = np.empty(n - 1)
    for i in range(n):
        m = 0
        for j in range(n):
            if j == i:
                continue
            s = 0.0
            for c in range(d):
                t = p[j, c] - p[i, c]
                s += t * t
            dist[m] = math.sqrt(s)
            m += 1
        # Linear-time selection of the k smallest (like the Rust candidate), not a full sort.
        out[i] = np.partition(dist, k - 1)[:k].sum() / k
    return out


def knn_mean_distance(points, k):
    p = _array(points, 2, "points")
    if p.shape[0] < 2:
        raise ValueError("points: need at least 2 rows")
    return _knn(p, _strict_int(k, "k", 1, p.shape[0] - 1))
