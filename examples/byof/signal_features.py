"""Example user code: three feature functions a data scientist might want to speed up.

This file plays the role of *your* code in the bring-your-own-function workflow. It is the trusted
reference: RustBridge compares every candidate (Rust, Numba, ...) against it. Each function validates
its inputs and raises ValueError outside its contract, as declared in signal_features.contract.toml.
"""
import numpy as np

EARTH_RADIUS_KM = 6371.0088


def _vector(x, name: str, lo: float, hi: float) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1 or a.size == 0 or not np.isfinite(a).all() or (a < lo).any() or (a > hi).any():
        raise ValueError(f"{name}: expected a nonempty finite vector with values in [{lo}, {hi}]")
    return a


def _strict_int(value, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name}: expected an integer")
    if not lo <= int(value) <= hi:
        raise ValueError(f"{name}: expected {lo} <= {name} <= {hi}")
    return int(value)


def detect_peaks(x, threshold, refractory):
    """Indices of local maxima above `threshold`, at least `refractory + 1` samples apart.

    A sample is a peak when x[i] > threshold, x[i] >= x[i-1] and x[i] > x[i+1] (missing neighbours at the
    edges count as -inf), and it comes more than `refractory` samples after the previous accepted peak.
    Scanning is greedy from left to right, so the refractory rule is inherently sequential.
    """
    a = _vector(x, "x", -1e6, 1e6)
    thr = float(threshold)
    if not (np.isfinite(thr) and abs(thr) <= 1e6):
        raise ValueError("threshold: expected a finite number with abs <= 1e6")
    gap = _strict_int(refractory, "refractory", 0, a.size)
    peaks = []
    last = -gap - 1
    n = a.size
    for i in range(n):
        v = a[i]
        if v <= thr:
            continue
        left = a[i - 1] if i > 0 else -np.inf
        right = a[i + 1] if i < n - 1 else -np.inf
        if v >= left and v > right and i - last > gap:
            peaks.append(i)
            last = i
    return np.asarray(peaks, dtype=np.int64)


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between paired points given in degrees (vectorized NumPy)."""
    p1 = np.radians(_vector(lat1, "lat1", -90.0, 90.0))
    l1 = _vector(lon1, "lon1", -180.0, 180.0)
    p2 = np.radians(_vector(lat2, "lat2", -90.0, 90.0))
    l2 = _vector(lon2, "lon2", -180.0, 180.0)
    if not p1.size == l1.size == p2.size == l2.size:
        raise ValueError("all coordinate vectors must have the same length")
    dl = np.radians(l2 - l1)
    h = np.sin((p2 - p1) / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def knn_mean_distance(points, k):
    """For each row, the mean Euclidean distance to its k nearest other rows (brute force)."""
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] < 2 or p.shape[1] == 0 or not np.isfinite(p).all() or (np.abs(p) > 1e3).any():
        raise ValueError("points: expected a finite (n, d) matrix with n >= 2, d >= 1 and abs(values) <= 1e3")
    k = _strict_int(k, "k", 1, p.shape[0] - 1)
    out = np.empty(p.shape[0])
    for i in range(p.shape[0]):
        d = np.sqrt(((p - p[i]) ** 2).sum(axis=1))
        d[i] = np.inf
        out[i] = np.partition(d, k - 1)[:k].mean()
    return out
