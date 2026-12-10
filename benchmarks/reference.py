"""Public reference semantics. Never edit during candidate generation or repair."""
import numpy as np
from numpy.typing import ArrayLike, NDArray


def _vector(x: ArrayLike) -> NDArray[np.float64]:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1 or a.size == 0 or not np.isfinite(a).all() or np.max(np.abs(a)) > 1e6:
        raise ValueError("expected a nonempty finite vector with abs(x) <= 1e6")
    return a


def _matrix(x: ArrayLike) -> NDArray[np.float64]:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all() or np.max(np.abs(a)) > 1e6:
        raise ValueError("expected a nonempty finite matrix with abs(x) <= 1e6")
    return a


def standardize(x: ArrayLike) -> NDArray[np.float64]:
    a = _matrix(x)
    s = a.std(axis=0, ddof=0)
    constant = a.max(axis=0) == a.min(axis=0)
    return np.where(constant, 0.0, (a - a.mean(axis=0)) / np.where(s == 0, 1.0, s))


def minmax(x: ArrayLike) -> NDArray[np.float64]:
    a = _matrix(x)
    lo = a.min(axis=0)
    span = a.max(axis=0) - lo
    return (a - lo) / np.where(span == 0, 1.0, span)


def row_l2(x: ArrayLike) -> NDArray[np.float64]:
    a = _matrix(x)
    norm = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.where(norm == 0, 1.0, norm)


def linear_scores(x: ArrayLike, weights: ArrayLike, bias: float) -> NDArray[np.float64]:
    a, w, b = _matrix(x), _vector(weights), float(bias)
    if a.shape[1] != w.size or not np.isfinite(b) or abs(b) > 1e6:
        raise ValueError("incompatible weights or invalid bias")
    return a @ w + b


def clip_vector(x: ArrayLike, lo: float, hi: float) -> NDArray[np.float64]:
    a = _vector(x)
    lo, hi = float(lo), float(hi)
    if not np.isfinite([lo, hi]).all() or abs(lo) > 1e6 or abs(hi) > 1e6 or lo > hi:
        raise ValueError("invalid clipping interval")
    return np.clip(a, lo, hi)


def moving_average(x: ArrayLike, window: int) -> NDArray[np.float64]:
    a = _vector(x)
    if type(window) is not int or not 1 <= window <= len(a):
        raise ValueError("invalid window")
    return np.lib.stride_tricks.sliding_window_view(a, window).mean(axis=-1)
