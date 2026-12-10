"""Numba baseline for the loops-v1 suite: the "just add @njit" alternative to a Rust port.

Input validation is plain Python mirroring the contract; the kernels are JIT-compiled. It is
verified with the same harness as any candidate before its timings are used.
"""
import numpy as np
from numba import njit

LIMIT = 1e6


@njit(cache=True)
def _all_bounded(flat):
    # One compiled pass instead of NumPy temporaries (isfinite/abs/max), like the Rust candidate's validation.
    for v in flat:
        if not (abs(v) <= LIMIT):  # also false for NaN
            return False
    return True


def _vector(x) -> np.ndarray:
    a = np.ascontiguousarray(x, dtype=np.float64)
    if a.ndim != 1 or a.size == 0 or not _all_bounded(a):
        raise ValueError("expected a nonempty finite vector with abs(x) <= 1e6")
    return a


def _int_vector(x) -> np.ndarray:
    a = np.asarray(x)
    if a.ndim != 1 or a.size == 0 or a.dtype.kind not in "iu":
        raise ValueError("expected a nonempty integer vector")
    return np.ascontiguousarray(a, dtype=np.int64)


@njit(cache=True)
def _ewma(x, alpha):
    out = np.empty_like(x)
    acc = x[0]
    for t in range(x.size):
        v = x[t]
        if not (abs(v) <= LIMIT):
            raise ValueError("expected a nonempty finite vector with abs(x) <= 1e6")
        acc = v if t == 0 else alpha * v + (1.0 - alpha) * acc
        out[t] = acc
    return out


def _array(x, ndim: int) -> np.ndarray:
    """Coercion and rank checks only; value checks happen inside the compiled kernel (one native call)."""
    a = np.ascontiguousarray(x, dtype=np.float64)
    if a.ndim != ndim or a.size == 0:
        raise ValueError("expected a nonempty finite vector with abs(x) <= 1e6" if ndim == 1 else "expected a nonempty finite matrix with abs(x) <= 1e6")
    return a


def ewma(x, alpha):
    a = _array(x, 1)
    alpha = float(alpha)
    if not (np.isfinite(alpha) and 0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    return _ewma(a, alpha)


@njit(cache=True)
def _dtw(x, y):
    if not (_all_bounded(x) and _all_bounded(y)):
        raise ValueError("expected a nonempty finite vector with abs(x) <= 1e6")
    m = y.size
    prev = np.full(m + 1, np.inf)
    cur = np.empty(m + 1)
    prev[0] = 0.0
    for i in range(x.size):
        cur[0] = np.inf
        for j in range(1, m + 1):
            best = prev[j]
            if cur[j - 1] < best:
                best = cur[j - 1]
            if prev[j - 1] < best:
                best = prev[j - 1]
            cur[j] = abs(x[i] - y[j - 1]) + best
        prev, cur = cur, prev
    return prev[m]


def dtw_distance(a, b):
    x, y = _array(a, 1), _array(b, 1)
    if x.size > 2000 or y.size > 2000:
        raise ValueError("sequences longer than 2000 are out of contract")
    return float(_dtw(x, y))


@njit(cache=True)
def _tree_predict(x, feature, threshold, left, right, value):
    if not _all_bounded(x.reshape(-1)):
        raise ValueError("expected a nonempty finite matrix with abs(x) <= 1e6")
    out = np.empty(x.shape[0])
    for i in range(x.shape[0]):
        node = 0
        while left[node] != -1:
            if x[i, feature[node]] <= threshold[node]:
                node = left[node]
            else:
                node = right[node]
        out[i] = value[node]
    return out


def tree_predict(x, feature, threshold, left, right, value):
    a = _array(x, 2)
    feat, lo, hi = _int_vector(feature), _int_vector(left), _int_vector(right)
    thr, val = _vector(threshold), _vector(value)
    k = feat.size
    if k > 10000 or not (thr.size == lo.size == hi.size == val.size == k):
        raise ValueError("tree arrays must have equal length <= 10000")
    leaf = (lo == -1) | (hi == -1)
    if np.any(leaf & (lo != hi)):
        raise ValueError("a leaf must have left == right == -1")
    nodes = np.arange(k)
    internal = ~leaf
    ok = (feat >= 0) & (feat < a.shape[1]) & (lo > nodes) & (lo < k) & (hi > nodes) & (hi < k)
    if np.any(internal & ~ok):
        raise ValueError("invalid internal node")
    return _tree_predict(a, feat, thr, lo, hi, val)


@njit(cache=True)
def _rolling_max(x, w):
    if not _all_bounded(x):
        raise ValueError("expected a nonempty finite vector with abs(x) <= 1e6")
    n = x.size
    out = np.empty(n - w + 1)
    dq = np.empty(n, dtype=np.int64)  # monotonic deque of indices, values decreasing
    head = 0
    tail = 0
    for i in range(n):
        while tail > head and x[dq[tail - 1]] <= x[i]:
            tail -= 1
        dq[tail] = i
        tail += 1
        if dq[head] <= i - w:
            head += 1
        if i >= w - 1:
            out[i - w + 1] = x[dq[head]]
    return out


def rolling_max(x, window):
    a = _array(x, 1)
    if type(window) is not int or not 1 <= window <= a.size:
        raise ValueError("invalid window")
    return _rolling_max(a, window)
