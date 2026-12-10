"""Reference semantics for the loops-v1 suite. Never edit during candidate generation or repair.

These are the kind of functions a data scientist writes with explicit Python loops because the
algorithm is sequential (recurrences, dynamic programming, tree traversal) or because the obvious
vectorized form does more work than needed. They are where a native port can plausibly help.
"""
import numpy as np
from numpy.typing import ArrayLike, NDArray

LIMIT = 1e6
MAX_DTW_LEN = 2000
MAX_TREE_NODES = 10000


def _vector(x: ArrayLike) -> NDArray[np.float64]:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1 or a.size == 0 or not np.isfinite(a).all() or np.max(np.abs(a)) > LIMIT:
        raise ValueError("expected a nonempty finite vector with abs(x) <= 1e6")
    return a


def _matrix(x: ArrayLike) -> NDArray[np.float64]:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all() or np.max(np.abs(a)) > LIMIT:
        raise ValueError("expected a nonempty finite matrix with abs(x) <= 1e6")
    return a


def _int_vector(x: ArrayLike) -> NDArray[np.int64]:
    a = np.asarray(x)
    if a.ndim != 1 or a.size == 0 or a.dtype.kind not in "iu":
        raise ValueError("expected a nonempty integer vector")
    return a.astype(np.int64)


def _window(window: int, n: int) -> int:
    if type(window) is not int or not 1 <= window <= n:
        raise ValueError("invalid window")
    return window


def ewma(x: ArrayLike, alpha: float) -> NDArray[np.float64]:
    """Exponentially weighted moving average: y[0] = x[0]; y[t] = alpha*x[t] + (1-alpha)*y[t-1]."""
    values = _vector(x).tolist()
    alpha = float(alpha)
    if not (np.isfinite(alpha) and 0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    out = np.empty(len(values))
    acc = values[0]
    out[0] = acc
    for t in range(1, len(values)):
        acc = alpha * values[t] + (1.0 - alpha) * acc
        out[t] = acc
    return out


def dtw_distance(a: ArrayLike, b: ArrayLike) -> float:
    """Dynamic time warping distance with absolute-difference cost and steps (1,0), (0,1), (1,1)."""
    x, y = _vector(a), _vector(b)
    if x.size > MAX_DTW_LEN or y.size > MAX_DTW_LEN:
        raise ValueError("sequences longer than 2000 are out of contract")
    xs, ys = x.tolist(), y.tolist()
    m = len(ys)
    inf = float("inf")
    prev = [0.0] + [inf] * m
    for xi in xs:
        cur = [inf] * (m + 1)
        for j in range(1, m + 1):
            best = prev[j]
            if cur[j - 1] < best:
                best = cur[j - 1]
            if prev[j - 1] < best:
                best = prev[j - 1]
            cur[j] = abs(xi - ys[j - 1]) + best
        prev = cur
    return prev[m]


def tree_predict(x: ArrayLike, feature: ArrayLike, threshold: ArrayLike, left: ArrayLike, right: ArrayLike, value: ArrayLike) -> NDArray[np.float64]:
    """Single regression-tree inference in scikit-learn's array layout.

    Node 0 is the root. A node is a leaf when left == right == -1. An internal node sends a sample
    left when x[feature] <= threshold, else right. Children must have larger ids than their parent,
    which guarantees termination. The contract is deliberately a forward-edge DAG, not a strict tree:
    shared children and unreachable nodes are accepted (prediction stays well defined), matching how
    many exporters lay out pruned trees. Leaf feature/threshold entries are ignored.
    """
    a = _matrix(x)
    feat, lo, hi = _int_vector(feature), _int_vector(left), _int_vector(right)
    thr, val = _vector(threshold), _vector(value)
    k = feat.size
    if k > MAX_TREE_NODES or not (thr.size == lo.size == hi.size == val.size == k):
        raise ValueError("tree arrays must have equal length <= 10000")
    n_features = a.shape[1]
    for node in range(k):
        if lo[node] == -1 or hi[node] == -1:
            if lo[node] != hi[node]:
                raise ValueError("a leaf must have left == right == -1")
        elif not (0 <= feat[node] < n_features and node < lo[node] < k and node < hi[node] < k):
            raise ValueError("invalid internal node")
    feat_l, thr_l, lo_l, hi_l, val_l = feat.tolist(), thr.tolist(), lo.tolist(), hi.tolist(), val.tolist()
    out = np.empty(a.shape[0])
    for i, row in enumerate(a.tolist()):
        node = 0
        while lo_l[node] != -1:
            node = lo_l[node] if row[feat_l[node]] <= thr_l[node] else hi_l[node]
        out[i] = val_l[node]
    return out


def rolling_max(x: ArrayLike, window: int) -> NDArray[np.float64]:
    """Maximum over each full window (no padding), written the common vectorized way."""
    a = _vector(x)
    w = _window(window, a.size)
    return np.lib.stride_tricks.sliding_window_view(a, w).max(axis=-1)
