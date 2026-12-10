"""Hypothesis input generators per task, derived from the suites' contracts.

Each strategy yields an argument tuple. Arrays come out as NumPy arrays in a random memory layout
(C order, Fortran order or a strided view) so array-native candidates are exercised on real strides.
A fraction of examples is deliberately out of contract to check that errors are raised the same way.
"""
import numpy as np
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

LIMIT = 1e6
FINITE = st.floats(-LIMIT, LIMIT, allow_nan=False, allow_infinity=False)
# Values that stress cancellation and rounding: large magnitudes near the limit plus tiny ones.
STRESS = st.one_of(FINITE, st.sampled_from([LIMIT, -LIMIT, LIMIT - 0.5, 1e-300, -1e-300, 0.0, 1.0, 0.1]))


def _layout(draw, a: np.ndarray) -> np.ndarray:
    kind = draw(st.sampled_from(["c", "f", "strided"]))
    if kind == "f":
        return np.asfortranarray(a)
    if kind == "strided":
        return np.repeat(a, 2, axis=-1)[..., ::2]
    return a


def _vector(draw, min_size: int = 1, max_size: int = 40) -> np.ndarray:
    n = draw(st.integers(min_size, max_size))
    return _layout(draw, draw(hnp.arrays(np.float64, n, elements=STRESS)))


def _matrix(draw, max_rows: int = 12, max_cols: int = 6, cols: int | None = None) -> np.ndarray:
    shape = (draw(st.integers(1, max_rows)), cols or draw(st.integers(1, max_cols)))
    return _layout(draw, draw(hnp.arrays(np.float64, shape, elements=STRESS)))


def _corrupt(draw, args: tuple) -> tuple:
    """Break the first array argument in a way every reference rejects with ValueError."""
    first = np.array(args[0], dtype=np.float64)
    how = draw(st.sampled_from(["nan", "inf", "too_large", "empty", "wrong_ndim"]))
    if how == "empty":
        first = np.empty((0,) * first.ndim)
    elif how == "wrong_ndim":
        first = first.reshape(-1, 1) if first.ndim == 1 else first.reshape(-1)
        if first.ndim == 1 and first.size == 1:
            first = first.reshape(1, 1, 1)
    else:
        flat = first.reshape(-1)
        flat[draw(st.integers(0, flat.size - 1))] = {"nan": np.nan, "inf": np.inf, "too_large": 2 * LIMIT}[how]
    return (first,) + tuple(args[1:])


@st.composite
def standardize(draw):
    return (_matrix(draw),)


@st.composite
def linear_scores(draw):
    x = _matrix(draw)
    return (x, _layout(draw, draw(hnp.arrays(np.float64, x.shape[1], elements=STRESS))), draw(FINITE))


@st.composite
def clip_vector(draw):
    lo, hi = sorted((draw(FINITE), draw(FINITE)))
    return (_vector(draw), lo, hi)


@st.composite
def windowed(draw):
    x = _vector(draw)
    return (x, draw(st.integers(1, x.size)))


@st.composite
def ewma(draw):
    alpha = draw(st.one_of(st.floats(0.0, 1.0, exclude_min=True), st.sampled_from([1.0, 1e-12, 0.5])))
    return (_vector(draw, max_size=60), alpha)


@st.composite
def dtw_distance(draw):
    return (_vector(draw, max_size=25), _vector(draw, max_size=25))


@st.composite
def tree_predict(draw):
    n_features = draw(st.integers(1, 4))
    x = _matrix(draw, cols=n_features)
    depth = draw(st.integers(0, 4))
    feature, threshold, left, right, value = [], [], [], [], []
    samples = np.asarray(x).reshape(-1).tolist()

    def build(level: int) -> int:
        node = len(feature)
        feature.append(-2)
        threshold.append(0.0)
        left.append(-1)
        right.append(-1)
        value.append(draw(FINITE))
        if level < depth and draw(st.booleans() if level else st.just(True)):
            feature[node] = draw(st.integers(0, n_features - 1))
            # Thresholds equal to sample values exercise the `<=` boundary.
            threshold[node] = draw(st.one_of(FINITE, st.sampled_from(samples)))
            left[node] = build(level + 1)
            right[node] = build(level + 1)
        return node

    build(0)
    ints = lambda xs: np.asarray(xs, dtype=np.int64)
    return (x, ints(feature), np.asarray(threshold), ints(left), ints(right), np.asarray(value))


VALID = {
    "standardize": standardize(),
    "minmax": standardize(),
    "row_l2": standardize(),
    "linear_scores": linear_scores(),
    "clip_vector": clip_vector(),
    "moving_average": windowed(),
    "ewma": ewma(),
    "dtw_distance": dtw_distance(),
    "tree_predict": tree_predict(),
    "rolling_max": windowed(),
}


def strategy(task: str, invalid: bool = False):
    """Valid inputs for `task`, or (invalid=True) inputs corrupted so every reference must raise ValueError."""
    if task not in VALID:
        raise ValueError(f"no input strategy for task {task!r}")
    valid = VALID[task]
    if not invalid:
        return valid

    @st.composite
    def corrupted(draw):
        return _corrupt(draw, draw(valid))

    return corrupted()
