from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Callable

import numpy as np

import signal_features_rs as candidate


REFERENCE_PATH = Path(__file__).resolve().parent.parent / "signal_features.py"
SPEC = importlib.util.spec_from_file_location("signal_features_reference", REFERENCE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("could not load the Python reference")
reference = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reference)

RNG = np.random.default_rng(20261210)
DTYPES = (np.float64, np.float32, np.int64)
LAYOUTS = ("c", "f", "strided", "list")


def vector_input(values: np.ndarray, dtype: np.dtype, layout: str):
    array = np.asarray(values, dtype=dtype)
    if layout == "c":
        return np.ascontiguousarray(array)
    if layout == "f":
        return np.asfortranarray(array)
    if layout == "strided":
        storage = np.empty(array.size * 2, dtype=dtype)
        storage[::2] = array
        storage[1::2] = 0
        return storage[::2]
    return array.tolist()


def matrix_input(values: np.ndarray, dtype: np.dtype, layout: str):
    array = np.asarray(values, dtype=dtype)
    if layout == "c":
        return np.ascontiguousarray(array)
    if layout == "f":
        return np.asfortranarray(array)
    if layout == "strided":
        storage = np.empty((array.shape[0] * 2, array.shape[1] * 2), dtype=dtype)
        storage[::2, ::2] = array
        storage[1::2, :] = 0
        storage[:, 1::2] = 0
        return storage[::2, ::2]
    return array.tolist()


def snapshot(value):
    return value.copy() if isinstance(value, np.ndarray) else None


def assert_unchanged(value, before) -> None:
    if before is not None and not np.array_equal(value, before, equal_nan=True):
        raise AssertionError("candidate mutated an input")


def compare(
    name: str,
    args: tuple,
    expected_dtype: np.dtype,
    *,
    atol: float,
    rtol: float,
) -> None:
    before = tuple(snapshot(value) for value in args)
    expected = getattr(reference, name)(*args)
    actual = getattr(candidate, name)(*args)
    if actual.dtype != expected_dtype:
        raise AssertionError(f"{name}: expected dtype {expected_dtype}, got {actual.dtype}")
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape mismatch {actual.shape} != {expected.shape}")
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
    for value, saved in zip(args, before, strict=True):
        assert_unchanged(value, saved)


def valid_cases() -> dict[str, int]:
    counts = {"detect_peaks": 0, "haversine_km": 0, "knn_mean_distance": 0}
    for repetition in range(25):
        for dtype in DTYPES:
            for layout in LAYOUTS:
                n = int(RNG.integers(1, 61))
                if np.issubdtype(dtype, np.integer):
                    values = RNG.integers(-1000, 1001, size=n)
                    threshold = float(RNG.integers(-1000, 1001))
                else:
                    values = RNG.uniform(-1000.0, 1000.0, size=n)
                    threshold = float(RNG.uniform(-1000.0, 1000.0))
                x = vector_input(values, dtype, layout)
                refractory_value = int(RNG.integers(0, n + 1))
                refractory = (
                    np.int64(refractory_value) if repetition % 2 else refractory_value
                )
                compare(
                    "detect_peaks",
                    (x, threshold, refractory),
                    np.dtype(np.int64),
                    atol=0.0,
                    rtol=0.0,
                )
                counts["detect_peaks"] += 1

                n = int(RNG.integers(1, 41))
                coordinates = (
                    RNG.uniform(-90.0, 90.0, size=n),
                    RNG.uniform(-180.0, 180.0, size=n),
                    RNG.uniform(-90.0, 90.0, size=n),
                    RNG.uniform(-180.0, 180.0, size=n),
                )
                if np.issubdtype(dtype, np.integer):
                    coordinates = tuple(np.trunc(item) for item in coordinates)
                args = tuple(vector_input(item, dtype, layout) for item in coordinates)
                compare(
                    "haversine_km",
                    args,
                    np.dtype(np.float64),
                    atol=1.0e-3,
                    rtol=1.0e-9,
                )
                counts["haversine_km"] += 1

                rows = int(RNG.integers(2, 26))
                cols = int(RNG.integers(1, 6))
                points = RNG.uniform(-1000.0, 1000.0, size=(rows, cols))
                if np.issubdtype(dtype, np.integer):
                    points = np.trunc(points)
                points_arg = matrix_input(points, dtype, layout)
                k_value = int(RNG.integers(1, rows))
                k = np.int32(k_value) if repetition % 2 else k_value
                compare(
                    "knn_mean_distance",
                    (points_arg, k),
                    np.dtype(np.float64),
                    atol=1.0e-9,
                    rtol=1.0e-9,
                )
                counts["knn_mean_distance"] += 1
    return counts


def expect_value_error(function: Callable, args: tuple) -> None:
    try:
        function(*args)
    except ValueError:
        return
    except Exception as error:
        raise AssertionError(
            f"{function.__module__}.{function.__name__} raised {type(error).__name__}"
        ) from error
    raise AssertionError(f"{function.__module__}.{function.__name__} accepted invalid input")


def invalid_cases() -> int:
    cases = [
        ("detect_peaks", (np.ones((2, 2)), 0.0, 0)),
        ("detect_peaks", ([], 0.0, 0)),
        ("detect_peaks", ([0.0, np.nan], 0.0, 0)),
        ("detect_peaks", ([0.0, np.inf], 0.0, 0)),
        ("detect_peaks", ([1.0e6 + 1.0], 0.0, 0)),
        ("detect_peaks", ([0.0], np.nan, 0)),
        ("detect_peaks", ([0.0], np.inf, 0)),
        ("detect_peaks", ([0.0], 1.0e6 + 1.0, 0)),
        ("haversine_km", (np.ones((1, 1)), [0.0], [0.0], [0.0])),
        ("haversine_km", ([], [], [], [])),
        ("haversine_km", ([np.nan], [0.0], [0.0], [0.0])),
        ("haversine_km", ([91.0], [0.0], [0.0], [0.0])),
        ("haversine_km", ([0.0], [181.0], [0.0], [0.0])),
        ("haversine_km", ([0.0, 1.0], [0.0], [0.0], [0.0])),
        ("knn_mean_distance", (np.ones(3), 1)),
        ("knn_mean_distance", (np.empty((0, 2)), 1)),
        ("knn_mean_distance", (np.empty((2, 0)), 1)),
        ("knn_mean_distance", (np.ones((1, 2)), 1)),
        ("knn_mean_distance", (np.array([[0.0], [np.nan]]), 1)),
        ("knn_mean_distance", (np.array([[0.0], [np.inf]]), 1)),
        ("knn_mean_distance", (np.array([[0.0], [1001.0]]), 1)),
    ]
    strict_values = (True, 1.0, "1", None)
    for value in strict_values:
        cases.append(("detect_peaks", ([0.0], 0.0, value)))
        cases.append(("knn_mean_distance", ([[0.0], [1.0]], value)))
    cases.extend(
        [
            ("detect_peaks", ([0.0], 0.0, -1)),
            ("detect_peaks", ([0.0], 0.0, 2)),
            ("detect_peaks", ([0.0], 0.0, np.uint64(2**64 - 1))),
            ("knn_mean_distance", ([[0.0], [1.0]], 0)),
            ("knn_mean_distance", ([[0.0], [1.0]], 2)),
            ("knn_mean_distance", ([[0.0], [1.0]], np.uint64(2**64 - 1))),
        ]
    )

    for name, args in cases:
        expect_value_error(getattr(reference, name), args)
        expect_value_error(getattr(candidate, name), args)
    return len(cases)


def main() -> None:
    counts = valid_cases()
    invalid_count = invalid_cases()
    print(
        "valid parity passed: "
        + ", ".join(f"{name}={count}" for name, count in counts.items())
    )
    print(f"invalid ValueError parity passed: {invalid_count} cases")
    print("input mutation checks passed; output dtypes and shapes passed")


if __name__ == "__main__":
    main()
