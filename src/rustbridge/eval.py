import importlib
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import platform
import sys

import numpy as np

from .integrity import check


def load_reference(root: Path):
    spec = importlib.util.spec_from_file_location("rustbridge_public_reference", root / "benchmarks/reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_candidate(name: str, root: Path):
    return load_reference(root) if name == "reference" else importlib.import_module(name)


def load_corpus(root: Path):
    hashes = check(root)
    contracts = json.loads((root / "benchmarks/contracts.json").read_text())
    cases = json.loads((root / "benchmarks/cases.json").read_text())["cases"]
    return {t["id"]: t for t in contracts["tasks"]}, cases, hashes


def compare(actual, expected, contract: dict) -> tuple[bool, str, float | None]:
    try:
        a, b = np.asarray(actual), np.asarray(expected)
        if a.shape != b.shape:
            return False, f"shape mismatch: {a.shape} != {b.shape}", None
        if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
            return False, "non-numeric or non-finite output", None
        a, b = a.astype(np.float64), b.astype(np.float64)
        error = float(np.max(np.abs(a - b))) if a.size else 0.0
        ok = bool(np.allclose(a, b, atol=contract["atol"], rtol=contract["rtol"], equal_nan=False))
        return ok, "pass" if ok else "numeric mismatch", error
    except (ValueError, TypeError, OverflowError) as exc:
        return False, f"invalid output: {exc}", None


def verify(root: Path, candidate: str, split: str = "all", task: str | None = None):
    contracts, cases, hashes = load_corpus(root)
    module = load_candidate(candidate, root)
    results = []
    for case in cases:
        if (split != "all" and case["split"] != split) or (task and case["task"] != task):
            continue
        error = None
        fn = getattr(module, case["task"], None)
        if not callable(fn):
            passed, reason = False, "missing function"
        else:
            inputs = deepcopy(case["args"])
            try:
                output = fn(*inputs)
            except Exception as exc:
                passed = type(exc) is ValueError and case.get("expected_error") == "ValueError"
                reason = "expected error" if passed else f"unexpected {type(exc).__name__}: {exc}"
            else:
                if "expected_error" in case:
                    passed, reason = False, f"expected {case['expected_error']}"
                else:
                    passed, reason, error = compare(output, case["expected"], contracts[case["task"]])
            if inputs != case["args"]:
                passed, reason = False, "input mutation"
        results.append({"id": case["id"], "task": case["task"], "split": case["split"], "passed": passed, "reason": reason, "max_abs_error": error})
    check(root)
    if not results:
        raise ValueError("No cases selected")
    return {"candidate": candidate, "split": split, "task": task, "passed": sum(r["passed"] for r in results), "total": len(results), "all_passed": all(r["passed"] for r in results), "corpus_hashes": hashes, "results": results}


def _time(fn, args, repeats: int) -> float:
    for _ in range(3):
        fn(*args)
    samples = []
    for _ in range(repeats):
        start = perf_counter_ns()
        fn(*args)
        samples.append((perf_counter_ns() - start) / 1e6)
    return median(samples)


def benchmark(root: Path, candidate: str, rows: int = 1024, cols: int = 16, repeats: int = 15):
    if not (1 <= rows <= 100000 and 1 <= cols <= 512 and rows * cols <= 2_000_000 and 3 <= repeats <= 1000):
        raise ValueError("invalid benchmark size or repeats")
    verification = verify(root, candidate)
    if not verification["all_passed"]:
        raise ValueError("Benchmark refused: public acceptance cases failed")
    ref, cand = load_reference(root), load_candidate(candidate, root)
    contracts, _, hashes = load_corpus(root)
    rng = np.random.default_rng(2718)
    matrix = rng.normal(size=(rows, cols))
    vector = rng.normal(size=rows)
    weights = rng.normal(size=cols)
    native_inputs = {"standardize": (matrix,), "minmax": (matrix,), "row_l2": (matrix,), "linear_scores": (matrix, weights, 0.25), "clip_vector": (vector, -0.5, 0.5), "moving_average": (vector, min(5, rows))}
    results = []
    for task, args in native_inputs.items():
        py_fn, rust_fn = getattr(ref, task), getattr(cand, task)
        def candidate_adapter(*original):
            return np.asarray(rust_fn(*(x.tolist() if isinstance(x, np.ndarray) else x for x in original)))
        passed, reason, error = compare(candidate_adapter(*args), py_fn(*args), contracts[task])
        if not passed:
            raise ValueError(f"Benchmark workload parity failed: {task}: {reason}")
        py_ms, candidate_ms = _time(py_fn, args, repeats), _time(candidate_adapter, args, repeats)
        results.append({"task": task, "python_median_ms": py_ms, "candidate_median_ms": candidate_ms, "speedup": py_ms / candidate_ms if candidate_ms else None, "max_abs_error": error})
    return {"candidate": candidate, "measurement": "Python ndarray -> candidate list protocol -> ndarray, including both conversions; NumPy receives ndarray directly; wall time, single process, warmups=3; not kernel-only", "rows": rows, "cols": cols, "repeats": repeats, "seed": 2718, "environment": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(), "processor": platform.processor()}, "corpus_hashes": hashes, "results": results}
