import importlib
import importlib.util
import json
import platform
import sys
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from . import contract as contract_suite
from .integrity import DEFAULT_SUITE, check, suite_info
from .workloads import describe, workloads

PROTOCOLS = ("list", "ndarray")


def _load_file(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    # Registered like a normal import so tools that look modules up by name (e.g. Numba's cache) work.
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def load_reference(root: Path, suite: str = DEFAULT_SUITE):
    if contract_suite.is_contract(suite):
        c = contract_suite.load_for(root, suite)
        return _load_file(c.reference, "rustbridge_contract_reference_" + "".join(ch if ch.isalnum() else "_" for ch in c.name))
    name = "rustbridge_public_reference_" + suite.replace("-", "_")
    return _load_file(root / suite_info(suite)["dir"] / "reference.py", name)


def load_candidate(name: str, root: Path, suite: str = DEFAULT_SUITE):
    """`reference` (harness smoke test), a path to a .py file, or an importable module name."""
    if name == "reference":
        return load_reference(root, suite)
    if name.endswith(".py"):
        path = Path(name)
        if not path.is_file():
            raise ImportError(f"candidate file not found: {name}")
        path = path.resolve()
        # Load under the file's natural module name when free (or already this file): tools that cache by
        # module name, such as Numba's on-disk cache, then agree with a normal `import` of the same file.
        existing = sys.modules.get(path.stem)
        if existing is None or Path(getattr(existing, "__file__", "") or "").resolve() == path:
            return existing if existing is not None else _load_file(path, path.stem)
        return _load_file(path, "rustbridge_candidate_" + path.stem)
    return importlib.import_module(name)


def load_corpus(root: Path, suite: str = DEFAULT_SUITE):
    hashes = check(root, suite)
    if contract_suite.is_contract(suite):
        c = contract_suite.load_for(root, suite)
        return contract_suite.tolerances(c), json.loads(c.cases_path.read_text(encoding="utf-8"))["cases"], hashes
    base = root / suite_info(suite)["dir"]
    contracts = json.loads((base / "contracts.json").read_text())
    cases = json.loads((base / "cases.json").read_text())["cases"]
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


def verify(root: Path, candidate: str, split: str = "all", task: str | None = None, suite: str = DEFAULT_SUITE):
    contracts, cases, hashes = load_corpus(root, suite)
    module = load_candidate(candidate, root, suite)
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
    check(root, suite)
    if not results:
        raise ValueError("No cases selected")
    return {"suite": suite, "candidate": candidate, "split": split, "task": task, "passed": sum(r["passed"] for r in results), "total": len(results), "all_passed": all(r["passed"] for r in results), "corpus_hashes": hashes, "results": results}


def adapt(fn, protocol: str):
    """Wrap a candidate so it receives the workload in its declared protocol and returns an ndarray."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}")
    if protocol == "ndarray":
        return lambda *args: np.asarray(fn(*args))
    return lambda *args: np.asarray(fn(*(x.tolist() if isinstance(x, np.ndarray) else x for x in args)))


def _time(fn, args, repeats: int, warmups: int = 3) -> float:
    for _ in range(warmups):
        fn(*args)
    samples = []
    for _ in range(repeats):
        start = perf_counter_ns()
        fn(*args)
        samples.append((perf_counter_ns() - start) / 1e6)
    return median(samples)


def benchmark(root: Path, candidate: str, rows: int = 1024, cols: int = 16, repeats: int = 15, suite: str = DEFAULT_SUITE, protocol: str = "list", baselines: tuple[str, ...] = (), tasks: tuple[str, ...] | None = None):
    """Parity-gated timing of the Python reference, optional baselines and the candidate.

    The candidate must pass every public case of the suite. A baseline that fails verification is
    reported as excluded rather than timed.
    """
    if not (1 <= rows <= 100000 and 1 <= cols <= 512 and rows * cols <= 2_000_000 and 3 <= repeats <= 1000):
        raise ValueError("invalid benchmark size or repeats")
    verification = verify(root, candidate, suite=suite)
    if not verification["all_passed"]:
        raise ValueError("Benchmark refused: public acceptance cases failed")
    ref, cand = load_reference(root, suite), load_candidate(candidate, root, suite)
    contracts, _, hashes = load_corpus(root, suite)
    baseline_modules = {}
    excluded = {}
    for name in baselines:
        report = verify(root, name, suite=suite)
        if report["all_passed"]:
            baseline_modules[name] = load_candidate(name, root, suite)
        else:
            excluded[name] = f"failed {report['total'] - report['passed']}/{report['total']} public cases"
    if contract_suite.is_contract(suite):
        c = contract_suite.load_for(root, suite)
        sizes, work = contract_suite.describe(c, rows, cols), contract_suite.workloads(c, rows, cols)
    else:
        sizes, work = describe(suite, rows, cols), workloads(suite, rows, cols)
    results = []
    for task, args in work.items():
        if tasks and task not in tasks:
            continue
        py_fn, cand_fn = getattr(ref, task), adapt(getattr(cand, task), protocol)
        expected = py_fn(*args)
        passed, reason, error = compare(cand_fn(*args), expected, contracts[task])
        if not passed:
            raise ValueError(f"Benchmark workload parity failed: {task}: {reason}")
        py_ms, candidate_ms = _time(py_fn, args, repeats), _time(cand_fn, args, repeats)
        entry = {"task": task, "size": sizes.get(task, sizes.get("matrix")), "python_median_ms": py_ms, "candidate_median_ms": candidate_ms, "speedup": py_ms / candidate_ms if candidate_ms else None, "max_abs_error": error, "baselines": {}}
        for name, module in baseline_modules.items():
            fn = getattr(module, task, None)
            if not callable(fn):
                entry["baselines"][name] = {"status": "missing function"}
                continue
            fn = adapt(fn, "ndarray")
            ok, why, _ = compare(fn(*args), expected, contracts[task])
            if not ok:
                entry["baselines"][name] = {"status": f"workload parity failed: {why}"}
                continue
            ms = _time(fn, args, repeats)
            entry["baselines"][name] = {"status": "ok", "median_ms": ms, "speedup": py_ms / ms if ms else None}
        results.append(entry)
    return {
        "suite": suite,
        "candidate": candidate,
        "protocol": protocol,
        "measurement": f"wall time of one call, median of {repeats} after 3 warmups, single process; protocol '{protocol}' "
        + ("passes NumPy arrays directly" if protocol == "ndarray" else "converts arrays to Python lists before the call (conversion included)")
        + "; Python reference and baselines receive NumPy arrays",
        "rows": rows,
        "cols": cols,
        "repeats": repeats,
        "seed": 2718,
        "excluded_baselines": excluded,
        "environment": environment(),
        "corpus_hashes": hashes,
        "results": results,
    }


def environment() -> dict:
    return {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(), "processor": platform.processor(), "machine": platform.machine()}
