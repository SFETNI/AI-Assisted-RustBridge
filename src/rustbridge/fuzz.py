"""Property-based differential testing: reference vs candidate on generated inputs."""
from pathlib import Path

import numpy as np
from hypothesis import HealthCheck, given, settings

from .eval import compare, load_candidate, load_corpus, load_reference
from .integrity import DEFAULT_SUITE, check
from .strategies import for_suite


def _to_protocol(args: tuple, protocol: str) -> tuple:
    if protocol == "list":
        return tuple(a.tolist() if isinstance(a, np.ndarray) else a for a in args)
    if protocol != "ndarray":
        raise ValueError(f"unknown protocol {protocol!r}")
    return args


class GeneratorDefect(RuntimeError):
    """The input generator produced an example on the wrong side of the contract (a harness bug)."""


def _snapshot(args: tuple) -> list:
    """Everything a caller can observe about its arguments: values, shape, strides, dtype, writeability."""
    snap = []
    for a in args:
        if isinstance(a, np.ndarray):
            snap.append(("ndarray", np.array(a, copy=True), a.shape, a.strides, a.dtype, a.flags.writeable))
        else:
            snap.append(("object", repr(a)))
    return snap


def _unchanged(args: tuple, snapshot: list) -> bool:
    for a, s in zip(args, snapshot):
        if s[0] == "ndarray":
            _, values, shape, strides, dtype, writeable = s
            if (a.shape, a.strides, a.dtype, a.flags.writeable) != (shape, strides, dtype, writeable):
                return False
            if not np.array_equal(a, values, equal_nan=True):
                return False
        elif repr(a) != s[1]:
            return False
    return True


def _outcome(fn, args: tuple):
    try:
        return "ok", fn(*args)
    except ValueError as exc:
        return "ValueError", str(exc)
    except Exception as exc:  # any other exception type is a contract violation for candidates
        return "error", f"{type(exc).__name__}: {exc}"


def check_example(ref_fn, cand_fn, args: tuple, contract: dict, protocol: str, expect_invalid: bool | None = None) -> tuple[bool, str, float | None]:
    ref_args = tuple(np.array(a, copy=True) if isinstance(a, np.ndarray) else a for a in args)
    ref_kind, expected = _outcome(ref_fn, ref_args)
    if ref_kind == "error":
        raise GeneratorDefect(f"reference raised a non-ValueError exception: {expected}")
    if expect_invalid is True and ref_kind != "ValueError":
        raise GeneratorDefect("an 'invalid' example was accepted by the reference")
    if expect_invalid is False and ref_kind != "ok":
        raise GeneratorDefect(f"a 'valid' example was rejected by the reference: {expected}")
    cand_args = _to_protocol(args, protocol)
    snapshot = _snapshot(cand_args)
    cand_kind, actual = _outcome(cand_fn, cand_args)
    if not _unchanged(cand_args, snapshot):
        return False, "input mutation (values, shape, strides, dtype or writeability changed)", None
    if ref_kind == "ValueError":
        if cand_kind == "ValueError":
            return True, "both raised ValueError", None
        got = actual if cand_kind == "error" else "a result"
        return False, f"reference raised ValueError, candidate gave {got}", None
    if cand_kind != "ok":
        return False, f"candidate raised {cand_kind}: {actual}", None
    return compare(actual, expected, contract)


def _describe(args: tuple) -> list:
    out = []
    for a in args:
        if isinstance(a, np.ndarray):
            layout = "C" if a.flags.c_contiguous else "F" if a.flags.f_contiguous else "strided"
            out.append({"dtype": str(a.dtype), "shape": list(a.shape), "layout": layout, "values": a.tolist()})
        else:
            out.append(a.item() if isinstance(a, np.generic) else a if isinstance(a, (int, float, str, bool, type(None))) else repr(a))
    return out


def _run_phase(ref_fn, cand_fn, inputs, contract: dict, protocol: str, budget: int, stats: dict, failure: dict, invalid: bool) -> bool:
    @settings(max_examples=budget, deadline=None, database=None, derandomize=True, suppress_health_check=list(HealthCheck), print_blob=False)
    @given(inputs)
    def prop(args):
        stats["examples"] += 1
        before = _describe(args)  # the input as supplied, before the candidate can touch it
        try:
            ok, reason, error = check_example(ref_fn, cand_fn, args, contract, protocol, invalid)
        except GeneratorDefect as exc:
            # The reference disagrees with the declared contract: not the candidate's fault, reported separately.
            failure.clear()
            failure.update({"reason": f"contract mismatch: {exc}", "max_abs_error": None, "args": before, "contract_mismatch": True})
            raise AssertionError(str(exc)) from None
        if reason.startswith("both raised"):
            stats["invalid"] += 1
        if error is not None:
            stats["max_abs_error"] = max(stats["max_abs_error"], error)
        if not ok:
            failure.clear()
            failure.update({"reason": reason, "max_abs_error": error, "args": before})
            raise AssertionError(reason)

    try:
        prop()
        return True
    except AssertionError:
        return False


def fuzz(root: Path, candidate: str, suite: str = DEFAULT_SUITE, task: str | None = None, examples: int = 200, protocol: str = "list", invalid: bool = True) -> dict:
    """Run `examples` generated inputs per task. Deterministic (derandomized) so reruns reproduce.

    On a failure Hypothesis shrinks to a minimal counterexample, which is reported.
    """
    if not 1 <= examples <= 100000:
        raise ValueError("examples must be between 1 and 100000")
    contracts, _, hashes = load_corpus(root, suite)
    ref, cand = load_reference(root, suite), load_candidate(candidate, root, suite)
    tasks = [task] if task else list(contracts)
    results = []
    for name in tasks:
        if name not in contracts:
            raise ValueError(f"unknown task {name!r} for suite {suite}")
        cand_fn = getattr(cand, name, None)
        if not callable(cand_fn):
            results.append({"task": name, "passed": False, "examples": 0, "reason": "missing function"})
            continue
        stats = {"examples": 0, "invalid": 0, "max_abs_error": 0.0}
        failure: dict = {}
        bad_inputs = for_suite(root, suite, name, invalid=True) if invalid else None
        phases = [("valid", examples, for_suite(root, suite, name))] + ([("invalid", max(20, examples // 4), bad_inputs)] if bad_inputs is not None else [])
        passed = True
        for phase, budget, inputs in phases:
            if not _run_phase(getattr(ref, name), cand_fn, inputs, contracts[name], protocol, budget, stats, failure, phase == "invalid"):
                failure["phase"] = phase
                passed = False
                break
        result = {"task": name, "passed": passed, "phases": [p for p, _, _ in phases], **stats}
        if not passed:
            result["counterexample"] = failure
            if failure.get("contract_mismatch"):
                result["contract_mismatch"] = True
        results.append(result)
    check(root, suite)
    return {
        "suite": suite,
        "candidate": candidate,
        "protocol": protocol,
        "examples_per_task": examples,
        "invalid_inputs": invalid,
        "method": "Hypothesis property-based differential testing against the frozen reference; derandomized; a valid-input phase, then an out-of-contract phase (examples/4, min 20) where the candidate must raise ValueError like the reference; arrays in C, Fortran and strided layouts",
        "all_passed": all(r["passed"] for r in results),
        "corpus_hashes": hashes,
        "results": results,
    }
