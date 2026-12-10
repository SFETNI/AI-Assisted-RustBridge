import json
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from rustbridge.cli import main
from rustbridge.decide import decide, to_markdown, verdict
from rustbridge.eval import benchmark, load_candidate, load_reference, verify
from rustbridge.fuzz import fuzz
from rustbridge.integrity import check

ROOT = Path(__file__).resolve().parents[1]
NUMBA = str(ROOT / "examples/baselines/numba_loops.py")


def module(name, **functions):
    mod = types.ModuleType(name)
    for key, fn in functions.items():
        setattr(mod, key, fn)
    return mod


def test_loops_suite_frozen_and_reference_passes():
    assert len(check(ROOT, "loops-v1")) == 4
    report = verify(ROOT, "reference", suite="loops-v1")
    assert report["passed"] == report["total"] == 32


def test_unknown_suite_rejected():
    with pytest.raises(ValueError, match="unknown suite"):
        check(ROOT, "nope")


def test_loops_tampering_detected(tmp_path):
    shutil.copytree(ROOT / "benchmarks", tmp_path / "benchmarks")
    p = tmp_path / "benchmarks/loops-v1/reference.py"
    p.write_text(p.read_text() + "\n")
    with pytest.raises(ValueError, match="integrity failed"):
        check(tmp_path, "loops-v1")


def test_file_candidate_missing():
    with pytest.raises(ImportError, match="not found"):
        load_candidate("does/not/exist.py", ROOT)


@pytest.mark.parametrize("suite", ["core-v1", "loops-v1"])
@pytest.mark.parametrize("protocol", ["list", "ndarray"])
def test_reference_fuzzes_clean_against_itself(suite, protocol):
    report = fuzz(ROOT, "reference", suite=suite, examples=25, protocol=protocol)
    assert report["all_passed"], [r for r in report["results"] if not r["passed"]]


def test_fuzz_finds_numeric_bug_and_shrinks(monkeypatch):
    ref = load_reference(ROOT, "loops-v1")

    def ewma(x, alpha):  # wrong recurrence weight once the series has 3+ points
        out = np.array(ref.ewma(x, alpha), dtype=float)
        if out.size > 2:
            out[2:] += 1e-3
        return out

    monkeypatch.setitem(sys.modules, "bad_ewma", module("bad_ewma", ewma=ewma))
    report = fuzz(ROOT, "bad_ewma", suite="loops-v1", task="ewma", examples=100, invalid=False)
    result = report["results"][0]
    assert not result["passed"]
    assert result["counterexample"]["reason"] == "numeric mismatch"
    assert result["counterexample"]["args"][0]["shape"] == [3]  # shrunk to the smallest failing length


def test_fuzz_flags_wrong_exception_type(monkeypatch):
    ref = load_reference(ROOT)

    def standardize(x):
        a = np.asarray(x, dtype=float)
        if a.ndim != 2:
            raise TypeError("expected 2-D")
        return ref.standardize(a)

    monkeypatch.setitem(sys.modules, "wrong_exc", module("wrong_exc", standardize=standardize))
    result = fuzz(ROOT, "wrong_exc", task="standardize", examples=200)["results"][0]
    assert not result["passed"]
    assert "TypeError" in result["counterexample"]["reason"]


def test_fuzz_detects_in_place_mutation(monkeypatch):
    ref = load_reference(ROOT, "loops-v1")

    def rolling_max(x, window):
        result = ref.rolling_max(x, window)
        if isinstance(x, np.ndarray) and x.flags.writeable:
            x[...] = 0.0
        return result

    monkeypatch.setitem(sys.modules, "mutator", module("mutator", rolling_max=rolling_max))
    result = fuzz(ROOT, "mutator", suite="loops-v1", task="rolling_max", examples=50, protocol="ndarray", invalid=False)["results"][0]
    assert not result["passed"]
    assert result["counterexample"]["reason"] == "input mutation"


def test_fuzz_exercises_strided_layouts(monkeypatch):
    seen = set()
    ref = load_reference(ROOT)

    def row_l2(x):
        seen.add("C" if x.flags.c_contiguous else "F" if x.flags.f_contiguous else "strided")
        return ref.row_l2(x)

    monkeypatch.setitem(sys.modules, "layout_spy", module("layout_spy", row_l2=row_l2))
    assert fuzz(ROOT, "layout_spy", task="row_l2", examples=100, protocol="ndarray", invalid=False)["all_passed"]
    assert "strided" in seen


@pytest.mark.parametrize(
    "rust_ms,baselines,expected",
    [
        (10.0, {}, "KEEP_PYTHON"),
        (1.0, {}, "MIGRATE_RUST"),
        (1.0, {"numba": {"status": "ok", "median_ms": 1.2}}, "PREFER_NUMBA"),
        (1.0, {"numba": {"status": "ok", "median_ms": 5.0}}, "MIGRATE_RUST"),
        (1.0, {"numba": {"status": "workload parity failed"}}, "MIGRATE_RUST"),
    ],
)
def test_verdict_rules(rust_ms, baselines, expected):
    entry = {"python_median_ms": 10.0, "candidate_median_ms": rust_ms, "baselines": baselines}
    assert verdict(True, "", entry, 1.5)[0] == expected


def test_verdict_rejects_incorrect_before_timing():
    assert verdict(False, "fuzz: numeric mismatch", None, 1.5) == ("REJECT", "fuzz: numeric mismatch")


def test_numba_baseline_verified_and_timed():
    report = benchmark(ROOT, "reference", rows=16, cols=2, repeats=3, suite="loops-v1", protocol="ndarray", baselines=(NUMBA,))
    assert not report["excluded_baselines"]
    assert all(r["baselines"][NUMBA]["status"] == "ok" for r in report["results"])


def test_broken_baseline_is_excluded(monkeypatch):
    monkeypatch.setitem(sys.modules, "empty_baseline", module("empty_baseline"))
    report = benchmark(ROOT, "reference", rows=8, cols=2, repeats=3, suite="loops-v1", baselines=("empty_baseline",))
    assert "empty_baseline" in report["excluded_baselines"]


def test_decide_end_to_end_reference_keeps_python(tmp_path):
    out, md = tmp_path / "d.json", tmp_path / "d.md"
    argv = ["--root", str(ROOT), "--suite", "loops-v1", "--output", str(out), "decide", "--candidate", "reference", "--examples", "15", "--rows", "16", "--cols", "2", "--repeats", "3", "--markdown", str(md)]
    assert main(argv) == 0
    report = json.loads(out.read_text())
    assert {d["verdict"] for d in report["decisions"]} == {"KEEP_PYTHON"}
    assert "| ewma |" in md.read_text(encoding="utf-8")


def test_decide_rejects_and_reports_counterexample(monkeypatch):
    ref = load_reference(ROOT, "loops-v1")
    bad = module("half_bad", ewma=ref.ewma, dtw_distance=lambda a, b: ref.dtw_distance(a, b) * 1.01, tree_predict=ref.tree_predict, rolling_max=ref.rolling_max)
    monkeypatch.setitem(sys.modules, "half_bad", bad)
    report = decide(ROOT, "half_bad", suite="loops-v1", examples=15, rows=16, cols=2, repeats=3)
    by_task = {d["task"]: d for d in report["decisions"]}
    assert by_task["dtw_distance"]["verdict"] == "REJECT"
    assert by_task["ewma"]["verdict"] == "NO_TIMING"  # benchmark is gated on all public cases passing
    assert "Minimal counterexamples" in to_markdown(report) or by_task["dtw_distance"]["public_cases"] != "7/7"


def test_verdict_depends_on_size_is_never_collapsed():
    from rustbridge.decide import combine
    per = [{"size": "8x2", "verdict": "KEEP_PYTHON", "reason": "a"}, {"size": "64x4", "verdict": "MIGRATE_RUST", "reason": "b"}]
    assert combine(per)[0] == "DEPENDS_ON_SIZE"
    assert combine(per[:1]) == ("KEEP_PYTHON", "a")


def test_decide_multiple_sizes_cli(tmp_path):
    out = tmp_path / "d.json"
    argv = ["--root", str(ROOT), "--suite", "loops-v1", "--output", str(out), "decide", "--candidate", "reference", "--examples", "10", "--repeats", "3", "--size", "8x2", "--size", "16x2"]
    assert main(argv) == 0
    report = json.loads(out.read_text())
    assert report["sizes"] == ["8x2", "16x2"]
    assert all(len(d["by_size"]) == 2 for d in report["decisions"])
    assert main(argv[:-2] + ["--size", "bad"]) == 2
