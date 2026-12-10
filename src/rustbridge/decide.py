"""Evidence-backed migration verdict per task: fixed cases + fuzzing + parity-gated benchmark."""
from pathlib import Path

from .eval import benchmark, environment, verify
from .fuzz import fuzz
from .integrity import DEFAULT_SUITE

RULES_VERSION = "verdict-rules/1"
RULES = (
    "REJECT if the candidate fails any public case or any fuzz example (correctness is a gate, not a score).",
    "KEEP_PYTHON if the candidate is not at least `min_gain` times faster than the Python reference.",
    "PREFER_<baseline> if a verified baseline (e.g. Numba) is within `min_gain` of the candidate: similar speed without a Rust build.",
    "MIGRATE_RUST otherwise: correct, and at least `min_gain` times faster than every verified alternative.",
)


def verdict(correct: bool, why_not: str, entry: dict | None, min_gain: float, no_timing: str = "") -> tuple[str, str]:
    if not correct:
        return "REJECT", why_not
    if entry is None:
        return "NO_TIMING", no_timing or "correct, but no benchmark workload for this task"
    py_ms, rust_ms = entry["python_median_ms"], entry["candidate_median_ms"]
    vs_python = py_ms / rust_ms
    if vs_python < min_gain:
        return "KEEP_PYTHON", f"candidate is {vs_python:.2f}x the Python reference (needs >= {min_gain}x)"
    timed = {name: b["median_ms"] for name, b in entry["baselines"].items() if b.get("status") == "ok"}
    if timed:
        best_name, best_ms = min(timed.items(), key=lambda kv: kv[1])
        vs_best = best_ms / rust_ms
        if vs_best < min_gain:
            label = Path(best_name).stem if best_name.endswith(".py") else best_name
            return f"PREFER_{label.upper()}", f"{label} is within {min_gain}x of the candidate ({vs_best:.2f}x); candidate is {vs_python:.1f}x Python"
        return "MIGRATE_RUST", f"candidate is {vs_python:.1f}x Python and {vs_best:.1f}x the best baseline ({best_name})"
    return "MIGRATE_RUST", f"candidate is {vs_python:.1f}x Python; no baseline supplied"


def decide(root: Path, candidate: str, suite: str = DEFAULT_SUITE, protocol: str = "list", baselines: tuple[str, ...] = (), examples: int = 200, rows: int = 1024, cols: int = 16, repeats: int = 15, min_gain: float = 1.5) -> dict:
    if min_gain < 1.0:
        raise ValueError("min_gain must be >= 1.0")
    fixed = verify(root, candidate, suite=suite)
    fuzzed = fuzz(root, candidate, suite=suite, examples=examples, protocol=protocol)
    timing = None
    timing_error = "" if fixed["all_passed"] else "not timed: the benchmark only runs when every public case of the suite passes"
    if fixed["all_passed"]:
        # Only tasks that also survive fuzzing are timed; a failed task is rejected anyway.
        ok_tasks = tuple(r["task"] for r in fuzzed["results"] if r["passed"])
        if ok_tasks:
            try:
                timing = benchmark(root, candidate, rows, cols, repeats, suite, protocol, baselines, ok_tasks)
            except ValueError as exc:
                timing_error = str(exc)
    tasks = sorted({r["task"] for r in fixed["results"]}, key=[r["task"] for r in fuzzed["results"]].index)
    decisions = []
    for task in tasks:
        cases = [r for r in fixed["results"] if r["task"] == task]
        fz = next(r for r in fuzzed["results"] if r["task"] == task)
        failed_cases = [f"{r['id']}: {r['reason']}" for r in cases if not r["passed"]]
        why_not = "; ".join(failed_cases[:3]) if failed_cases else ""
        if not fz["passed"]:
            why_not = (why_not + "; " if why_not else "") + f"fuzz: {fz.get('counterexample', {}).get('reason', fz.get('reason', 'failed'))}"
        if not why_not and timing_error.startswith(f"Benchmark workload parity failed: {task}:"):
            why_not = timing_error
        entry = next((e for e in timing["results"] if e["task"] == task), None) if timing else None
        label, reason = verdict(not why_not, why_not, entry, min_gain, timing_error)
        decisions.append({
            "task": task,
            "verdict": label,
            "reason": reason,
            "public_cases": f"{sum(r['passed'] for r in cases)}/{len(cases)}",
            "fuzz": f"{'pass' if fz['passed'] else 'FAIL'} ({fz['examples']} examples)",
            "counterexample": fz.get("counterexample"),
            "timing": entry,
        })
    return {
        "suite": suite,
        "candidate": candidate,
        "protocol": protocol,
        "baselines": list(baselines),
        "rules_version": RULES_VERSION,
        "rules": list(RULES),
        "min_gain": min_gain,
        "decisions": decisions,
        "benchmark_measurement": timing["measurement"] if timing else None,
        "excluded_baselines": timing["excluded_baselines"] if timing else {},
        "environment": environment(),
        "corpus_hashes": fixed["corpus_hashes"],
    }


def _ms(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}" if value < 10 else f"{value:.1f}"


def to_markdown(report: dict) -> str:
    names = report["baselines"]
    short = [Path(n).stem if n.endswith(".py") else n for n in names]
    head = ["Task", "Public cases", "Fuzz", "Python ms"] + [f"{s} ms" for s in short] + ["Candidate ms", "vs Python", "Verdict"]
    lines = [
        f"# RustBridge migration report: `{report['candidate']}` on `{report['suite']}`",
        "",
        f"Protocol `{report['protocol']}` · rules `{report['rules_version']}` · min gain {report['min_gain']}x · "
        f"Python {report['environment']['python'].split()[0]} · NumPy {report['environment']['numpy']} · {report['environment']['platform']}",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    for d in report["decisions"]:
        t = d["timing"] or {}
        base = [_ms((t.get("baselines", {}).get(n) or {}).get("median_ms")) for n in names]
        speed = f"{t['speedup']:.2f}x" if t.get("speedup") else "-"
        row = [d["task"], d["public_cases"], d["fuzz"], _ms(t.get("python_median_ms"))] + base + [_ms(t.get("candidate_median_ms")), speed, f"**{d['verdict']}**"]
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Reasons", ""]
    lines += [f"- `{d['task']}`: {d['reason']}" for d in report["decisions"]]
    failures = [d for d in report["decisions"] if d.get("counterexample")]
    if failures:
        lines += ["", "## Minimal counterexamples (shrunk by Hypothesis)", ""]
        for d in failures:
            c = d["counterexample"]
            lines.append(f"- `{d['task']}`: {c['reason']}; args = `{str(c['args'])[:400]}`")
    if report["excluded_baselines"]:
        lines += ["", "## Excluded baselines", ""] + [f"- `{k}`: {v}" for k, v in report["excluded_baselines"].items()]
    lines += ["", "## Method", "", f"- Timing: {report['benchmark_measurement'] or 'not run'}", "- Rules:"] + [f"  - {r}" for r in report["rules"]]
    lines += ["- Fixed cases are public, not held out. Fuzzing is evidence on the sampled domain, not a proof of equivalence."]
    return "\n".join(lines) + "\n"
