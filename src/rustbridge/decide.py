"""Evidence-backed migration verdict per task: fixed cases + fuzzing + parity-gated benchmark at several sizes."""
from pathlib import Path

from .eval import benchmark, environment, verify
from .fuzz import fuzz
from .integrity import DEFAULT_SUITE

RULES_VERSION = "verdict-rules/2"
RULES = (
    "REJECT if the candidate fails any public case or any fuzz example (correctness is a gate, not a score).",
    "Per benchmark size: KEEP_PYTHON if the candidate is not at least `min_gain` times faster than the Python reference.",
    "Per size: PREFER_<baseline> if a verified baseline (e.g. Numba) is within `min_gain` of the candidate: similar speed without a Rust build.",
    "Per size: MIGRATE_RUST if correct and at least `min_gain` times faster than the reference and every verified baseline.",
    "Final verdict: the per-size verdict when all sizes agree, otherwise DEPENDS_ON_SIZE (never a single favourable size).",
    "CONTRACT_ERROR if the Python reference itself contradicts the declared contract (fix the contract or the reference first).",
)


def _label(name: str) -> str:
    return Path(name).stem if name.endswith(".py") else name


def verdict(correct: bool, why_not: str, entry: dict | None, min_gain: float, no_timing: str = "") -> tuple[str, str]:
    """Verdict for one task at one benchmark size."""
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
            label = _label(best_name)
            return f"PREFER_{label.upper()}", f"{label} is within {min_gain}x of the candidate (candidate/{label} speed {vs_best:.2f}x); candidate is {vs_python:.1f}x Python"
        return "MIGRATE_RUST", f"candidate is {vs_python:.1f}x Python and {vs_best:.1f}x the best baseline ({_label(best_name)})"
    return "MIGRATE_RUST", f"candidate is {vs_python:.1f}x Python; no baseline supplied"


def combine(per_size: list[dict]) -> tuple[str, str]:
    labels = [p["verdict"] for p in per_size]
    if len(set(labels)) == 1:
        return labels[0], per_size[-1]["reason"]
    detail = "; ".join(f"{p['size']}: {p['verdict']}" for p in per_size)
    return "DEPENDS_ON_SIZE", detail


def decide(root: Path, candidate: str, suite: str = DEFAULT_SUITE, protocol: str = "list", baselines: tuple[str, ...] = (), examples: int = 200, rows: int = 1024, cols: int = 16, repeats: int = 15, min_gain: float = 1.5, sizes: tuple[tuple[int, int], ...] | None = None) -> dict:
    if min_gain < 1.0:
        raise ValueError("min_gain must be >= 1.0")
    sizes = tuple(sizes or ((rows, cols),))
    fixed = verify(root, candidate, suite=suite)
    fuzzed = fuzz(root, candidate, suite=suite, examples=examples, protocol=protocol)
    timings: list[tuple[str, dict | None, str]] = []
    gate = "" if fixed["all_passed"] else "not timed: the benchmark only runs when every public case of the suite passes"
    # Only tasks that also survive fuzzing are timed; a failed task is rejected anyway.
    ok_tasks = tuple(r["task"] for r in fuzzed["results"] if r["passed"])
    # Baselines must clear the same fuzz gate as the candidate before they can influence a verdict.
    gated: list[str] = []
    excluded: dict[str, str] = {}
    for name in baselines:
        report = fuzz(root, name, suite=suite, examples=examples, protocol="ndarray")
        failed = [r["task"] for r in report["results"] if not r["passed"]]
        if failed:
            excluded[name] = f"failed fuzzing on {', '.join(failed)}"
        else:
            gated.append(name)
    for r, c in sizes:
        label = f"{r}x{c}"
        if gate or not ok_tasks:
            timings.append((label, None, gate))
            continue
        try:
            timings.append((label, benchmark(root, candidate, r, c, repeats, suite, protocol, tuple(gated), ok_tasks), ""))
        except ValueError as exc:
            timings.append((label, None, str(exc)))
    tasks = sorted({r["task"] for r in fixed["results"]}, key=[r["task"] for r in fuzzed["results"]].index)
    decisions = []
    for task in tasks:
        cases = [r for r in fixed["results"] if r["task"] == task]
        fz = next(r for r in fuzzed["results"] if r["task"] == task)
        failed_cases = [f"{r['id']}: {r['reason']}" for r in cases if not r["passed"]]
        why_not = "; ".join(failed_cases[:3])
        if not fz["passed"]:
            why_not = (why_not + "; " if why_not else "") + f"fuzz: {fz.get('counterexample', {}).get('reason', fz.get('reason', 'failed'))}"
        for _, _, error in timings:
            if not why_not and error.startswith(f"Benchmark workload parity failed: {task}:"):
                why_not = error
        per_size = []
        for label, timing, error in timings:
            entry = next((e for e in timing["results"] if e["task"] == task), None) if timing else None
            v, reason = verdict(not why_not, why_not, entry, min_gain, error)
            per_size.append({"size": label, "verdict": v, "reason": reason, "timing": entry})
        final, reason = combine(per_size)
        if fz.get("contract_mismatch"):
            final, reason = "CONTRACT_ERROR", fz["counterexample"]["reason"]
        decisions.append({
            "task": task,
            "verdict": final,
            "reason": reason,
            "public_cases": f"{sum(r['passed'] for r in cases)}/{len(cases)}",
            "fuzz": f"{'pass' if fz['passed'] else 'FAIL'} ({fz['examples']} examples)",
            "counterexample": fz.get("counterexample"),
            "by_size": per_size,
        })
    first = next((t for _, t, _ in timings if t), None)
    return {
        "suite": suite,
        "candidate": candidate,
        "protocol": protocol,
        "baselines": list(baselines),
        "sizes": [f"{r}x{c}" for r, c in sizes],
        "rules_version": RULES_VERSION,
        "rules": list(RULES),
        "min_gain": min_gain,
        "decisions": decisions,
        "benchmark_measurement": first["measurement"] if first else None,
        "excluded_baselines": {**excluded, **(first["excluded_baselines"] if first else {})},
        "environment": environment(),
        "corpus_hashes": fixed["corpus_hashes"],
    }


def _ms(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}" if value < 10 else f"{value:.1f}"


def to_markdown(report: dict) -> str:
    names = report["baselines"]
    env = report["environment"]
    lines = [
        f"# RustBridge migration report: `{report['candidate']}` on `{report['suite']}`",
        "",
        f"Protocol `{report['protocol']}` | rules `{report['rules_version']}` | min gain {report['min_gain']}x | "
        f"sizes {', '.join(report['sizes'])} | Python {env['python'].split()[0]} | NumPy {env['numpy']} | {env['platform']}",
        "",
        "## Verdicts",
        "",
        "| Task | Public cases | Fuzz | " + " | ".join(f"vs Python @ {s}" for s in report["sizes"]) + " | Verdict |",
        "|" + "---|" * (4 + len(report["sizes"])),
    ]
    for d in report["decisions"]:
        speeds = [f"{p['timing']['speedup']:.2f}x" if p["timing"] else "-" for p in d["by_size"]]
        lines.append(f"| {d['task']} | {d['public_cases']} | {d['fuzz']} | " + " | ".join(speeds) + f" | **{d['verdict']}** |")
    lines += ["", "## Reasons", ""] + [f"- `{d['task']}`: {d['reason']}" for d in report["decisions"]]
    for i, size in enumerate(report["sizes"]):
        head = ["Task", "Workload", "Python ms"] + [f"{_label(n)} ms" for n in names] + ["Candidate ms", "Verdict at this size"]
        lines += ["", f"## Timings at {size}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for d in report["decisions"]:
            p = d["by_size"][i]
            t = p["timing"] or {}
            base = [_ms((t.get("baselines", {}).get(n) or {}).get("median_ms")) for n in names]
            lines.append("| " + " | ".join([d["task"], t.get("size") or "-", _ms(t.get("python_median_ms"))] + base + [_ms(t.get("candidate_median_ms")), p["verdict"]]) + " |")
    failures = [d for d in report["decisions"] if d.get("counterexample")]
    if failures:
        lines += ["", "## Minimal counterexamples (shrunk by Hypothesis)", ""]
        for d in failures:
            c = d["counterexample"]
            lines.append(f"- `{d['task']}` ({c.get('phase', '')} inputs): {c['reason']}; args = `{str(c['args'])[:400]}`")
    if report["excluded_baselines"]:
        lines += ["", "## Excluded baselines", ""] + [f"- `{k}`: {v}" for k, v in report["excluded_baselines"].items()]
    lines += ["", "## Method", "", f"- Timing: {report['benchmark_measurement'] or 'not run'}", "- Rules:"] + [f"  - {r}" for r in report["rules"]]
    lines += ["- Fixed cases are public, not held out. Fuzzing is evidence on the sampled domain, not a proof of equivalence.",
              "- Numba timings exclude JIT compilation (warm calls, on-disk cache); Rust timings exclude the build."]
    return "\n".join(lines) + "\n"
