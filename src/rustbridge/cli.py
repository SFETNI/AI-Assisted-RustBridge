import argparse
import json
from pathlib import Path
import sys

from .analyze import analyze
from .eval import benchmark, load_corpus, verify
from .integrity import DEFAULT_SUITE, SUITES, check


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rustbridge")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root containing benchmarks/")
    parser.add_argument("--output", type=Path, help="Write JSON report to this path")
    parser.add_argument("--suite", default=DEFAULT_SUITE, choices=list(SUITES), help="Frozen benchmark suite")
    sub = parser.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("analyze", help="Static AST inventory; does not execute source")
    inv.add_argument("path", type=Path)
    sub.add_parser("check-integrity")
    sub.add_parser("tasks")
    val = sub.add_parser("verify")
    val.add_argument("--candidate", required=True, help="Trusted local importable module or reference (harness smoke test)")
    val.add_argument("--split", choices=["all", "dev", "challenge"], default="all")
    val.add_argument("--task")
    bench = sub.add_parser("bench")
    bench.add_argument("--candidate", required=True)
    bench.add_argument("--rows", type=int, default=1024)
    bench.add_argument("--cols", type=int, default=16)
    bench.add_argument("--repeats", type=int, default=15)
    bench.add_argument("--protocol", choices=["list", "ndarray"], default="list", help="How the candidate receives arrays")
    bench.add_argument("--baseline", action="append", default=[], help="Extra implementation to time (module or .py path); repeatable")
    args = parser.parse_args(argv)
    try:
        if args.command == "analyze":
            result = analyze(args.path)
        elif args.command == "check-integrity":
            result = {"ok": True, "suite": args.suite, "hashes": check(args.root, args.suite)}
        elif args.command == "tasks":
            tasks, cases, _ = load_corpus(args.root, args.suite)
            result = {"tasks": list(tasks.values()), "case_count": len(cases)}
        elif args.command == "verify":
            result = verify(args.root, args.candidate, args.split, args.task, args.suite)
        else:
            result = benchmark(args.root, args.candidate, args.rows, args.cols, args.repeats, args.suite, args.protocol, tuple(args.baseline))
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text)
        else:
            print(text, end="")
        return 1 if result.get("all_passed") is False else 0
    except (OSError, ValueError, ImportError) as exc:
        print(f"rustbridge: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
