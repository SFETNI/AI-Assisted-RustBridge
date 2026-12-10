"""Materialize identical project skills for both agents (no symlinks needed)."""
import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "skills"
TARGETS = (ROOT / ".agents/skills", ROOT / ".claude/skills")


def contents(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file() and "__pycache__" not in p.parts}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    canonical = contents(SOURCE)
    mismatches = []
    for target in TARGETS:
        existing = contents(target)
        mismatches += [str(target / p) for p in set(canonical) | set(existing) if canonical.get(p) != existing.get(p)]
        if not args.check:
            for path, data in canonical.items():
                out = target / path
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data)
            stale = set(existing) - set(canonical)
            if stale:
                raise SystemExit(f"Unexpected files in {target}; review manually rather than deleting: {sorted(map(str, stale))}")
    if args.check and mismatches:
        raise SystemExit("Skill copies differ:\n" + "\n".join(sorted(mismatches)))
    print(f"{'Checked' if args.check else 'Synchronized'} {len(canonical)} canonical skill files across {len(TARGETS)} agent directories")


if __name__ == "__main__":
    main()
