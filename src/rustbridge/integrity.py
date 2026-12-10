import hashlib
import json
from pathlib import Path

FROZEN = ("benchmarks/reference.py", "benchmarks/contracts.json", "benchmarks/cases.json", "scripts/build_fixtures.py")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(root: Path) -> dict:
    return {path: sha256(root / path) for path in FROZEN}


def check(root: Path) -> dict:
    saved = json.loads((root / "benchmarks/frozen.sha256.json").read_text())
    actual = manifest(root)
    if saved != actual:
        changed = sorted(k for k in set(saved) | set(actual) if saved.get(k) != actual.get(k))
        raise ValueError(f"Frozen corpus integrity failed: {', '.join(changed)}")
    return actual
