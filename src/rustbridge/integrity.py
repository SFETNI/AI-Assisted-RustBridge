import hashlib
import json
from pathlib import Path

# Each suite is an immutable corpus: oracle, contracts, fixtures and the script that generated them.
SUITES = {
    "core-v1": {
        "dir": "benchmarks",
        "manifest": "benchmarks/frozen.sha256.json",
        "frozen": ("benchmarks/reference.py", "benchmarks/contracts.json", "benchmarks/cases.json", "scripts/build_fixtures.py"),
    },
    "loops-v1": {
        "dir": "benchmarks/loops-v1",
        "manifest": "benchmarks/loops-v1/frozen.sha256.json",
        "frozen": tuple(f"benchmarks/loops-v1/{name}" for name in ("reference.py", "contracts.json", "cases.json", "build_fixtures.py")),
    },
}
DEFAULT_SUITE = "core-v1"
FROZEN = SUITES[DEFAULT_SUITE]["frozen"]


def suite_info(suite: str) -> dict:
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; choose from {', '.join(SUITES)}")
    return SUITES[suite]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(root: Path, suite: str = DEFAULT_SUITE) -> dict:
    return {path: sha256(root / path) for path in suite_info(suite)["frozen"]}


def check(root: Path, suite: str = DEFAULT_SUITE) -> dict:
    saved = json.loads((root / suite_info(suite)["manifest"]).read_text())
    actual = manifest(root, suite)
    if saved != actual:
        changed = sorted(k for k in set(saved) | set(actual) if saved.get(k) != actual.get(k))
        raise ValueError(f"Frozen corpus integrity failed: {', '.join(changed)}")
    return actual
