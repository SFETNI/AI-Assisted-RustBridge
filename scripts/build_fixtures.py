"""Maintainer-only generation of public fixtures, never run in a repair loop."""
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("reference", ROOT / "benchmarks/reference.py")
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
rng = np.random.default_rng(42)
a = rng.normal(size=(9, 4)).tolist()
v = rng.normal(size=31).tolist()
large = [[999999.0, -999999.0], [999999.01, -999999.02], [999999.02, -999999.01]]
inputs = {
    "standardize": [([[1, 2], [3, 4], [5, 6]],), ([[1, 8], [1, 9]],), ([[7, 7]],), (a,), (large,), ([],), ([[1], [1, 2]],), ([[0.1, 2.0]] * 9,), ([[1e7]],)],
    "minmax": [([[1, 2], [3, 4]],), ([[3, -1], [3, -9]],), ([[1, 1]],), (a,), (large,), ([],), ([[1], [1, 2]],)],
    "row_l2": [([[3, 4], [0, 0]],), ([[-3, 4], [1, -1]],), ([[0]],), (a,), (large,), ([],), ([[1], [1, 2]],)],
    "linear_scores": [([[1, 2], [3, 4]], [2, -1], 0.5), ([[0, 0]], [1, 2], -3), (a, [1, 2, 3, 4], -0.5), (large, [0.2, -0.3], 0), ([[1]], [], 0), ([[1, 2]], [1], 0)],
    "clip_vector": [([-3, -1, 0, 1, 3], -1, 1), ([0, 2, 4], 2, 2), (v, -0.1, 0.2), ([-1e6, 1e6], -4, 4), ([], 0, 1), ([1], 2, 1)],
    "moving_average": [([1, 2, 3, 4], 2), ([1, 2, 3], 1), ([1, 2, 3], 3), (v, 7), ([1e6, -1e6, 1e6, -1e6], 2), ([1], 0), ([1], 2)],
}
cases = []
for task, examples in inputs.items():
    for i, args in enumerate(examples):
        case = {"id": f"{task}-{i+1:02d}", "task": task, "split": "dev" if i < 3 else "challenge", "args": args}
        try:
            case["expected"] = np.asarray(getattr(ref, task)(*args)).tolist()
        except ValueError:
            case["expected_error"] = "ValueError"
        cases.append(case)
(ROOT / "benchmarks/cases.json").write_text(json.dumps({"schema_version": 1, "numpy_version": np.__version__, "seed": 42, "cases": cases}, indent=2, allow_nan=False) + "\n")
print(f"Generated {len(cases)} public cases")
