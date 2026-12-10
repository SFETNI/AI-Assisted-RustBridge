"""Maintainer-only generation of loops-v1 public fixtures, never run in a repair loop."""
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("loops_reference", HERE / "reference.py")
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
rng = np.random.default_rng(7)


def random_tree(depth: int, n_features: int):
    """Preorder-numbered full binary tree, so every child id is larger than its parent's."""
    feature, threshold, left, right, value = [], [], [], [], []

    def build(level: int) -> int:
        node = len(feature)
        feature.append(-2)
        threshold.append(0.0)
        left.append(-1)
        right.append(-1)
        value.append(round(float(rng.normal()), 6))
        if level < depth:
            feature[node] = int(rng.integers(n_features))
            threshold[node] = round(float(rng.normal()), 6)
            left[node] = build(level + 1)
            right[node] = build(level + 1)
        return node

    build(0)
    return feature, threshold, left, right, value


v = rng.normal(size=40).round(6).tolist()
w = rng.normal(size=25).round(6).tolist()
x = rng.normal(size=(12, 3)).round(6).tolist()
stump = ([0, -2, -2], [0.5, 0.0, 0.0], [1, -1, -1], [2, -1, -1], [0.0, -1.0, 1.0])
tree = random_tree(4, 3)
inputs = {
    "ewma": [([1, 2, 3, 4], 0.5), ([5], 0.3), ([1, -1, 1, -1], 1.0), (v, 0.1), ([1e6, -1e6, 1e6], 0.999), ([], 0.5), ([1, 2], 0.0), ([1, 2], 1.5), ([1, float("nan")], 0.5), ([1, 2, 3], True), ([1, 2], 2)],
    "dtw_distance": [([1, 2, 3], [1, 2, 3]), ([0, 0, 1], [0, 1, 1]), ([1], [2, 3, 4]), (v, w), ([1e6, -1e6], [-1e6, 1e6, 0]), ([], [1]), ([1], [2e6]), ([0.0] * 2000, [1.0]), ([0.0] * 2001, [1.0])],
    "tree_predict": [([[0.2], [0.5], [0.9]],) + stump, ([[0.5, 1.0]],) + stump, ([[3.0]], [-2], [0.0], [-1], [-1], [4.5]), (x,) + tree, ([[0.0]], [0, -2], [0.0, 0.0], [1, -1], [1, -1], [1.0, 2.0]), ([[0.0]], [3, -2, -2], [0.0, 0.0, 0.0], [1, -1, -1], [2, -1, -1], [0.0, 1.0, 2.0]), ([[0.0]], [0, -2, -2], [0.0, 0.0, 0.0], [1, -1, -1], [1, -1, -1], [0.0, 1.0]), ([[0.0]], [0.5, -2.0, -2.0], [0.0, 0.0, 0.0], [1, -1, -1], [2, -1, -1], [0.0, 1.0, 2.0]), ([[0.0]], [0, -2, -2], [0.0, 0.0, 0.0], [0, -1, -1], [2, -1, -1], [0.0, 1.0, 2.0]), ([[0.0], [1.0]], [0, -2, -2], [0.5, 0.0, 0.0], [1, -1, -1], [1, -1, -1], [0.0, 1.0, 2.0]), ([[0.0]], [True, False, False], [0.0, 0.0, 0.0], [1, -1, -1], [2, -1, -1], [0.0, 1.0, 2.0])],
    "rolling_max": [([1, 3, 2, 5, 4], 2), ([1, 2, 3], 1), ([3, 2, 1], 3), (v, 6), ([-1e6, 1e6, -1e6], 2), ([1], 0), ([1, 2], 3), ([], 1), ([1, 2, 3], True), ([1, 2, 3], 2.0)],
}
cases = []
for task, examples in inputs.items():
    for i, args in enumerate(examples):
        case = {"id": f"{task}-{i+1:02d}", "task": task, "split": "dev" if i < 3 else "challenge", "args": list(args)}
        try:
            case["expected"] = np.asarray(getattr(ref, task)(*args)).tolist()
        except ValueError:
            case["expected_error"] = "ValueError"
        cases.append(case)
text = json.dumps({"schema_version": 1, "suite": "loops-v1", "numpy_version": np.__version__, "seed": 7, "cases": cases}, indent=2, allow_nan=True) + "\n"
(HERE / "cases.json").write_text(text, encoding="utf-8", newline="\n")
print(f"Generated {len(cases)} public cases")
