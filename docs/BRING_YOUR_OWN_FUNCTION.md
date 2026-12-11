# Bring your own function

Use RustBridge on your own numeric Python functions: describe their inputs once in a contract file, and
`verify`, `fuzz`, `bench` and `decide` work on them exactly as on the built-in suites.

A complete worked example is in [`examples/byof/`](../examples/byof/): three feature functions
(`detect_peaks`, `haversine_km`, `knn_mean_distance`), their contract, a Numba baseline and a Rust port that
Codex wrote from the contract alone.

## Workflow

```powershell
# 1. Draft a contract from your file's public functions (static read; your code is not executed)
rustbridge contract init my_features.py

# 2. Edit my_features.contract.toml: kinds, sizes, value bounds, tolerances (every TODO)

# 3. Check the contract against your code and freeze fixed cases + integrity hashes
rustbridge contract freeze my_features.contract.toml

# 4. Get a candidate: Rust via PyO3/maturin (by hand or with a coding agent), Numba, anything importable

# 5. One command for the verdict
rustbridge --suite my_features.contract.toml decide --candidate my_features_rs --protocol ndarray `
  --baseline my_features_numba.py --size 1024x16 --size 16384x64 --markdown runs/my_features.md
```

`--suite` takes the contract path everywhere: `verify`, `fuzz`, `bench`, `decide`, `tasks`, `check-integrity`.

## What freeze does

1. Generates 300 valid inputs per function from the contract and runs your function on each: every one must return.
2. If `validates_inputs = true`, generates 150 invalid inputs: every one must raise `ValueError`.
3. If your code disagrees with the contract, freezing stops with a **minimal** disagreeing input, shrunk by Hypothesis:
   ```
   contract mismatch in knn_mean_distance: expected a result, the reference gave points: expected ... n >= 2 ...;
   minimal args = [[[0.0]], 1]
   ```
   Fix the contract (here: `n = { min = 2 }`) or the code, then freeze again.
4. Writes `NAME.cases.json` (a spread of valid and invalid cases with your function's outputs) and
   `NAME.frozen.sha256.json` (hashes of your code, the contract, the cases and any `depends` files). Any later edit to these files
   makes every command refuse to run until you deliberately re-freeze with `--force`, which you should treat as a
   new suite revision (bump `[suite].version`).

## Contract reference

```toml
[suite]
name = "my-features"           # required
version = 1
reference = "my_features.py"   # required, relative to the contract file
fixtures_per_function = 12     # valid fixed cases per function (invalid ones: half as many, at least 4)
depends = ["helpers.py"]       # optional: other local files your reference imports; hashed with it

[functions.my_function]        # one table per function, named exactly like the Python function
atol = 1e-9                    # required; output must satisfy numpy.allclose(candidate, reference, atol, rtol)
rtol = 1e-9                    # required; use 0.0 for both for exact (e.g. integer) outputs
validates_inputs = true        # your function raises ValueError outside the contract (enables invalid fuzzing)
skip_invalid = []              # opt out of invalid kinds: nonfinite, range, ndim, size, mismatch, type
outputs = 1                    # >1 when the function returns a tuple of that many arrays/scalars
dims = { n = { min = 1, max = 40, bench_max = 100000 } }
args = [ ... ]                 # every positional argument, in call order
```

**Dims** are symbolic sizes shared by array arguments. `min` is a contract bound (with `validates_inputs`, a size
below it must be rejected). `max` only limits the size of generated test inputs. `bench_max` caps the benchmark size.

**Arguments**

| `kind` | Keys | Valid inputs generated | Invalid inputs (with `validates_inputs`) |
|---|---|---|---|
| `vector` | `size` (a dim), `min`, `max` | 1-D float64, float32 or int64 arrays, C order or strided | NaN/±inf (`nonfinite`); values beyond a *declared* `min`/`max` (`range`); an extra dimension (`ndim`) |
| `matrix` | `rows`, `cols` (dims), `min`, `max` | 2-D arrays, C, Fortran or strided | same as vector |
| `vector` / `matrix` with `dtype = "int"` | as above; `max` may be a dim expression (`"n-1"` for indices into an array of length n); `strict_type` | int64 or int32 arrays, C order or strided | values beyond a declared bound (`range`); an extra dimension (`ndim`); with `strict_type`: the same values as float64 or bool arrays (`type`) |
| `float` | `min`, `max`, `exclusive_min`, `exclusive_max`, `bench` | Python floats in range, boundaries included | NaN/±inf; beyond a declared bound |
| `int` | `min`, `max` (int or dim expression like `"n"`, `"n-1"`), `strict_type`, `bench` | Python ints in range | `min - 1`, `max + 1` (`range`); with `strict_type`: `True`, a float, a str, `None` (`type`) |

Per dim: a size below `min` (`size`, e.g. empty arrays when `min = 1`) and, when several array arguments share
the dim, one of them one element longer (`mismatch`).

Undeclared array/float bounds default to ±1e6 for generation and are not treated as contract bounds.

**Benchmark workloads** are seeded and deterministic. For a benchmark size `ROWSxCOLS`: a dim used as matrix rows
gets `ROWS`, as matrix columns `COLS`, and any other dim `ROWS*COLS`, then `bench_max` applies. Array values are
uniform within the bounds (clipped to ±1e3); scalars take `bench`, else the midpoint (floats) or `min` (ints).

## Candidates

A candidate is any importable module or `.py` file exposing functions with the same names and arguments:
a PyO3 extension (`maturin develop --release`), a Numba file, a refactored Python file. It must:

- return the same values within tolerance, with the same output shape (and, for `outputs = N`, a tuple of N);
- return integers where your function returns integers (compared exactly when `atol = rtol = 0`);
- raise `ValueError` wherever your function does (not `TypeError`, not a crash, not a hang);
- leave its inputs untouched (values, shape, strides, dtype, writeability are all checked).

`--protocol ndarray` passes NumPy arrays (use for native code reading arrays directly); `--protocol list` passes
Python lists. Dtype and memory-layout coverage only applies to `--protocol ndarray`.

By default (`--isolation process`) candidates and baselines run in worker processes: a segfault, abort or Rust
`panic = "abort"` is reported as a crash, and a call that exceeds `--timeout` seconds (default 60) as a timeout, both
with the input that caused it (not shrunk: shrinking would restart a worker per step). `--isolation inprocess` imports
them into the harness instead: faster, no protection.

## Limits (current version)

- Argument kinds: float and integer vectors and matrices, float and int scalars. Not yet: 3-D+ arrays, strings,
  dicts, objects, keyword-only arguments, optional arguments.
- Outputs: numeric arrays or scalars, or a tuple of them (`outputs`). Non-numeric or non-finite outputs are not
  compared (freezing rejects a reference that returns them).
- An empty list carries no dtype: with `--protocol list` and in the JSON fixed cases an empty integer array arrives
  as `[]`. A function with `dtype = "int"` arrays whose dims allow size 0 should accept an empty list.
- Functions must be deterministic and must not modify their inputs (freezing and fuzzing check the reference too).
- Process isolation protects the harness from crashes and hangs; it is not a security sandbox. Your code, candidates
  and baselines run with your rights: use RustBridge only on trusted code.
- Fixed cases are generated from your own function: they show the candidate agrees with it, not that your function
  is right.
- Numba caches compiled code under the module's name. RustBridge loads `.py` candidates under their natural module
  name so its cache and a normal `import` agree; if you see `ModuleNotFoundError` from a Numba candidate, delete the
  stale `__pycache__/*.nbi` and `*.nbc` files.
