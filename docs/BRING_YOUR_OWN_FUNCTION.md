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
   `NAME.frozen.sha256.json` (hashes of your code, the contract and the cases). Any later edit to the three files
   makes every command refuse to run until you deliberately re-freeze with `--force`, which you should treat as a
   new suite revision (bump `[suite].version`).

## Contract reference

```toml
[suite]
name = "my-features"           # required
version = 1
reference = "my_features.py"   # required, relative to the contract file
fixtures_per_function = 12     # valid fixed cases per function (invalid ones: half as many, at least 4)

[functions.my_function]        # one table per function, named exactly like the Python function
atol = 1e-9                    # required; output must satisfy numpy.allclose(candidate, reference, atol, rtol)
rtol = 1e-9                    # required; use 0.0 for both for exact (e.g. integer) outputs
validates_inputs = true        # your function raises ValueError outside the contract (enables invalid fuzzing)
skip_invalid = []              # opt out of invalid kinds: nonfinite, range, ndim, size, mismatch, type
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

- return the same values within tolerance, with the same output shape;
- raise `ValueError` wherever your function does (not `TypeError`, not a crash);
- leave its inputs untouched (values, shape, strides, dtype, writeability are all checked).

`--protocol ndarray` passes NumPy arrays (use for native code reading arrays directly); `--protocol list` passes
Python lists.

## Limits (current version)

- Argument kinds: float vectors and matrices, float and int scalars. Not yet: integer index arrays, 3-D+ arrays,
  strings, dicts, objects, keyword-only arguments, optional arguments.
- Outputs: a numeric array or scalar. Tuples of differently shaped arrays and non-numeric outputs are not compared.
- Functions must be deterministic and must not modify their inputs.
- Your code, candidates and baselines run in-process: use RustBridge only on trusted code.
- Fixed cases are generated from your own function: they show the candidate agrees with it, not that your function
  is right.
- Numba caches compiled code under the module's name. RustBridge loads `.py` candidates under their natural module
  name so its cache and a normal `import` agree; if you see `ModuleNotFoundError` from a Numba candidate, delete the
  stale `__pycache__/*.nbi` and `*.nbc` files.
