# Results: first local evaluation (2026-12-10)

All numbers come from one Windows 11 laptop (Intel x86-64, Python 3.13.18, NumPy 2.5.5, Numba 0.68.1,
Rust 1.100.1 `windows-gnu`, release builds), produced by `rustbridge decide` with `verdict-rules/2`
(min gain 1.5x, sizes 1024x16 and 16384x64, medians of 10–15 warm calls), suites `core-v1` and `loops-v1` r2.
Single machine, one run per configuration: treat differences under ~10–20% as noise (see "Noise" below).
Reproduce with the commands at the end; raw reports are written to `runs/` (git-ignored).

## Headline

1. **Generated-input testing finds what fixed cases miss.** The starter's list-based Rust passes 42/42 public cases,
   yet `decide` rejects all 6 tasks: malformed inputs (e.g. a 3-D array where a matrix is expected) raise
   `TypeError` instead of the contracted `ValueError`. Hypothesis shrinks each failure to a one-element example.
2. **A coding agent produced a correct native implementation from a written spec.** Codex wrote `rustbridge_nd`
   (PyO3 + `numpy` crate, 10 tasks) in one session. It passes 83/83 public cases and 1,250 generated examples per
   task (valid inputs in float64/float32/int64 and C/Fortran/strided layouts, plus task-specific invalid inputs),
   with 0 failures. Outputs are bit-identical to the Python reference on 8 of 10 tasks; the other two differ by at
   most 4.4e-15 (standardize) and 4.9e-4 absolute on values near 1e12 (linear_scores), inside contract tolerances.
3. **The verdicts mostly say "don't port to Rust", which is the useful answer.**
   - Loop-heavy Python (`loops-v1`): Rust is 2.7–50x faster than the Python loops, but a plain Numba `@njit`
     version is as fast or faster (Rust runs at 0.73–0.96x Numba's speed). Verdict: `PREFER_NUMBA` for all four tasks
     at both sizes.
   - Already-vectorized NumPy (`core-v1`): zero-copy Rust gains are small and often flip with input size.
     Two `MIGRATE_RUST` (one borderline), one `KEEP_PYTHON`, three `DEPENDS_ON_SIZE`.
4. **The gates caught methodology errors before they became claims.** A single benchmark size made microsecond NumPy
   calls look like 3–5x Rust wins; a Numba baseline that validated inputs with NumPy temporaries handed Rust two
   false `MIGRATE_RUST` verdicts at 1M elements. An independent Codex review then found that the fuzzer never
   generated invalid scalars, window types, over-long DTW inputs or malformed trees, so a wrong candidate could pass.
   All were fixed with regression tests before these final numbers were produced.

## Verdicts: `rustbridge_nd` (Codex), ndarray protocol

### loops-v1 r2, with the Numba baseline (itself fuzz-gated)

| Task | Rust vs Python @1024x16 | Rust vs Python @16384x64 | Numba ms / Rust ms @16384x64 | Verdict |
|---|---|---|---|---|
| ewma | 50.4x | 27.9x | 3.13 / 3.27 | PREFER_NUMBA |
| dtw_distance | 43.4x | 44.3x | 9.99 / 10.47 | PREFER_NUMBA |
| tree_predict | 17.5x | 19.5x | 8.13 / 11.10 | PREFER_NUMBA |
| rolling_max | 3.0x | 2.7x | 13.78 / 14.38 | PREFER_NUMBA |

### core-v1 (no Numba baseline: the reference is already vectorized NumPy)

| Task | Rust vs NumPy @1024x16 | Rust vs NumPy @16384x64 | Verdict |
|---|---|---|---|
| standardize | 1.59x | 1.59x | MIGRATE_RUST (borderline: 1.50x in an earlier run) |
| minmax | 1.27x | 1.31x | KEEP_PYTHON |
| row_l2 | 1.05x | 1.82x | DEPENDS_ON_SIZE |
| linear_scores | 0.83x | 3.15x | DEPENDS_ON_SIZE |
| clip_vector | 3.43x | 0.97x | DEPENDS_ON_SIZE |
| moving_average | 5.16x | 2.23x | MIGRATE_RUST |

`moving_average` wins mainly because the reference (`sliding_window_view(...).mean`) recomputes every window;
the gain is algorithmic, and a NumPy `cumsum` rewrite would likely remove most of it. `clip_vector` at 1024
elements is a 7 µs vs 2 µs call: per-call overhead, not throughput.

### Starter `rustbridge_native` (list protocol)

All six core tasks: `REJECT` on the exception-type contract (valid inputs are numerically fine). Its earlier timing
at 1024x16 was 0.02x–0.24x of NumPy, because converting arrays to Python lists dominates.

## Noise

`standardize` measured 1.50x in one full run and 1.59x in the next, straddling the 1.5x threshold. Single-run verdicts
within ~10% of the threshold should be read as "about even". Repeated runs with confidence intervals are the next
methodology step (see "Next").

## Agent work, as evidence

| Step | Agent | Outcome |
|---|---|---|
| Implement 10 kernels from a spec | Codex | 0 verification failures; 2 compile/lint repair rounds |
| One optimization round after a `PREFER_NUMBA` report | Codex | Rust at 1024x16 before → after: ewma 0.036 → 0.022 ms, dtw 0.894 → 0.570 ms, tree_predict 0.269 → 0.228 ms, rolling_max 0.204 → 0.162 ms; outputs stayed bit-identical; verdicts unchanged (parity with Numba, not a 1.5x lead) |
| Independent read-only review | Codex | 1 high and 3 medium confirmed harness findings (fuzzer coverage, invalid-example defects, baseline gate, mutation snapshot), 1 contract clarification, 1 fairness issue; all addressed |
| Harness, suites, baselines, verdict rules, integration | Claude Code | 52 Python tests |

## What this does and does not show

- On these workloads the decisive question is "Rust or Numba?", not "Rust or Python?", and for single-machine
  numeric loops the measured answer is "same speed". Reasons to still choose Rust (no LLVM JIT at runtime, no Numba
  dependency, cold start, reuse from Rust services, deployment without Python) are real but not measured here.
- Public cases are visible to agents; fuzzing samples a bounded domain (|x| <= 1e6, small shapes); neither proves
  equivalence. Numba timings exclude JIT compilation (warm calls, on-disk cache).
- One machine, `windows-gnu` toolchain, no memory measurements, in-process execution without timeouts.

## Bring-your-own-function run: `examples/byof` (same day)

A user-style suite generated from a contract file (`contract freeze`: 54 cases). Codex wrote the Rust port
(`signal_features_rs`) from the reference and the contract only. RustBridge then checked it independently:
54/54 fixed cases and 1,250 generated inputs per function on both protocols, 0 failures (max error 0 on
detect_peaks and haversine_km, 4.5e-13 on knn_mean_distance). Verdicts with the Numba baseline (ndarray protocol,
median of 10):

| Function | Python ms / Numba ms / Rust ms @1024x16 | Python ms / Numba ms / Rust ms @16384x64 | Verdict |
|---|---|---|---|
| detect_peaks (sequential scan) | 2.57 / 0.052 / 0.080 | 171.5 / 5.20 / 9.99 | PREFER_NUMBA |
| haversine_km (vectorized NumPy) | 0.69 / 0.71 / 0.64 | 109.0 / 47.5 / 62.2 | DEPENDS_ON_SIZE (keep Python, then Numba) |
| knn_mean_distance (O(n^2 d)) | 32.2 / 15.3 / 6.46 | 298.8 / 132.5 / 89.3 | DEPENDS_ON_SIZE (Rust 2.4x Numba, then 1.48x) |

The first run of this comparison said `MIGRATE_RUST` for knn_mean_distance (Rust 3.2x Numba). Reading the kernels
showed why: the Rust candidate selects the k smallest distances in linear time, while the Numba baseline sorted every
row. With the same algorithm in Numba (`np.partition`) the lead fell to 2.4x and 1.48x. Same lesson as the loops
suite: an unfair baseline produces a false migration verdict, and the harness cannot detect that by itself. Baselines
need the same algorithm, not just the same answer.

The Rust crate copies inputs into Rust-owned buffers before releasing the GIL (reported by Codex), which likely
explains part of its gap to Numba on detect_peaks.

## Next

1. Repeated benchmark runs with confidence intervals; treat threshold-straddling results as ties.
2. Measure what favours Rust beyond speed: cold-start time (first call including Numba JIT), memory, binary size.
3. Held-out tasks written after the agent prompt, for the skill ablation (`prompts/04-skill-ablation.md`).
4. Linux CI timings (only once GitHub work is approved).

## Reproduce

```powershell
rustbridge --suite loops-v1 --output runs/final-loops-nd.json decide --candidate rustbridge_nd --protocol ndarray --baseline examples/baselines/numba_loops.py --examples 1000 --repeats 10 --size 1024x16 --size 16384x64 --markdown runs/final-loops-nd.md
rustbridge --suite core-v1 --output runs/final-core-nd.json decide --candidate rustbridge_nd --protocol ndarray --examples 1000 --repeats 15 --size 1024x16 --size 16384x64 --markdown runs/final-core-nd.md
rustbridge --suite core-v1 --output runs/final-core-native.json decide --candidate rustbridge_native --protocol list --examples 1000 --repeats 15 --size 1024x16 --size 16384x64 --markdown runs/final-core-native.md
```
