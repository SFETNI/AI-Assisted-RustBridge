# Roadmap

Each phase is gated by evidence, not by elapsed time. The 12-week roadmap is aspirational; progress depends on toolchain availability and experiments.

| Phase | Deliverable | Acceptance gate |
|---|---|---|
| P0 (done 2026-12-10, local) | Reproducible starter | Python tests, immutable corpus, native release build, 42/42 public cases, one timing report; native build not yet verified |
| P1 | General migration contracts and isolated candidate runner | Typed plan validation, explicit unsupported outcomes, per-run subprocess timeouts, tests against wrong implementations; trusted candidates only until robust isolation |
| P2 (largely done locally: `examples/native_nd`) | NumPy → ndarray/rust-numpy | 2D float64 arrays, shape/stride/layout, non-contiguous views, explicit copy policy, no claims of zero-copy without measurement |
| P3 (in progress: `rustbridge fuzz`, `decide`) | Numerical verification | Hypothesis/property tests, randomized inputs, cancellation/near-zero/large/small values, per-operation error budgets, NaN/Inf policy; independent challenge generation |
| P4 | Focused data/ML migration | Feature engineering and small inference paths; evaluate Polars and ONNX Runtime alternatives before attempting training migration |
| P5 | Skill evaluation | Preregister baseline vs skill vs verification ablations; held-out tasks, repeated trials, fixed budget, independent test runner |
| P6 | Public alpha | Clean-install CI on Linux/macOS/Windows, dependency locks and notices, documentation, examples, contributor workflow, tested packaging |

Status 2026-12-10: see [RESULTS.md](RESULTS.md) for the first local evaluation (fuzzing, Numba baseline, multi-size verdicts). Remaining items below are still open unless noted.

## Next tickets, in order

- RB-001 (P0): compile the provided Rust crate; address PyO3/compiler/API issues without editing frozen corpus.
- RB-002 (P0): format, run Clippy on core and extension where supported, build release wheel, record Cargo.lock and toolchain.
- RB-003 (P0): execute all acceptance tests and benchmark shapes 16x4, 1024x16, 16384x32; record conversion overhead, regressions and hardware. No speedup requirement.
- RB-004 (P1): implement isolated candidate subprocess protocol with explicit timeouts, nonzero exits, malformed output, and process cleanup; do not call it a sandbox. Add malicious/buggy candidate tests without running dangerous code.
- RB-005 (P1): implement schema-validated migration plan, eligibility and abstention reasons. Add an example plan and deterministic fixture tests.
- RB-006 (P2): implement safe ndarray/rust-numpy alternative for standardize and row_l2. Preserve contracts, distinguish dtype/stride cases, compare against list adapter.
- RB-007 (P3): build independent property-based oracle and held-out task procedure; test repeatability, input mutation and exception policy.
- RB-008 (P5): design agent experiments with fixed model version, budget, tool permissions, task selection and reviewer independence; publish protocol before claims.

## Stop conditions

Do not expand scope while P0 is blocked. Do not migrate merely because code compiles. Keep Python when the performance or maintenance case is negative. Do not assume Rust is universally faster than NumPy, pandas, or PyTorch (already backed by optimized native libraries).
