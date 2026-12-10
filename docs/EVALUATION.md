# Evaluation protocol

## Public pilot

42 deterministic cases across 6 original tasks. 18 dev and 24 public challenge; the latter are not blind, hidden, or held out. The fixture generator uses NumPy with seed 42, then stores expected outputs in JSON. The frozen manifest includes reference, contracts, cases and generator. Fixture metadata records the actual NumPy version used. Regeneration is a versioned maintainer action, never part of repair.

A case passes if output shape and numeric type are appropriate, values are finite and within the frozen absolute/relative tolerance, or an exact selected ValueError is raised. Persistent input mutation is rejected; transient mutation is not detected. The list protocol does not guarantee dtype bit identity. Failures are retained per task and split. A missing callable fails. A zero-case selection fails. Candidate import/setup errors produce a nonzero CLI exit. Native aborts, hangs, side effects, arbitrary code execution and malicious corpus changes are not currently isolated; use only trusted candidates in a disposable environment. Python self-comparison tests the harness, not a migrated implementation.

## Measurement

- Run native release builds. Record Python/Rust/Cargo/maturin/NumPy versions, OS, CPU, thread settings, compiler options, lockfile, Git commit and corpus hash.
- The CLI bench measures end-to-end call latency including ndarray→list and return conversion for candidates. NumPy gets ndarray directly. It validates all public cases and tests parity on each timed workload first. It uses 3 warmups and a median of repeated wall-clock measurements in one process. It does not report peak memory, throughput, confidence intervals, or kernel-only timings yet.
- Compare multiple shapes and dtypes only when contracts support them. Control BLAS/threading (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, etc.) before launching Python if single-threaded comparison is desired. Use repeated independent process runs and alternate candidate/reference order in the next iteration to reduce drift.
- Include failed, slower and unsupported tasks. Do not report only wins. Speedup = Python median / candidate median; >1 favors candidate. A fast incorrect implementation is not a success.
- Do not use reference-vs-reference timing as a Rust result. The Python reference candidate goes through the list adapter in the smoke test, so its timings are not symmetric.

## Research design (future)

Freeze a task distribution and independently created held-out tests before evaluating agent variants. Prevent access to expected held-out outputs in candidate workspaces; run them in evaluator-owned infrastructure. Use distinct Git worktrees and equivalent token, time, tool and repair budgets. Track model/provider version, skill hashes, prompts, tool logs, errors and attempts. Separate first-attempt and final pass rate; report task-level denominators and uncertainty. Avoid test leakage from public benchmarks, generated fixtures, and agent memory. Human review checks idiomatic Rust and maintainability separately from numerical fidelity.
