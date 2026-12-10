---
name: numerical-validation
description: "Review scientific numerical fidelity using explicit tolerances, shape checks and edge cases. Use for floating-point reductions and ML preprocessing."
---

# Numerical Validation

1. Identify error budget and actual reference semantics. Never choose a tolerance after looking at failures to force a pass.
2. Validate shape before value comparison; reject non-finite output under the pilot domain. Compare absolute and relative tolerances and report maximum absolute error.
3. Stress zero and constant rows/columns, very small values, cancellation, large offsets, near-zero variance and invalid dimensions. Add independent tests in a separate regression file.
4. Distinguish floating-point order from algorithmic errors; document cases outside the stated domain. Exact signed-zero, dtype bit parity and NaN/Inf support are not guaranteed by the pilot.
5. Validate timed workloads too. Report discrepancies and recommend abstention if tolerances cannot be justified.

Use repository-root-relative paths. Follow AGENTS.md and the phase gates.
