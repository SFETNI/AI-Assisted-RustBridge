---
name: differential-testing
description: "Evaluate candidate Rust behavior against frozen Python reference outputs, including shapes, errors and input mutation. Use to validate or repair candidate code."
---

# Differential Testing

1. Run `rustbridge check-integrity`. Inspect the task contract and appropriate split; public challenge is visible, not hidden.
2. Run `rustbridge --output runs/verification.json verify --candidate <module>`. The harness executes trusted imported code; it is not sandboxed.
3. Inspect failures per task and case; classify build/import, missing function, shape, numeric, exception or mutation errors. Reproduce the smallest failure.
4. Repair the candidate only, never modify corpus or tolerances. Max three repair rounds before stopping for review. Add separate regression tests.
5. Re-run the entire suite and integrity checks. Report exact denominators, skipped checks and unresolved issues. Passing examples is not a proof of semantic equivalence.

Use repository-root-relative paths. Follow AGENTS.md and the phase gates.
