---
name: plan-migration
description: "Choose a bounded native Rust, PyO3 hybrid, inference export, retain-Python or abstain strategy using contracts and evidence. Use before changing code."
---

# Plan Migration

1. Inspect source and tests; specify inputs, shapes, dtype, numerical tolerance, error and mutation contracts. Capture reference behavior before writing a candidate.
2. Assess library availability, data transfer, build/deployment, ownership, maintainability and user API.
3. Prefer hybrid migration for bounded numerical hotspots. Retain Python if no benefit is plausible or if semantics cannot be stated.
4. Write a plan using `schemas/example-plan.json` as a starting point. Record non-goals and acceptance checks.
5. Get approval for contract changes and dependencies. Keep frozen fixtures and manifest unchanged during implementation.

Use repository-root-relative paths. Follow AGENTS.md and the phase gates.
