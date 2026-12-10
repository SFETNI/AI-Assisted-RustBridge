---
name: analyze-python
description: "Analyze Python source for migration eligibility using AST inventory, annotations, dependency review and explicit risk classification. Use before selecting a migration target."
---

# Analyze Python

1. Read AGENTS.md and the current phase. Run `rustbridge --output runs/inventory.json analyze <path>` on trusted source. Do not execute source during analysis.
2. Inventory functions, dependencies, annotations, external I/O, mutable state, exceptions and dynamic behavior. The AST report is heuristic, not authoritative.
3. Identify small pure functions first. Look for actual profiling evidence before calling something a bottleneck.
4. Classify each target: contract review, manual review, or unsupported. Record unresolved assumptions and exact source paths.
5. Produce a migration plan consistent with `schemas/migration-plan.schema.json`; do not infer missing semantics from type hints alone.

Use repository-root-relative paths. Follow AGENTS.md and the phase gates.
