---
name: review-rust-migration
description: "Independently review a migration diff for behavioral fidelity, safe Rust, reproducibility, benchmark methodology, and compliance with frozen contracts. Use as a read-only reviewer."
---

# Review Rust Migration

1. Read `prompts/02-independent-review.md`, AGENTS.md and rule registry. Inspect Git diff and evidence without editing.
2. Verify corpus hashes; execute available tests yourself. Identify untested build paths and unsupported semantics.
3. Review ownership, error handling, allocations, dependency compatibility, no unauthorized unsafe, no fixture specialization and no oracle fallback.
4. Check benchmark parity, baseline fairness, Python conversion costs and any claimed speedups. Separate independent checks from author reports.
5. Return prioritized findings with files/lines, reproducible commands, actual pass counts and blockers. Do not approve unverified results.

Use repository-root-relative paths. Follow AGENTS.md and the phase gates.
