---
name: numpy-to-rust
description: "Migrate bounded NumPy numerical workloads into safe Rust, checking axes, shapes, ddof, dtype and broadcasting. Use for scientific array functions."
---

# Numpy To Rust

1. Read `mappings/numpy.json` and `benchmarks/contracts.json`. Identify array rank, shape, dtype, reduction axis, broadcast and output contract.
2. Check exact operation semantics including ddof, empty inputs, constant columns, NaN/Inf, memory layout, strides and aliasing. Distinguish pilot restrictions from full NumPy behavior.
3. Use the existing slice/Vec baseline in P0. Propose version-compatible ndarray/rust-numpy only in P2; consult official docs before coding.
4. Preserve order and tolerances where feasible; avoid unstable algebraic rewrites. Add independent tests for reductions, constant columns, extreme scales and shape mismatches.
5. Use `rustbridge verify --candidate <module> --task <id>` and full verification. Compare conversion costs; no assumption that native code beats NumPy.

Use repository-root-relative paths. Follow AGENTS.md and the phase gates.
