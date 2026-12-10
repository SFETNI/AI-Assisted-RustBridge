---
name: pyo3-integration
description: "Expose bounded safe Rust kernels as Python extensions using PyO3 and maturin, preserving the public API and measuring data transfer. Use for hybrid migration."
---

# Pyo3 Integration

1. Read the native example and Cargo manifest. Confirm Python/Rust/PyO3/maturin compatibility and ABI target.
2. Separate Rust kernel from binding code; return typed errors and map contracted invalid input to Python ValueError. Never mask a panic or silently fallback.
3. Build the extension in the active virtual environment with `maturin develop --release` from `examples/native`. Test imports, Rust core and Python-facing calls.
4. Keep current list protocol explicit. For future ndarray interop, document copies/strides/lifetimes and test non-contiguous arrays; do not claim zero-copy automatically.
5. Verify parity and record build versions, compiler options and lockfile. Stop on unresolved toolchain issues.

Use repository-root-relative paths. Follow AGENTS.md and the phase gates.
