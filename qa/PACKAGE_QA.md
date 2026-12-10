# Starter package QA

This is the preparation-time evidence, not a local native migration result.

| Check | Result |
|---|---|
| Python version | 3.13.5 |
| NumPy version | 2.3.5 |
| pytest | 9.0.2 |
| `python -m pip install --no-deps --no-build-isolation -e .` | Successful with preinstalled dependencies |
| `PYTHONPATH=src pytest -q` | 22 passed |
| Frozen corpus hash verification | Passed (4 files) |
| `rustbridge verify --candidate reference` | 42/42 passed (18 dev, 24 public challenge); see reference-smoke.json |
| Benchmark harness smoke (reference candidate; rows=16, cols=3, repeats=3) | All 6 workloads ran; timing is not evidence of Rust performance |
| Static inventory smoke | Passed |
| Skill synchronization | 9 canonical skill files identical in both agent directories |
| Migration plan JSON Schema and example | Validated with jsonschema (preinstalled optional QA tool) |
| Native Rust compilation, formatting, Clippy, PyO3 build and native parity | NOT RUN: cargo, rustc and maturin absent |
| GitHub Actions | NOT RUN: local package only |

## Residual limitations and decisions

The package chooses a model-independent, agent-driven CLI rather than an autonomous agent. The initial Rust kernels use safe Vec/slice code, not ndarray or zero-copy integration. Native dependency/API compatibility, rustfmt and Clippy remain to be tested locally. Python package install was tested with existing dependencies, not on a fresh internet-connected machine. There is no Rust Cargo.lock yet, no toolchain lock, and no fully resolved Python dependency lock. CI is supplied but unexecuted. The candidate runner imports trusted code in-process; it is not sandboxed and cannot time out native hangs or contain crashes. Public fixtures are visible and finite, not proof of semantic equivalence or hidden benchmark evidence. Name, license, third-party notices and research novelty require owner confirmation before release. No external API, GitHub push, commits, release, or credentials were used.

Phase 0 remains open until the native build and parity checks succeed on the user's machine. Use prompts/01-local-baseline.md as the next action.
