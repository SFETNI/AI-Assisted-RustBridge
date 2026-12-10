---
name: python-to-rust-core
description: "Translate explicitly contracted typed Python functions into safe idiomatic Rust with ownership and error handling; use for bounded candidate implementation."
---

# Python To Rust Core

1. Inspect the migration plan and frozen acceptance checks. Use `Result` for invalid input and explicit numeric types.
2. Map each semantic construct deliberately: Python ints vs bounded Rust ints; list ownership vs slices; Python exceptions vs Result; None vs Option. Dynamic dispatch, arbitrary precision, reflection and generators require separate contracts.
3. Use borrowed slices for inputs, owned results where needed, and avoid needless cloning. Do not introduce unsafe or unwrap on user-controlled invalid data.
4. Write focused Rust unit tests independent of the public acceptance cases. Run cargo test and Clippy; do not loosen validation.
5. Build the candidate in a separate module. No Python oracle calls, fixture specialization, or silent fallback. Report unsupported behaviors.

Use repository-root-relative paths. Follow AGENTS.md and the phase gates.
