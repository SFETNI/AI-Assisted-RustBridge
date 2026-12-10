# Technical reference entry points

Consult version-matched documentation before implementing API mappings. Links are entry points, not proof of API equivalence.

- Agent Skills specification: https://agentskills.io/specification
- Codex skills: https://developers.openai.com/codex/skills/ ; AGENTS.md: https://developers.openai.com/codex/guides/agents-md/
- Claude Code skills: https://code.claude.com/docs/en/skills ; memory/instructions: https://code.claude.com/docs/en/memory
- Python AST: https://docs.python.org/3/library/ast.html
- NumPy: https://numpy.org/doc/stable/reference/
- Rust Book: https://doc.rust-lang.org/book/
- PyO3 0.30.1 getting started: https://pyo3.rs/v0.30.1/getting-started
- Maturin: https://www.maturin.rs/
- ndarray: https://docs.rs/ndarray/
- rust-numpy: https://docs.rs/numpy/
- Polars Rust: https://docs.rs/polars/
- Burn: https://burn.dev/ ; Candle: https://github.com/huggingface/candle
- ONNX Runtime Rust ecosystem: https://ort.pyke.io/

The starter uses `.agents/skills/` and `.claude/skills/` as project-level skill discovery paths and root agent instruction files. These conventions were checked against provider documentation at preparation time; verify your installed CLI's actual discovery behavior.
