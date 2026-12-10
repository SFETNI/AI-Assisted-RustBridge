# RustBridge AI

**Verified Python-to-Rust migration for scientific computing and ML.**

RustBridge is a local-first, agent-compatible engineering toolkit: identify migration candidates, define behavioral contracts, generate Rust with a coding agent, validate against frozen Python behavior, and benchmark the end-to-end migration. It is not a universal transpiler or an autonomous agent. Python remains the reference; Rust must earn its place through evidence.

> Status: pre-alpha starter (0.1.0.dev0). The Python harness is tested; the Rust/PyO3 example must be compiled and verified on a machine with Rust installed. No claimed Rust speedup, adoption, or published benchmark result.

## Start here

1. Read [START_HERE.md](START_HERE.md) and [AGENTS.md](AGENTS.md).
2. Install Python 3.11–3.13, Git, and stable Rust using [rustup](https://rustup.rs/). A C/C++ linker and Python development headers may be needed. Windows users can use the MSVC build tools or WSL2. The native toolchain version is not yet locked; record it locally.
3. Run the initial setup from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
rustbridge check-integrity
rustbridge tasks
rustbridge --output runs/reference.json verify --candidate reference
```

PowerShell: `.\.venv\Scripts\Activate.ps1` instead of `source`. On some systems use `python3` for initial setup. A pre-existing `reference` candidate is a harness smoke test, **not** evidence of successful migration.

### Native example

```bash
cargo test --manifest-path examples/native/Cargo.toml --no-default-features
cargo fmt --manifest-path examples/native/Cargo.toml
(cd examples/native && maturin develop --release)
rustbridge --output runs/native-verification.json verify --candidate rustbridge_native
rustbridge --output runs/native-benchmark.json bench --candidate rustbridge_native --rows 1024 --cols 16 --repeats 25
```

On Windows change into `examples/native`, run `maturin develop --release`, then return to the repository root. The benchmark refuses to run unless all public cases pass and each timed workload passes a parity check. Use a disposable environment for trusted code; this harness executes imported candidate code and does not sandbox it.

### Analyze your Python code (without running it)

```bash
rustbridge --output runs/inventory.json analyze benchmarks/reference.py
```

This produces an AST inventory, not a migration plan or a proof of compatibility. It reports annotations, imports and simple risk flags.

### Start with Codex or Claude Code

Open the extracted repository in your terminal, initialize Git, and start one coding agent. Paste `prompts/01-local-baseline.md` into the agent. Both `AGENTS.md` and `CLAUDE.md` point to the same engineering policy. Agent skills are materialized in `.agents/skills/` and `.claude/skills/`, synchronized from `skills/` by `python scripts/sync_skills.py`. Use only one agent as the writer at a time; a second agent can independently review the diff using `prompts/02-independent-review.md`.

## What is implemented?

| Component | Status |
|---|---|
| CLI, AST inventory, frozen fixture integrity, verification, report output | Implemented and Python-tested |
| Public benchmark corpus | 6 tasks, 42 cases (18 dev / 24 public challenge) |
| End-to-end timing harness | Implemented; Python smoke test only |
| Reference Rust core and PyO3 wrapper | Source provided; native build unverified in packaging environment |
| Rules, migration contracts, reusable skills and mappings | Starter knowledge base, not comprehensive |
| CI | Workflow supplied, not run on GitHub |
| LLM API / autonomous agent / repository-wide migration | Intentionally deferred |

## Architecture

```mermaid
flowchart TD
  A[Python source and tests] --> B[Static inventory]
  B --> C[Human-reviewed migration contract]
  C --> D[Frozen Python oracle and cases]
  C --> E[Agent with migration skills]
  D --> F[Independent verification harness]
  E --> G[Rust crate and PyO3 adapter]
  G --> H[Cargo checks and build]
  H --> F
  F -->|Failed: bounded repair| E
  F -->|Passed public checks| I[End-to-end benchmark]
  I --> J[Human accept, revise, or retain Python]
```

The agent never acts as its own oracle. The benchmark reports shape/value comparisons and selected error cases, not formal semantic equivalence. The public challenge split is visible and is not held out from coding agents. See [evaluation protocol](docs/EVALUATION.md).

## First supported workload

Nonempty float64-compatible list inputs, finite values with absolute magnitude at most 1e6, rectangular matrices, explicit scalar parameters. Six tasks: column standardization, min-max scaling, row L2 normalization, linear scores, clipping, and moving averages. Output shape, numeric values, selected exceptions and observed input mutation are checked. Python APIs accepting NumPy arrays are adapted to the list protocol during timing. This is a deliberately constrained demonstrator: no zero-copy ndarray bridge, arbitrary Python semantics, full dtype parity, GPU training, or broad exception parity yet.

## Roadmap and contribution

Read [ROADMAP.md](docs/ROADMAP.md), [ARCHITECTURE.md](docs/ARCHITECTURE.md), [CONTRIBUTING.md](CONTRIBUTING.md), and [RESEARCH.md](docs/RESEARCH.md). Start with a native build and documented parity report. Add capabilities only against explicit tests and contracts. `rustbridge-ai` is a working name; availability and licensing choices must be confirmed before a public release.
