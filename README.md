# AI-Assisted RustBridge

**Verified Python-to-Rust migration for scientific computing and ML.**

RustBridge is a local-first, agent-compatible engineering toolkit: identify migration candidates, define behavioral contracts, generate Rust with a coding agent, validate against frozen Python behavior, and benchmark the end-to-end migration. It is not a universal transpiler or an autonomous agent. Python remains the reference; Rust must earn its place through evidence.

> Repository and distribution name: `ai-assisted-rustbridge`; the command and Python package are `rustbridge`. Not related to the `rustbridge` FFI library on PyPI and crates.io.
>
> Status: pre-alpha (0.1.0.dev0), validated locally only (Windows 11, Python 3.13, Rust 1.100 windows-gnu). Measured results and their limits are in [docs/RESULTS.md](docs/RESULTS.md). Nothing is published.

## What it does

Given a Python reference function and a candidate implementation (Rust via PyO3, or anything importable), RustBridge answers one question with evidence: **should this function be migrated?**

```bash
rustbridge --suite loops-v1 --output runs/decision.json decide \
    --candidate rustbridge_nd --protocol ndarray \
    --baseline examples/baselines/numba_loops.py \
    --size 1024x16 --size 16384x64 --markdown runs/decision.md
```

1. **Fixed cases**: frozen public acceptance cases (`verify`), hash-protected against edits.
2. **Property-based fuzzing**: Hypothesis generates valid and out-of-contract inputs in C, Fortran and strided layouts, checks values against contract tolerances, exception parity and input mutation, and shrinks any failure to a minimal counterexample (`fuzz`).
3. **Parity-gated benchmark**: Python reference vs verified baselines (e.g. Numba) vs candidate, at several sizes (`bench`).
4. **Verdict per task**: `REJECT`, `KEEP_PYTHON`, `PREFER_<baseline>`, `MIGRATE_RUST`, or `DEPENDS_ON_SIZE`, using versioned rules (`verdict-rules/2`). Keeping Python is a valid, often correct, answer. Baselines must pass the same fixed-case and fuzz gates as the candidate. `CONTRACT_ERROR` means your own reference contradicts its declared contract.

### Your own functions

Describe your function's inputs in a small TOML contract, freeze it, and every command above works on it:

```bash
rustbridge contract init my_features.py              # draft my_features.contract.toml (static read)
rustbridge contract freeze my_features.contract.toml # check the contract against your code, freeze cases + hashes
rustbridge --suite my_features.contract.toml decide --candidate my_features_rs --protocol ndarray
```

Guide and contract reference: [docs/BRING_YOUR_OWN_FUNCTION.md](docs/BRING_YOUR_OWN_FUNCTION.md). Worked example: [examples/byof/](examples/byof/).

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

## Suites and candidates

| Suite | Tasks | Public cases |
|---|---|---|
| `core-v1` | standardize, minmax, row_l2, linear_scores, clip_vector, moving_average (vectorized NumPy) | 42 |
| `loops-v1` (r2) | ewma, dtw_distance, tree_predict, rolling_max (explicit loops / recurrences) | 41 |
| `examples/byof/signal_features.contract.toml` | detect_peaks, haversine_km, knn_mean_distance (a user suite, generated by `contract freeze`) | 54 |

| Candidate | What it is |
|---|---|
| `examples/native` (`rustbridge_native`) | Starter crate: safe `Vec<Vec<f64>>` kernels, list protocol, core-v1 only |
| `examples/native_nd` (`rustbridge_nd`) | Written by Codex from a spec: PyO3 + `numpy` crate, reads NumPy arrays without list conversion (strided views included), all 10 tasks, GIL released in loops |
| `examples/baselines/numba_loops.py` | Numba `@njit` baseline for loops-v1 (`pip install -e '.[baselines]'`) |

Build a native candidate with `maturin develop --release` from its folder (see [docs/WINDOWS.md](docs/WINDOWS.md) for a no-admin Windows toolchain).

## What is implemented?

| Component | Status |
|---|---|
| CLI, AST inventory, frozen fixture integrity, verification, report output | Implemented and Python-tested |
| Public benchmark corpus | 6 tasks, 42 cases (18 dev / 24 public challenge) |
| End-to-end timing harness | Implemented; list and ndarray protocols; verified baselines; parity gate |
| Property-based fuzzing (`fuzz`) and verdicts (`decide`) | Implemented and tested |
| Bring your own function (`contract init`, `contract freeze`, `--suite X.contract.toml`) | Implemented and tested; float vector/matrix and scalar arguments |
| Rust candidates | `rustbridge_native` (starter) and `rustbridge_nd` (zero-copy reads) built and verified locally |
| Rules, migration contracts, reusable skills and mappings | Starter knowledge base, not comprehensive |
| CI | Workflow supplied, not run (no GitHub work until local validation is complete) |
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
