# AI-Assisted RustBridge

**Should this Python function be rewritten in Rust? Get the answer from evidence, not from enthusiasm.**

[![CI](https://github.com/SFETNI/AI-Assisted-RustBridge/actions/workflows/ci.yml/badge.svg)](https://github.com/SFETNI/AI-Assisted-RustBridge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)
![Status: preview](https://img.shields.io/badge/status-0.1.0%20preview-orange)

AI coding agents can now port a numeric Python function to Rust in minutes. Whether the port is **correct**, and
whether it is **worth having**, are separate questions. RustBridge answers both:

1. It checks a candidate implementation (Rust via PyO3, Numba, anything importable) against your Python function
   with frozen test cases and thousands of generated inputs, including the awkward ones.
2. It times the candidate against your Python *and* against a fair alternative such as Numba, at several input sizes.
3. It returns one verdict per function: migrate, use Numba, keep Python, or reject.

The agent writes the code; the harness decides. Keeping Python is a valid, often correct, outcome.

```mermaid
flowchart LR
    P["Your Python function<br/>(the reference)"] --> V
    C["Candidate<br/>Rust / Numba / ..."] --> V
    V["1 · Fixed cases<br/>frozen, hash-protected"] --> F["2 · Fuzzing<br/>generated valid and invalid inputs"]
    F --> B["3 · Benchmark<br/>Python vs baselines vs candidate<br/>at several sizes"]
    B --> D{"4 · Verdict"}
    D --> M["MIGRATE_RUST"]
    D --> N["PREFER_NUMBA"]
    D --> K["KEEP_PYTHON"]
    D --> S["DEPENDS_ON_SIZE"]
    V -. any failure .-> R["REJECT<br/>+ minimal failing input"]
    F -. any failure .-> R
```

## What a result looks like

From the worked example in [`examples/byof/`](examples/byof/): three functions, a Rust port written by Codex, and a
Numba baseline. Times are medians per call on a Windows laptop.

| Function | Python | Numba | Rust | Verdict |
|---|---|---|---|---|
| `detect_peaks` (sequential scan, 1M samples) | 171.5 ms | 5.2 ms | 10.0 ms | **PREFER_NUMBA**: Rust is 17x faster than Python, Numba faster still |
| `haversine_km` (vectorized NumPy, 1M pairs) | 109.0 ms | 47.5 ms | 62.2 ms | **DEPENDS_ON_SIZE**: keep Python for small inputs, Numba for large |
| `knn_mean_distance` (O(n²·d), 2000 × 64) | 298.8 ms | 132.5 ms | 89.3 ms | **DEPENDS_ON_SIZE**: Rust leads Numba by 2.4x at 1024 points, 1.48x at 2000 |

Every Rust function first passed 54/54 frozen cases and 1,250 generated inputs each. A failing candidate never gets
timed: it gets `REJECT` and the smallest input that breaks it. Real output for a port that converts its integer
argument with `int(...)` instead of rejecting non-integers:

```text
detect_peaks, invalid inputs: reference raised ValueError, candidate gave a result
args = [{"shape": [1], "values": [0.0]}, 0.0, true]      # refractory=True must be rejected
```

## Verdicts

| Verdict | Meaning | What to do |
|---|---|---|
| `REJECT` | The candidate disagrees with your function on at least one input | Fix the candidate; the report contains a minimal failing input |
| `KEEP_PYTHON` | Correct, but less than 1.5x faster than your Python | Keep Python |
| `PREFER_NUMBA` (`PREFER_<baseline>`) | Correct and fast, but a verified baseline is within 1.5x of it | Use the simpler option: no Rust build to maintain |
| `MIGRATE_RUST` | Correct and at least 1.5x faster than Python and every verified baseline, at every size | Migrate (the label assumes the candidate is the Rust port) |
| `DEPENDS_ON_SIZE` | The verdict changes with input size | Decide from your real data sizes; never pick the favourable size |
| `CONTRACT_ERROR` | Your own Python function contradicts its declared contract | Fix the contract or the function first |

Rules are versioned (`verdict-rules/2`), and the 1.5x threshold is configurable (`--min-gain`).

## Quick start

Requirements: Python 3.11–3.13 and Git. For your own Rust ports you also need Rust and
[maturin](https://www.maturin.rs/); on Windows without administrator rights see [docs/WINDOWS.md](docs/WINDOWS.md).

**Windows (PowerShell)**

```powershell
git clone https://github.com/SFETNI/AI-Assisted-RustBridge.git
cd AI-Assisted-RustBridge
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,baselines]"
python -m pytest -q
```

**Linux / macOS**

```bash
git clone https://github.com/SFETNI/AI-Assisted-RustBridge.git
cd AI-Assisted-RustBridge
python -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[dev,baselines]'
python -m pytest -q
```

**Check a port without any Rust** (the Numba version of the example functions):

```powershell
rustbridge --suite examples/byof/signal_features.contract.toml verify --candidate examples/byof/signal_features_numba.py
rustbridge --suite examples/byof/signal_features.contract.toml fuzz --candidate examples/byof/signal_features_numba.py --protocol ndarray --examples 500
```

**Full verdict with the Rust port** (needs Rust):

```powershell
cd examples/byof/native
maturin develop --release
cd ../../..
rustbridge --suite examples/byof/signal_features.contract.toml decide --candidate signal_features_rs --protocol ndarray `
  --baseline examples/byof/signal_features_numba.py --size 1024x16 --size 16384x64 --markdown runs/report.md
```

(On Linux/macOS replace the trailing backtick with `\`.) Open `runs/report.md` for the verdicts, timings and any
counterexamples.

## Use it on your own functions

Describe what your function accepts in a short TOML contract. RustBridge generates the tests from it.

```mermaid
flowchart TD
    A["my_features.py<br/>your numeric functions"] -->|rustbridge contract init| B["my_features.contract.toml<br/>draft: argument kinds, sizes, bounds, tolerances"]
    B -->|you review the TODOs| B2["contract"]
    B2 -->|rustbridge contract freeze| C{"Does your code<br/>match the contract?"}
    C -->|no| E["Stops with a minimal example<br/>to fix the contract or the code"]
    C -->|yes| F["Frozen cases + SHA-256 manifest"]
    F --> G["Port with a coding agent<br/>Rust via PyO3, or Numba"]
    G -->|rustbridge decide| H["Verdict report<br/>JSON + Markdown"]
```

```powershell
rustbridge contract init my_features.py                 # reads signatures only; your code is not executed
# edit my_features.contract.toml
rustbridge contract freeze my_features.contract.toml    # checks your code against the contract, freezes cases
rustbridge --suite my_features.contract.toml decide --candidate my_features_rs --protocol ndarray --baseline my_features_numba.py
```

A contract entry looks like this:

```toml
[functions.knn_mean_distance]
atol = 1e-9
rtol = 1e-9
validates_inputs = true     # the function raises ValueError outside the contract; candidates must too
dims = { n = { min = 2, max = 25, bench_max = 2000 }, d = { min = 1, max = 5 } }
args = [
  { name = "points", kind = "matrix", rows = "n", cols = "d", min = -1e3, max = 1e3 },
  { name = "k", kind = "int", min = 1, max = "n-1", strict_type = true, bench = 10 },
]
```

Full guide and contract reference: [docs/BRING_YOUR_OWN_FUNCTION.md](docs/BRING_YOUR_OWN_FUNCTION.md).

## Where the AI fits

RustBridge does not call any LLM itself. It is built to sit next to a coding agent (Codex, Claude Code, ...) and to
be the part of the loop that the agent cannot argue with.

```mermaid
sequenceDiagram
    participant H as You
    participant A as Coding agent
    participant R as RustBridge
    H->>A: Port these functions (contract + skills + AGENTS.md)
    A->>A: Writes the Rust crate, builds it
    A->>R: rustbridge fuzz
    R-->>A: REJECT + minimal failing input
    A->>A: Repairs (at most 3 rounds)
    A->>R: rustbridge decide
    R-->>H: Verdict report with evidence
    H->>H: Accept, prefer Numba, or keep Python
```

- [`AGENTS.md`](AGENTS.md) (also read by Claude Code via [`CLAUDE.md`](CLAUDE.md)): the engineering policy, e.g. never
  edit frozen cases or tolerances to get a pass, no `unsafe`, no speed claims without measurements.
- [`skills/`](skills/): reusable agent skills (NumPy semantics, PyO3 integration, differential testing,
  benchmarking, migration decisions), synchronized into `.agents/skills/` and `.claude/skills/`.
- [`prompts/`](prompts/) and [`START_HERE.md`](START_HERE.md): ready-made prompts and the two-agent
  (implementer + independent reviewer) workflow.

The Rust crates in `examples/native_nd/` and `examples/byof/native/` were written by Codex from a written
specification and then verified by the harness; an independent Codex review of the harness itself found gaps that
were fixed with regression tests.

## What the fuzzer checks

For each function, Hypothesis generates hundreds to thousands of inputs and compares the candidate with your function:

- **Values** within your tolerances (`atol`, `rtol`), and the same output shape.
- **Dtypes and memory layouts**: float64, float32 and int64 arrays; C order, Fortran order and strided views.
- **Errors**: out-of-contract inputs (NaN/inf, out-of-range values, wrong rank, empty or mismatched sizes, wrong
  argument types) must raise `ValueError` exactly where your function does: not `TypeError`, not a crash, not a
  silent result.
- **No input mutation**: values, shape, strides, dtype and writeability are compared before and after the call.
- **Minimal counterexamples**: any failure is shrunk to the smallest input that still fails.

## What's in the repository

| Path | Contents |
|---|---|
| `src/rustbridge/` | The harness: `verify`, `fuzz`, `bench`, `decide`, `contract`, `analyze` |
| `benchmarks/` | Built-in suites: `core-v1` (6 vectorized NumPy tasks, 42 cases) and `loops-v1` (4 loop-heavy tasks, 41 cases) |
| `examples/byof/` | Worked bring-your-own-function example: reference, contract, Numba baseline, Codex's Rust port |
| `examples/native_nd/` | Rust (PyO3 + `numpy` crate) for all 10 built-in tasks, reading NumPy arrays without copying to lists |
| `examples/native/` | The original list-based Rust starter (rejected by fuzzing: wrong exception types) |
| `examples/baselines/` | Numba baseline for `loops-v1` |
| `skills/`, `rules/`, `mappings/`, `schemas/` | Agent knowledge: skills, rule registry, NumPy→Rust mappings, schemas |
| `docs/` | [Results](docs/RESULTS.md), [bring your own function](docs/BRING_YOUR_OWN_FUNCTION.md), [architecture](docs/ARCHITECTURE.md), [evaluation](docs/EVALUATION.md), [roadmap](docs/ROADMAP.md), [Windows setup](docs/WINDOWS.md) |

All commands: `rustbridge --help`. Every command accepts `--suite core-v1`, `--suite loops-v1` or
`--suite path/to/NAME.contract.toml`, and `--output FILE.json` for a JSON report.

## Findings so far

Details and method in [docs/RESULTS.md](docs/RESULTS.md).

- **Fuzzing finds what fixed cases miss.** The starter Rust crate passed 42/42 fixed cases and was still rejected on
  every task: malformed inputs raised `TypeError` instead of `ValueError`.
- **For loop-heavy numeric code, Rust and Numba run at about the same speed** (Rust at 0.5–1x Numba's speed on 5 of
  6 loop tasks), both 3–50x faster than pure Python loops. The question is usually "Rust or Numba?", not
  "Rust or Python?".
- **For code that is already vectorized NumPy, gains are small and change with input size.**
- **Unfair baselines produce false wins.** Twice, a clear Rust "win" shrank or disappeared once the Numba baseline
  was written as carefully as the Rust. Baselines need the same algorithm, not only the same answer.

## Limits

- Preview release: one development machine, single runs per configuration; treat differences under ~10–20% as noise.
- Contract arguments: float vectors and matrices, float and int scalars. Not yet: integer index arrays, 3-D+ arrays,
  strings, keyword-only or optional arguments, multiple outputs.
- Fixed cases are public and fuzzing samples a bounded domain: strong evidence, not a proof of equivalence.
- Your function, candidates and baselines run in-process. Use RustBridge only on code you trust.

## Contributing and license

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) and the [roadmap](docs/ROADMAP.md).
Released under the [MIT License](LICENSE). Not affiliated with the unrelated `rustbridge` FFI library on PyPI and
crates.io; this project's command and Python package are named `rustbridge`, its distribution `ai-assisted-rustbridge`.
