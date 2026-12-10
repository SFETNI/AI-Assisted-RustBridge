# Local kickoff

This package is a working Python-side foundation plus a Rust example awaiting a native build. Do not start by generating more skills or migrating entire repositories. Close Phase 0 with reproducible evidence.

## Session 1 — establish the baseline

- Extract the ZIP, `cd rustbridge-ai`, and `git init`.
- Inspect the repository; choose your Git author identity and confirm the proposed project name and license before publication. No remote, credentials, or commits were created for you.
- Create a virtual environment and follow the README. Check Python tests and the frozen corpus before changes.
- Confirm `rustc --version`, `cargo --version`, `python --version`, `maturin --version`. Install missing prerequisites if you approve the installation. Do not silently downgrade or alter dependency versions.
- Give Codex or Claude Code the contents of `prompts/01-local-baseline.md`.
- Keep generated reports in `runs/` (ignored). Commit only intended source/docs once you have reviewed the diff; keep a copy of the exact native toolchain, lockfile, logs and benchmark methodology.

## Suggested first local commands

```bash
git init
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
rustbridge check-integrity
rustbridge --output runs/baseline.json verify --candidate reference
```

Then use either `codex` or `claude` (assuming you installed and authenticated the relevant CLI). Paste the kickoff prompt; do not rely on a terminal command syntax that may differ by version. The agent should read the instructions, run the actual checks, repair only implementation errors, and hand back a factual baseline report. No API key is required by RustBridge itself.

## Two-agent workflow

1. Agent A implements a bounded issue on a feature branch.
2. Agent B reviews read-only against the unchanged contract, independently executes tests, and reports defects with paths/line numbers.
3. Agent A resolves defects; the human reviews acceptance evidence and commits.
4. Never let both agents concurrently edit the same checkout. For parallel experiments use separate worktrees and explicitly assigned ownership.

## First definition of done

- All Python tests pass.
- Frozen corpus integrity passes without regeneration.
- Native unit tests compile and pass.
- The release-built PyO3 module imports and passes all 42 public cases.
- One benchmark report contains parity-checked timings and environment; negative speedups are acceptable.
- Remaining semantic, native and research limitations are documented. Do not mark the milestone complete if native checks are blocked.

Then proceed to the ndarray/rust-numpy phase in `docs/ROADMAP.md`. No publishing, release, or GitHub push without your explicit decision.
