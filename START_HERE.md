# Working on this repository with a coding agent

RustBridge is designed to be driven by a coding agent (Codex, Claude Code or similar) while the harness, not the
agent, decides whether the result is correct. This page is the agent workflow; the [README](README.md) covers
installation and use.

## Setup

Follow the README quick start, then check the baseline before changing anything:

```powershell
python -m pytest -q
rustbridge check-integrity
rustbridge --suite loops-v1 check-integrity
python scripts/sync_skills.py --check
```

## Instructions the agent reads

- [AGENTS.md](AGENTS.md) (also loaded through [CLAUDE.md](CLAUDE.md)): the engineering policy, including the rule
  that frozen corpora, contracts and tolerances are never edited to get a pass.
- `skills/`: reusable migration skills, copied into `.agents/skills/` (Codex) and `.claude/skills/` (Claude Code) by
  `python scripts/sync_skills.py`. Edit the canonical copy in `skills/` only.
- `prompts/`: ready-made task prompts (baseline, independent review, ndarray phase, skill ablation).

## Two-agent workflow

1. Agent A implements one bounded task on a feature branch (for example: port a contract suite to Rust).
2. Agent B reviews read-only against the unchanged contract, runs the checks itself and reports defects with
   file and line.
3. Agent A fixes them; a human reviews the evidence (`rustbridge decide` report) and commits.
4. Never let two agents edit the same checkout at the same time. Use separate worktrees for parallel experiments.

## Definition of done for a candidate

- `rustbridge verify` passes every frozen case.
- `rustbridge fuzz` passes on valid and invalid inputs, with no input mutation.
- `cargo fmt --check` and `cargo clippy -- -D warnings` are clean; `#![forbid(unsafe_code)]` unless approved.
- `rustbridge decide` has been run with a fair baseline, and its verdict is reported as measured, including
  `KEEP_PYTHON` or `PREFER_NUMBA`.
