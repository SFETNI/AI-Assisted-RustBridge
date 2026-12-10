# Contributing

Open a bounded issue with motivation, scope, contract impact, risk, and test plan. Prefer one task or capability per PR. Read AGENTS.md. Keep generated reports and build products out of Git unless deliberately curated research artifacts.

For candidate changes, leave the frozen corpus untouched. Add new regression tests to a separate file; version a new corpus only in a dedicated, approved PR. Include dependency provenance and compatibility notes. Report real commands, exit codes, skipped checks, failing cases and negative performance findings. Review benchmark methodology as carefully as code.

Run `python -m pytest -q`, `rustbridge check-integrity` (and `--suite loops-v1`) and `python scripts/sync_skills.py --check` before opening a PR. By contributing you agree that your contribution is licensed under the MIT License of this repository.
