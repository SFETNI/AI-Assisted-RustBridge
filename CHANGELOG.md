# Changelog

## 0.1.0 (2026-12-10): first public preview

- `rustbridge verify`: frozen fixed cases with SHA-256 integrity checks (`core-v1`: 42 cases, `loops-v1`: 41 cases).
- `rustbridge fuzz`: Hypothesis property-based differential testing against the Python reference: valid and
  out-of-contract inputs, float64/float32/int64 dtypes, C/Fortran/strided layouts, exception parity, input-mutation
  checks (values, shape, strides, dtype, writeability), minimal counterexamples.
- `rustbridge bench`: parity-gated timing of the reference, verified baselines (e.g. Numba) and the candidate;
  `list` and `ndarray` calling protocols.
- `rustbridge decide`: one verdict per task at several input sizes (`verdict-rules/2`): `REJECT`, `KEEP_PYTHON`,
  `PREFER_<baseline>`, `MIGRATE_RUST`, `DEPENDS_ON_SIZE`, `CONTRACT_ERROR`; JSON and Markdown reports.
  Baselines must pass the same correctness gates as the candidate.
- Bring your own function: `rustbridge contract init` / `contract freeze` and `--suite NAME.contract.toml`.
- Examples: starter list-based Rust crate, a zero-copy PyO3 + `numpy` crate for 10 tasks, Numba baselines, and a
  worked bring-your-own-function example; the Rust crates were written by Codex and verified by the harness.
- Results of the first local evaluation in `docs/RESULTS.md`.
