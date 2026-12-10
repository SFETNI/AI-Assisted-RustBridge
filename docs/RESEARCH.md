# Research opportunity

Working question: Do domain-specific agent skills, explicit contracts and independent executable verification improve Python-to-Rust migration reliability for scientific computing and ML under comparable resource budgets?

Proposed experiment groups: A direct agent translation, B + migration skills, C + library/semantic mappings, D + compile feedback, E + differential tests, F full bounded repair. Ensure equivalent tools and budgets except the controlled intervention. Consider a factorial design if resources allow; sequential ablations alone conflate interactions. Evaluate independent held-out tasks with repeated seeds/trials and uncertainty. Report compilation, semantic success, coverage, abstention accuracy, repair iterations, cost/time, latency, memory when implemented, and human code quality. Record unsuccessful tasks and category-wise results. No novel contribution or publication readiness is asserted yet.

## Landscape to investigate before claiming novelty

- [py2many](https://github.com/py2many/py2many), [Depyler](https://github.com/paiml/depyler): transpilation and verification.
- [Alchemize](https://github.com/pymc-labs/alchemize): LLM-assisted scientific migration; verify latest features and licensing before comparison.
- [RustRepoTrans](https://github.com/SYSUSELab/RustRepoTrans): repository-level translation benchmark; inspect paper, task definitions and licensing before reuse.
- Agent Skills specification, automated program repair, differential testing, translation validation, numerical equivalence, Python/Rust interoperability and end-to-end profiling.

These are starting points, not a completed systematic literature review. Re-check repository availability, licenses, state of the art and related papers locally. The starter uses original toy numerical tasks rather than importing external benchmark code/data. Plan a larger workload set (e.g. 100 tasks across numeric, scientific, feature engineering, inference and interop) only after the pilot is valid.

Potential contributions: portable migration skills and rules; a local verification-first migration framework; a transparent empirical benchmark focused on ML/data workloads. Validate actual differentiation and user need through small reproducible examples and developer feedback before spending months building a broad agent platform.
