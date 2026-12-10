---
name: performance-benchmarking
description: "Measure end-to-end migration performance after parity checks; report workload, versions, conversion overhead, regressions and limitations. Use before claiming speedup."
---

# Performance Benchmarking

1. Read `docs/EVALUATION.md`. Compile the candidate in release mode. Verify all public cases before benchmarking.
2. Run `rustbridge --output runs/native-benchmark.json bench --candidate <module> --rows 1024 --cols 16 --repeats 25` and additional representative shapes.
3. Record environment, versions, threading, compiler flags, commit and corpus hash. Separate transfer overhead from kernel performance when later instrumentation supports it.
4. Report medians and speedup (Python/candidate), including slowdowns. No cherry-picking. Repeat independent runs to assess noise.
5. Make an evidence-backed recommendation: accept, optimize, retain Python, or investigate. Do not interpret reference smoke-test timings as Rust results.

Use repository-root-relative paths. Follow AGENTS.md and the phase gates.
