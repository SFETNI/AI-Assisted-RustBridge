# Windows setup without administrator rights

The usual Rust setup on Windows needs the Visual C++ Build Tools (the MSVC linker), which require administrator
rights to install. If you have them, use the standard MSVC toolchain. Otherwise, everything below installs per user
and was validated on Windows 11 (2026-12-10).

| Tool | How | Notes |
|---|---|---|
| Rust 1.100 | `winget install Rustlang.Rustup`, then `rustup toolchain install stable-x86_64-pc-windows-gnu` and `rustup default stable-x86_64-pc-windows-gnu` | The default MSVC host needs `link.exe` from the Build Tools (admin). |
| MinGW-w64 (WinLibs, GCC 16.2) | `winget install BrechtSanders.WinLibs.POSIX.UCRT --scope user` | Rust's bundled self-contained MinGW can link executables, but not PyO3 extensions: it lacks `as.exe` (needed by `dlltool` for the Python import library) and the LTO linker plugin. WinLibs' `mingw64\bin` must be on PATH. |
| uv | `winget install astral-sh.uv --scope user` | Creates the venv and fetches Python 3.13. |

Then from the repository root:

```powershell
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe -e ".[dev,baselines]"
$env:VIRTUAL_ENV = "$PWD\.venv"
cd examples\native_nd; ..\..\.venv\Scripts\maturin.exe develop --release --uv; cd ..\..
.venv\Scripts\rustbridge.exe --suite loops-v1 verify --candidate rustbridge_nd
```

## Known pitfalls

- **Path length.** Cargo's test executables live deep under `target\`. With a long checkout path they exceed the
  260-character Windows limit ("The system cannot find the path specified", os error 3). Use a short checkout
  path, or set `CARGO_TARGET_DIR` to a short folder such as `%LOCALAPPDATA%\rbt`.
- **`cargo test` of a crate that links Python** (the `numpy` crate does) needs the Python runtime DLL on PATH,
  for example the folder of the uv-managed `python.exe`.
- **Plain `cargo build` of a PyO3 crate** outside maturin needs `PYO3_PYTHON` pointing at the interpreter.
- **Timings.** windows-gnu builds are not the common distribution target. Treat local timings as development
  evidence; take published numbers from Linux CI (and MSVC CI on Windows) once remote CI is enabled.
- **Locked extension files.** A running Python process that imported an extension keeps its `.pyd` locked;
  `maturin develop` cannot replace it until that process exits.
- **Slow process start.** On managed Windows machines (endpoint protection scanning every DLL load) a new Python
  process that imports NumPy can take several seconds. Process isolation (the default) starts a worker per round,
  per cold-start run and after every crash, so `decide` takes minutes rather than seconds. For quick iteration use
  `--isolation inprocess --cold-runs 0 --rounds 2`; keep the defaults for numbers you report.
- **Crash dialogs.** Workers disable the Windows Error Reporting dialog, so a crashing extension exits at once and is
  reported as a crash (exit codes are shown in hex, e.g. `0xC0000005` for an access violation).
