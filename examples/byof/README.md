# Example: bring your own function

`signal_features.py` stands in for *your* code: three numeric feature functions. Everything else in this folder was
derived from it with the bring-your-own-function workflow ([guide](../../docs/BRING_YOUR_OWN_FUNCTION.md)).

| File | What it is |
|---|---|
| `signal_features.py` | The trusted Python reference (detect_peaks, haversine_km, knn_mean_distance) |
| `signal_features.contract.toml` | Its input contract: argument kinds, sizes, bounds, tolerances |
| `signal_features.cases.json`, `signal_features.frozen.sha256.json` | Written by `rustbridge contract freeze` (54 cases); do not edit |
| `signal_features_numba.py` | Numba baseline, one compiled call per function |
| `native/` | Rust port (PyO3, module `signal_features_rs`) written by Codex from the reference and contract only |

```powershell
cd native; maturin develop --release; cd ..\..\..
rustbridge --suite examples/byof/signal_features.contract.toml decide --candidate signal_features_rs --protocol ndarray `
  --baseline examples/byof/signal_features_numba.py --examples 1000 --repeats 10 --size 1024x16 --size 16384x64 `
  --markdown runs/byof-decide.md
```

Result on the development laptop (2026-12-10): all three Rust functions pass 54/54 fixed cases and 1,250 generated
inputs each, and the verdicts are `PREFER_NUMBA` for detect_peaks, `DEPENDS_ON_SIZE` for haversine_km and
knn_mean_distance. Details in [docs/RESULTS.md](../../docs/RESULTS.md).
