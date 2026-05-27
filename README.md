Adaptive Neurofeedback Controller
================================

This repository contains the simulation and evaluation code for the adaptive
neurofeedback controller experiments. The core simulator pipeline assumes causal
lagged features:

```text
[lat(t), lat(t-1), lat(t-2), lat(t-3), lat(t-4), NF_action(t)] -> lat(t+1)
```

The original scripts intentionally keep local hard-coded paths for the trained
GP simulators and feature-vector files. Those paths are fragile but useful for
the local research workflow, so they have not been removed or replaced.

Install
-------

Use Python 3.12 64-bit if possible.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Quick Checks
------------

```powershell
python test_baselines.py
python -m compileall .
```

Final Experiment
----------------

Smoke run:

```powershell
python final_experiment.py --quick --skip-mlp --results-dir results\quick_final
```

Full run:

```powershell
python final_experiment.py --results-dir C:\Users\bhara\Desktop\final_neurofeedback_results
```

Use `--overwrite` only when you intentionally want to write into a non-empty
results folder:

```powershell
python final_experiment.py --quick --skip-mlp --results-dir results\quick_final --overwrite
```

Useful options:

```text
--quick              seed 42, first 2 available subjects, RFF-TS/Linear-TS, off/hard modes
--skip-mlp           skip Bootstrapped MLP-TS if scikit-learn is missing or runtime is too slow
--results-dir PATH   choose where CSV/JSON outputs are saved
--overwrite          allow writing into a non-empty output folder
```

Data Availability
-----------------

Raw EEG data, generated `.npy` feature vectors, and trained `.joblib` GP
simulators may not be included in a public repository. The final runner will
fail with a clear message if simulator files, feature vectors, `joblib`, or
`scikit-learn` are missing.
