# Adaptive Neurofeedback Controller

Research code for evaluating adaptive neurofeedback controllers against
subject-specific Gaussian-process simulators. This repository supports a
high-school research project and is not a clinical system or medical device.

The causal simulator input is:

```text
[lat(t), lat(t-1), lat(t-2), lat(t-3), lat(t-4), NF_action(t)] -> lat(t+1)
```

`final_experiment_v2.py` is the authoritative experiment runner. Scripts under
`legacy/` are preserved for provenance and must not be used for new reported
results.

## Repository Map

```text
baseline_bandits.py       Linear-TS and bootstrapped MLP-TS controllers
rff_bandit.py             RFF Thompson-sampling controller
support_constraints.py    support diagnostics, filtering, and penalties
simulation_core.py        shared original simulator helpers used by V2
simulation_core_v2.py     reproducible V2 episode and RNG controls
final_experiment_v2.py    checkpointable V2 LOOCV runner
aggregate_results_v2.py   subject-level aggregation and bootstrap intervals
adaptation_ablation.py    frozen-versus-online evaluation
validate_simulators.py    one-step and corrected recursive-rollout validation
mlp_baseline_audit.py     MLP viability audit
linear_trace_audit.py     targeted Linear-TS trace audit
results_explorer.py       local browser for generated result folders
docs/                     experiment, dataset, audit, and result documentation
legacy/                   superseded scripts retained for provenance
```

## Environment

The final V2 runs recorded Python 3.12.13 on 64-bit Windows. Create an isolated
environment and install the declared dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## External Artifacts

Raw EEG data, lagged feature vectors, and trained `.joblib` GP simulators are
not stored in Git. The historical local defaults are retained in the scripts,
but all active experiment and validation commands accept path overrides:

```powershell
$simulators = "C:\path\to\gp_simulators"
$vectors = "C:\path\to\lagged_feature_vectors"
```

Expected simulator names are
`gp_simulator_<subject>_rational_quadratic.joblib`. Expected vector names are
`<subject>_X_vectors.npy`, `<subject>_y_targets.npy`, and optionally
`<subject>_rest_seed_windows.npy` for subjects `xp101` through `xp110`.

See [docs/DATASET.md](docs/DATASET.md) for source-dataset documentation and
[docs/EXPERIMENT_SPEC_V2.md](docs/EXPERIMENT_SPEC_V2.md) for the implemented
experimental specification.

## Tests

These checks use synthetic simulators and do not launch full LOOCV runs:

```powershell
python test_experiment_v2.py
python test_baselines.py
```

## Quick Experiment

The quick mode uses two available subjects, seed 42, RFF/Linear controllers,
and Off/Soft support:

```powershell
python final_experiment_v2.py `
  --quick `
  --simulator-dir $simulators `
  --training-vector-dir $vectors `
  --results-dir results\smoke\final_experiment_v2_quick
```

## Full V2 Commands

Full runs are expensive. Run methods into separate new folders so interrupted
runs can resume safely and existing evidence is not overwritten.

```powershell
python final_experiment_v2.py `
  --methods rff_ts `
  --support-modes off soft hard `
  --seeds 42 0 1 `
  --evaluation-update-mode online `
  --checkpoint-every-fold `
  --simulator-dir $simulators `
  --training-vector-dir $vectors `
  --results-dir results\main\final_rff_v2_reproduction
```

```powershell
python final_experiment_v2.py `
  --methods linear_ts `
  --support-modes off soft hard `
  --seeds 42 0 1 `
  --evaluation-update-mode online `
  --checkpoint-every-fold `
  --simulator-dir $simulators `
  --training-vector-dir $vectors `
  --results-dir results\main\final_linear_v2_reproduction
```

## Validation And Audits

Corrected simulator validation:

```powershell
python validate_simulators.py `
  --simulator-dir $simulators `
  --training-vector-dir $vectors `
  --output-dir results\main\simulator_validation_reproduction
```

Corrected adaptation ablation, which should be run before publishing final
adaptation metrics:

```powershell
python adaptation_ablation.py `
  --simulator-dir $simulators `
  --training-vector-dir $vectors `
  --results-dir results\main\adaptation_ablation_reproduction
```

Targeted audit commands and their scope are described in
[docs/RESULTS.md](docs/RESULTS.md).

## Results

Generated results remain local and are grouped under:

- `results/main`: completed primary evidence.
- `results/requires_rerun`: stale or incomplete outputs.
- `results/smoke`: quick and partial checks.
- `results/deprecated`: superseded outputs retained for provenance.

Run the local explorer with:

```powershell
python results_explorer.py --results-dir results
```

Only reviewed manifests, final tables, and audit summaries should be included
in a future reproducibility release. Full traces, model files, feature vectors,
and duplicated schedules remain outside Git.

## Known Limitations

- `GPsimV1.py` preserves the historical GP training implementation, but its
  selected all-subject mode currently has model-saving disabled. Do not present
  it as a working end-to-end simulator reproduction command until repaired.
- `results/requires_rerun/adaptation_ablation_v2` predates final-laterality
  output fields and is not the final adaptation artifact.
- Linear-TS uses an affine action score, so its grid argmax is generally an
  endpoint selected by the sampled action-coefficient sign.
- Dataset access and redistribution remain subject to the source dataset's
  terms and the project's research oversight requirements.

## Citation And License

Citation metadata and a software license must be added after confirming the
author name, project title, and school or institutional ownership requirements.
Until then, no reuse license is granted by this repository.
