# Adaptive Neurofeedback Controller

Can adaptive neurofeedback improve simulated EEG laterality compared with
bounded mirror feedback? This project compares two contextual bandit controllers
in subject-specific Gaussian process (GP) simulators and tracks how far their
actions stray from the training data.

Start with the [runbook](docs/FINAL_RERUN_RUNBOOK.md) to reproduce V3 or see the
[results](docs/RESULTS.md) for the main findings.

## Scope

This is a simulation proof of concept using observational data. The results
do not establish clinical safety or a causal treatment effect.

## Methods

- Subjects: `xp101` through `xp110`.
- Controllers: random Fourier feature Thompson sampling (RFF-TS) and linear
  Thompson sampling (Linear-TS).
- Baseline: bounded mirror feedback.
- Support modes: Off, Soft, and Hard.
- Simulator: predicts the next laterality value from the five latest laterality
  values and the current feedback action.
- Seeds: `42`, `0`, and `1`.
- Evaluation: leave one subject out, with two training episodes on each of the
  nine non-held-out simulators and one held-out simulated evaluation episode.
- Inference: average seeds within subject, then bootstrap the 10 subjects.

MLP-TS passed its functional checks. The final V3 comparison focused on RFF-TS
and Linear-TS. [MLP audit](reproducibility/audits/mlp/)

## Key Findings

In final-rerun-v3, RFF-TS mean-laterality improvement is `0.1489` under Off,
`0.1093` under Soft, and `0.0125` under Hard support. Linear-TS is `0.1308`
under Off/Soft and `0.1079` under Hard.

The GP simulators predict one step ahead more accurately than they track
79-step trajectories. In the `xp101`, seed `42` audit, Linear-TS received Soft
rewards and updated its posterior online. Its selected actions stayed the same
because its score is affine in the action and typically favors a grid endpoint.

The final V3 adaptation package covers online and frozen evaluation for both
methods under Soft support. RFF-TS online-minus-frozen mean laterality is
`0.0266`; Linear-TS trajectories are unchanged despite posterior updates.

## Repository Map

| Path | Status | Purpose |
| --- | --- | --- |
| `final_rerun_v3.py` | Current | Final V3 controller runner |
| `adaptation_rerun_v3.py` | Current | Final V3 frozen-versus-online runner |
| `aggregate_results_v3.py` | Current | V3 aggregation and subject-influence analysis |
| `validate_simulators.py --config ...` | Current | V3 simulator-validation command |
| `configs/final_rerun_v3.json` | Frozen | V3 experiment configuration |
| `metrics_v3.py` | Current | Block-aware downward-variation metric |
| `data/xp1_scores/` | Input data | Ten CC0 XP1 score derivatives used by preprocessing |
| `artifacts/` | Frozen inputs | Exact vectors, targets, and saved GP simulators used by V3 |
| `final_experiment_v2.py` | Compatibility | Previous V2 runner and shared implementation used by V3 |
| `simulation_core.py` | Shared | Simulator loading, rewards, metrics, and legacy helpers |
| `simulation_core_v2.py` | Shared | Reproducible schedules, rollout, and RNG controls used by V3 |
| `rff_bandit.py`, `baseline_bandits.py` | Shared | Controller implementations |
| `support_constraints.py` | Shared | Support diagnostics, penalties, and filtering |
| `legacy/` | Historical | Earlier scripts |

V3 reuses some code from the V2 modules. The runbook points to the current entry
points.

## Environment

The final controller manifests record Python 3.12.13 on 64-bit Windows and
scikit-learn 1.7.0. Create an isolated environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install `requirements-legacy.txt` only for historical preprocessing or tuning
scripts.

## Bundled Inputs

The repository includes the exact inputs needed for the final experiments:

- `data/xp1_scores/`: the ten CC0 XP1 `task-eegNF` MATLAB score files used by
  the feature builder.
- `artifacts/task_feature_vectors_lagged_FIXED/`: the exact vectors and targets
  referenced by the V3 manifests.
- `artifacts/gp_patient_simulators_full/`: the ten saved GP simulators used by
  the completed V3 runs.

Use the repository-local paths directly:

```powershell
$simulators = (Resolve-Path ".\artifacts\gp_patient_simulators_full").Path
$vectors = (Resolve-Path ".\artifacts\task_feature_vectors_lagged_FIXED").Path
```

The full EEG/fMRI archive is on OpenNeuro (`ds002336`, snapshot `2.0.2`). See
the [dataset guide](docs/DATASET.md) for file names and vector generation.

## Quick Checks

Verify the bundled inputs, compile the code, and run the tests:

```powershell
python scripts\verify_bundled_inputs.py
python -m compileall .
python test_experiment_v2.py
python test_baselines.py
python test_final_rerun_v3.py
```

## Running V3

The [runbook](docs/FINAL_RERUN_RUNBOOK.md) covers quick runs, full experiments,
and results processing. Print its PowerShell commands with:

```powershell
python scripts\print_final_rerun_commands.py
```

## Results and Reproducibility

The [V3 package](reproducibility/final_rerun_v3/) contains the detailed results
and summary tables. Full evaluation traces are generated locally under
`results/`. The [results guide](docs/RESULTS_PROVENANCE.md) explains where the
tables come from and how they were checked.

V3 uses a block-aware downward-variation metric that excludes resets between
blocks. Earlier results and metric definitions are available in the
[historical results map](docs/historical/HISTORICAL_RESULTS_MAP.md). See the
[documentation index](docs/README.md) for the full specification and audits.

## Citation and License

The code is available under the [MIT License](LICENSE). The bundled XP1 score
files retain their [CC0 1.0 terms](data/xp1_scores/LICENSE.md). For the XP1 source
citation, see the [dataset guide](docs/DATASET.md).
