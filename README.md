# Adaptive Neurofeedback Controller

Research code for a simulation-based comparison of adaptive neurofeedback
controllers in learned subject-specific Gaussian-process environments. The
project evaluates whether contextual-bandit policies can improve simulated EEG
laterality relative to bounded mirror feedback while tracking support and
out-of-distribution behavior.

## Scope

This repository presents a computational methods proof of concept. It is not
a clinical system, medical device, prospective human study, or demonstration of
a causal neurofeedback treatment effect. The GP environments learn an
observational action-response relationship from temporally ordered data.

Final-rerun-v3 is complete for RFF-TS, Linear-TS, adaptation, aggregation, and
reset-aware simulator validation. Compact V3 evidence is checked in under
`reproducibility/final_rerun_v3/`; full traces remain in ignored local result
directories. Existing V2 outputs are preserved for provenance and comparison.

The one-step simulator transition is modeled as:

```text
[lat(t), lat(t-1), lat(t-2), lat(t-3), lat(t-4), NF_action(t)] -> lat(t+1)
```

## Research Question

How do RFF Thompson Sampling and Linear Thompson Sampling compare with bounded
mirror feedback under Off, Soft, and Hard empirical-support constraints in
held-out subject-specific simulations?

## Methods

- Subjects: `xp101` through `xp110`.
- Controllers: RFF-TS and Linear-TS.
- Baseline: bounded mirror feedback.
- Support modes: Off, Soft, and Hard.
- Seeds: `42`, `0`, and `1`.
- Evaluation: leave one subject out, with two training episodes on each of the
  nine non-held-out simulators and one held-out simulated evaluation episode.
- Inference: average seeds within subject, then bootstrap the 10 subjects.

MLP-TS passed functional-adequacy checks but is not included in the final V3
comparison. Final-rerun-v3 was frozen to RFF-TS and Linear-TS as a release-scope
decision; the repository does not treat MLP as broken. Its audit remains
available as supporting provenance.

## Key Findings

In final-rerun-v3, RFF-TS mean-laterality improvement is `0.1489` under Off,
`0.1093` under Soft, and `0.0125` under Hard support. Linear-TS is `0.1308`
under Off/Soft and `0.1079` under Hard. These are simulation-based algorithmic
results, not clinical findings.

The corrected simulator audit shows much stronger one-step prediction than
79-step recursive rollout fidelity. The targeted `xp101`, seed `42` Linear-TS
trace confirms that Soft rewards and online posterior updates reach the
controller, while selected actions remain identical because its score is affine
in action and usually selects a grid endpoint.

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
| `legacy/` | Historical | Superseded scripts retained for provenance |

For current experiments, use `final_rerun_v3.py` and the commands in
`docs/FINAL_RERUN_RUNBOOK.md`. Files containing `v2` in their names remain at
the repository root only when they are active compatibility dependencies or
reproduce the previous configuration; they are not competing V3 entry points.

## Evidence Map

- Documentation index: `docs/README.md`
- Final V3 compact package: `reproducibility/final_rerun_v3/`
- Previous V2 controller evidence: `reproducibility/controllers/`
- Supporting simulator and adaptation evidence: `reproducibility/simulator_validation/`
  and `reproducibility/adaptation/`
- Linear trace audit: `reproducibility/audits/linear_trace/`
- MLP audit: `reproducibility/audits/mlp/`
- Audit index: `docs/AUDITS.md`
- Historical V2 map: `docs/historical/HISTORICAL_RESULTS_MAP.md`
- Frozen v3 specification and commands: `docs/FINAL_RERUN_SPEC.md` and
  `docs/FINAL_RERUN_RUNBOOK.md`
- Results and provenance: `docs/RESULTS.md` and `docs/RESULTS_PROVENANCE.md`

The local ignored `results/` tree separates main, smoke, deprecated, incomplete,
and diagnostic outputs. It is not itself the public evidence bundle.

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

Expected vector names are `<subject>_X_vectors.npy`,
`<subject>_y_targets.npy`, and optionally
`<subject>_rest_seed_windows.npy`. Expected simulator names are
`gp_simulator_<subject>_rational_quadratic.joblib`.

The complete EEG/fMRI BIDS archive remains on OpenNeuro as `ds002336`, snapshot
`2.0.2`. It is not duplicated here because the implemented pipeline consumes
only the bundled score derivatives.

## Synthetic Checks

These commands do not require research data or run full LOOCV:

```powershell
python scripts\verify_bundled_inputs.py
python -m compileall .
python test_experiment_v2.py
python test_baselines.py
python test_final_rerun_v3.py
```

## Running V3

[`docs/FINAL_RERUN_RUNBOOK.md`](docs/FINAL_RERUN_RUNBOOK.md) is the single
ordered guide for checks, quick runs, full runs, aggregation, audits, and
packaging. Print the same PowerShell sequence with:

```powershell
python scripts\print_final_rerun_commands.py
```

Previous V2 commands and implementation details are retained under
`docs/historical/` for provenance, not as the recommended workflow.

## Results Provenance

The checked-in V3 tables regenerate exactly from saved detailed rows and traces
using 10,000 subject-bootstrap resamples, seed `20260731`, and NumPy's linear
percentile method. The consistency audit verifies metric recomputation within
`1e-12`, paired schedules, and mirror equality across controller packages.

The previous controller numbers remain historical results using preliminary
tuned hyperparameters and the legacy flattened downward-volatility metric.
Final-rerun-v3 freezes rounded parameters, uses a separately named block-aware
downward-variation metric, and exports evaluation traces. Implementation does
not change manuscript numbers.

## Limitations

- GP environments are learned from observational data and recursive rollout
  fidelity is limited.
- Support constraints measure empirical training support, not clinical safety.
- Recursive saved-GP fidelity remains limited even after honoring the held-out
  block reset.
- The Linear mechanism audit covers one representative fold and seed; it checks
  implementation behavior rather than proving that every fold has the same
  trajectory.
- Full raw EEG/fMRI acquisition files remain on OpenNeuro; the repository
  bundles only the score derivatives and exact artifacts used by this project.

## Citation And License

Formal citation metadata and a software license require mentor or institutional
confirmation. Until a license is selected, the repository grants no general
reuse license. See `docs/RELEASE_METADATA_CHECKLIST.md`.
