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

MLP-TS was audited for functional adequacy but excluded from the final reported
controller comparison. Its audit remains available as provenance.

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
| `final_experiment_v2.py` | Authoritative | Checkpointable V2 LOOCV runner |
| `final_rerun_v3.py` | Authoritative | Isolated v3 path selected by the frozen config |
| `metrics_v3.py` | Authoritative | Block-aware downward-variation metric |
| `configs/final_rerun_v3.json` | Frozen | V3 controller, support, evaluation, and aggregation configuration |
| `aggregate_results_v3.py` | Authoritative | V3 subject-level aggregation and bootstrap intervals |
| `simulation_core.py` | Authoritative dependency | GP loading and shared simulator helpers |
| `simulation_core_v2.py` | Authoritative | V2 schedules, rollout, and RNG control |
| `rff_bandit.py` | Authoritative | RFF Thompson Sampling |
| `baseline_bandits.py` | Authoritative | Linear-TS and audited MLP-TS implementations |
| `support_constraints.py` | Authoritative | Support diagnostics, penalties, and filtering |
| `validate_simulators.py` | Validation | Matched one-step and corrected recursive-rollout audit |
| `adaptation_ablation.py` | Supporting | Frozen-versus-online ablation runner |
| `linear_trace_audit.py` | Audit | Targeted Linear-TS mechanism trace |
| `mlp_baseline_audit.py` | Audit | MLP functional-adequacy audit |
| `get_vectors_lagged.py` | Preprocessing | Historical feature-vector construction |
| `legacy/` | Historical | Superseded scripts retained for provenance |

## Evidence Map

- Final V3 compact package: `reproducibility/final_rerun_v3/`
- RFF-TS: `reproducibility/controllers/rff_ts/`
- Linear-TS: `reproducibility/controllers/linear_ts/`
- Corrected simulator validation: `reproducibility/simulator_validation/`
- Adaptation ablation: `reproducibility/adaptation/`
- Linear trace audit: `reproducibility/audits/linear_trace/`
- MLP audit: `reproducibility/audits/mlp/`
- Historical V2 map: `docs/HISTORICAL_RESULTS_MAP.md`
- Frozen v3 specification and commands: `docs/FINAL_RERUN_SPEC.md` and
  `docs/FINAL_RERUN_RUNBOOK.md`
- Detailed provenance and open numerical conflicts:
  `docs/RESULTS_PROVENANCE.md`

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

## External Artifacts

Raw EEG data, lagged vectors, and trained GP models are not redistributed.
Supply their locations through CLI options:

```powershell
$simulators = "C:\path\to\gp_simulators"
$vectors = "C:\path\to\lagged_feature_vectors"
```

Expected vector names are `<subject>_X_vectors.npy`,
`<subject>_y_targets.npy`, and optionally
`<subject>_rest_seed_windows.npy`. Expected simulator names are
`gp_simulator_<subject>_rational_quadratic.joblib`.

## Synthetic Checks

These commands do not require research data or run full LOOCV:

```powershell
python -m compileall .
python test_experiment_v2.py
python test_baselines.py
```

## Quick Experiment

Quick mode uses two subjects and the seeds frozen in the selected configuration:

```powershell
python final_experiment_v2.py `
  --quick `
  --simulator-dir $simulators `
  --training-vector-dir $vectors `
  --results-dir results\smoke\final_experiment_v2_quick
```

## Full Reproduction

Full runs are expensive. Use new output folders so existing evidence is never
overwritten.

The commands in this section reproduce the previous V2 configuration. Use
`docs/FINAL_RERUN_RUNBOOK.md` for the corrected final-rerun-v3; its outputs are
isolated below `results/final_rerun_v3/`.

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

Aggregate a completed package with the repository's documented configuration:

```powershell
python aggregate_results_v2.py `
  --results-dir results\main\final_rff_v2_reproduction `
  --bootstrap-resamples 10000 `
  --bootstrap-seed 20260731
```

## Validation And Audits

```powershell
python validate_simulators.py `
  --simulator-dir $simulators `
  --training-vector-dir $vectors `
  --output-dir results\main\simulator_validation_reproduction
```

```powershell
python adaptation_ablation.py `
  --simulator-dir $simulators `
  --training-vector-dir $vectors `
  --results-dir results\main\adaptation_ablation_reproduction
```

The command above is for independent reproduction; the final V3 adaptation run
is complete and preserved in the compact V3 package.

```powershell
python linear_trace_audit.py `
  --simulator-dir $simulators `
  --training-vector-dir $vectors `
  --output-dir results\main\linear_trace_audit_reproduction
```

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
- Raw data and trained GP models are external to the repository.

## Citation And License

Formal citation metadata and a software license require mentor or institutional
confirmation. Until a license is selected, the repository grants no general
reuse license. See `docs/RELEASE_METADATA_CHECKLIST.md`.
