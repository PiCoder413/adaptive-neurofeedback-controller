# Local Results

Generated outputs are ignored by Git and grouped locally by evidence status:

- `main/`: completed primary run packages and full local audits.
- `requires_rerun/`: scientifically relevant but incomplete packages.
- `smoke/`: quick, partial, or synthetic checks; never reportable results.
- `deprecated/`: superseded outputs retained for provenance.
- `provenance_checks/`: non-destructive aggregate regenerations and comparisons.

## Main Packages

- `final_rff_v2`: 10 subjects, 3 seeds, 3 support modes, RFF-TS and mirror.
- `final_linear_v2`: corresponding Linear-TS and mirror package.
- `simulator_validation_v2_2`: authoritative corrected 704/79 validation.
- `linear_trace_audit_v1`: full targeted Linear trace.
- `mlp_baseline_audit_full`: reviewed MLP functional audit; MLP is excluded
  from the final reported controller comparison.

## Incomplete Adaptation Package

`requires_rerun/adaptation_ablation_v2` contains useful historical
frozen-versus-online evidence for all 10 subjects and both methods, but it
predates final-laterality fields. Its final-laterality summaries have zero valid
subjects. Preserve it; do not promote it as the corrected final artifact.

## Deprecated Packages

`deprecated/simulator_validation_v2_final` used a 72-step recursive rollout and
is superseded by the 79-step validation. `deprecated/final_experiment_20260528_135138`
is the earlier MLP-inclusive controller run.

Only compact reviewed evidence belongs under `reproducibility/`. Do not commit
raw data, model files, full traces, duplicated schedules, or smoke outputs.
