# Result Status

## Main

- `final_rff_v2`: full RFF-TS run, 10 subjects, 3 seeds, 3 support modes.
- `final_linear_v2`: full Linear-TS run, 10 subjects, 3 seeds, 3 support modes.
- `simulator_validation_v2_2`: corrected 704/79 chronological validation.
- `mlp_baseline_audit_full`: full MLP viability audit.
- `linear_trace_audit_v1`: targeted Linear-TS reward and posterior trace audit.

## Requires Rerun

- `adaptation_ablation_v2`: completed before final-laterality fields were added.
  Do not use it as the final adaptation artifact.

## Deprecated

- `final_experiment_20260528_135138`: predecessor experiment output.
- `simulator_validation_v2_final`: superseded 72-step rollout validation.

Smoke folders verify wiring or runtime behavior only and are not evidence for
reported conclusions.
