# Local Results

Final-rerun-v3 outputs are written to new versioned directories. Existing V2
outputs are preserved unchanged for provenance and comparison.

Generated outputs are ignored by Git and grouped locally by evidence status:

- `main/`: completed previous V2 packages and full supporting audits.
- `requires_rerun/`: historical source packages with known omissions.
- `smoke/`: quick, partial, or synthetic checks; never reportable results.
- `deprecated/`: superseded outputs retained for provenance.
- `provenance_checks/`: non-destructive aggregate regenerations and comparisons.

## Main Packages

- `final_rff_v2`: 10 subjects, 3 seeds, 3 support modes, RFF-TS and mirror.
- `final_linear_v2`: corresponding Linear-TS and mirror package.
- `simulator_validation_v2_2`: previous 704/79 validation, retained for
  comparison with the V3 reset-aware rollout.
- `linear_trace_audit_v1`: full targeted Linear trace.
- `mlp_baseline_audit_full`: reviewed MLP functional audit; MLP is excluded
  from the final reported controller comparison.

These are previous V2/supporting packages. Their preliminary tuned parameters
and legacy flattened downward-volatility values remain historical evidence.

## Final Rerun V3

Completed corrected outputs are isolated below `final_rerun_v3/`:

- `rff_ts/`
- `linear_ts/`
- `adaptation/`
- `simulator_validation_reset_aware_v2/`
- `aggregation/`
- `audits/`
- `quick_repro_a/`
- `quick_repro_b/`
- `logs/`

V3 runners reject historical paths and nonempty incompatible package
directories. There is no generic overwrite mode.

The earlier local `final_rerun_v3/simulator_validation/` package is preserved
as non-reset-aware evidence. It is superseded for recursive-rollout reporting
by `simulator_validation_reset_aware_v2/`; one-step metrics are unchanged.

## Historical Adaptation Source

`requires_rerun/adaptation_ablation_v2` is the unchanged local source for the
curated adaptation evidence. Its detailed rows independently reproduce all
manuscript-reported adaptation outcomes for 10 subjects, both methods, and three
seeds. Compact copies are promoted under `reproducibility/adaptation/`.

The source predates final-laterality fields and its final-laterality summaries
have zero valid subjects. Final laterality was not reported in the manuscript
adaptation table, so the package is complete for reported outcomes with a caveat
for that unreported terminal metric.

## Deprecated Packages

`deprecated/simulator_validation_v2_final` used a 72-step recursive rollout and
is superseded by the 79-step validation. `deprecated/final_experiment_20260528_135138`
is the earlier MLP-inclusive controller run.

Only compact reviewed evidence belongs under `reproducibility/`. Do not commit
raw data, model files, full traces, duplicated schedules, or smoke outputs.
