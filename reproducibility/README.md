# Reproducibility Bundle

This directory contains the compact, reviewed outputs suitable for version
control. The source run directories remain under the ignored local `results/`
tree.

## Included

- `controllers/rff_ts`: full 10-subject, 3-seed RFF-TS results, diagnostics,
  manifest, and subject-level aggregate tables.
- `controllers/linear_ts`: corresponding Linear-TS evidence.
- `simulator_validation`: corrected one-step and 79-step recursive-rollout
  validation, including the indexing-fix record.
- `audits/mlp`: full MLP baseline audit tables.
- `audits/linear_trace`: summary and manifest from the targeted xp101 trace.

## Excluded

- Raw EEG and feature vectors.
- Trained GP simulator files.
- Full posterior traces and per-step audit CSVs.
- Duplicated environment schedules and completion checkpoints.
- Smoke, deprecated, or adaptation outputs requiring a corrected rerun.

The manifests preserve execution metadata, but machine-specific path fields are
redacted to portable placeholders. Supply real locations through the documented
CLI arguments on another machine.
