# Results Provenance

## Current Release

Final-rerun-v3 is the current release. Its frozen configuration is
`configs/final_rerun_v3.json`, and its compact checked-in evidence is under
`reproducibility/final_rerun_v3/`. Full local traces remain under the ignored
`results/final_rerun_v3/` directory.

The V3 packages contain:

- 180 completed RFF-TS rows and 142,200 evaluation-trace rows.
- 180 completed Linear-TS rows and 142,200 evaluation-trace rows.
- 60 adaptation rows covering both methods, three seeds, and Soft
  frozen/online evaluation.
- Controller and adaptation subject-level aggregations.
- A consistency audit covering combinations, trace recomputation, paired
  schedules, mirror equality, and metric schemas.
- Reset-aware simulator validation for all 10 subjects.

The V3 configuration SHA-256 is
`bfa42e43cb3553503b564a65bbc6e2e6c0b153f549b0c2bd358447c79908ba96`.
Individual package manifests record the Git commit, run ID, timestamps, source
hashes, environment, configuration, completed combinations, and exact command.

## Aggregation

Seeds are averaged within subject before inference. The subject is the
bootstrap unit; summaries use 10,000 resamples, seed `20260731`, and NumPy's
linear percentile method. V3 aggregation also reports medians, positive-subject
counts, and leave-one-subject-out influence results.

The consistency audit reproduced controller metrics from saved traces within
`1e-12` and verified paired environment schedules and mirror equality across
the separately executed controller packages.

## Simulator Validation

The current reset-aware package is
`reproducibility/final_rerun_v3/simulator_validation_reset_aware_v2/`. Every
subject uses 704 chronological training rows and all 79 held-out transitions,
with the recorded block reset at filtered index 711 restored during recursive
rollout.

The final `_v2` suffix versions the reset-aware validator correction; it does
not identify the package as a controller V2 result.

Aggregate recursive metrics are MAE `0.273128`, RMSE `0.325558`, correlation
`0.170193`, absolute bias `0.163829`, predicted SD `0.092718`, and true SD
`0.258458`. One-step metrics are unchanged by the rollout reset correction.

## Previous Evidence

Previous V2 controller, adaptation, validation, and audit packages remain
unchanged. They used preliminary tuned controller parameters and the legacy
flattened downward-volatility metric. They remain valid historical evidence for
their recorded outcomes but are not the current V3 reporting package.

The complete V2 artifact map and baseline hashes are in
`docs/historical/HISTORICAL_RESULTS_MAP.md`. The detailed source-chain audit,
including the unresolved manuscript-era confidence-interval mismatch, is in
`docs/historical/RESULTS_PROVENANCE_LEDGER.md`.

The ten XP1 score derivatives, exact generated vectors, and saved GP simulator
models used by V3 are distributed under `data/` and `artifacts/`. Full raw
EEG/fMRI acquisition files remain available from OpenNeuro and are not
duplicated. See `DATASET.md` for paths, hashes, and provenance.
