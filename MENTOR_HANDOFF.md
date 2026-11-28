# Mentor Handoff

## Status

Final-rerun-v3 is complete and verified. The release includes full RFF-TS and
Linear-TS controller runs, frozen-versus-online adaptation, reset-aware
simulator validation, subject-level aggregation and influence analysis, and a
trace-level consistency audit. No MLP result is included in the final
comparison, and no saved GP simulator was retrained.

Full traces remain in ignored local result folders. Compact reviewed evidence
is checked in under `reproducibility/final_rerun_v3/`. Previous V2 packages are
preserved unchanged and mapped in
`docs/historical/HISTORICAL_RESULTS_MAP.md`.

The ten CC0 XP1 score derivatives and the exact vectors and saved GP simulator
packages used by V3 are included under `data/` and `artifacts/`. The full raw
EEG/fMRI BIDS archive remains on OpenNeuro as `ds002336`, snapshot `2.0.2`.

## Verification

- RFF-TS: 10 subjects, three seeds, Off/Soft/Hard, 180 completed rows.
- Linear-TS: 10 subjects, three seeds, Off/Soft/Hard, 180 completed rows.
- Adaptation: both methods, three seeds, Soft frozen/online, 60 rows.
- Controller traces: 142,200 rows per method.
- Simulator validation: 704/79 split, all 79 held-out transitions, reset at
  filtered index 711 honored for every subject.
- Aggregation: seeds averaged within subject before 10,000 subject bootstraps.
- Consistency audit: passed exact trace recomputation within `1e-12`, paired
  schedules, mirror equality, and metric-schema checks.
- Tests: compileall, 18 experiment tests, baseline smoke checks, and 17 V3
  tests pass under Python 3.12.13.

## Interpretation

RFF-TS shows the clearest Soft-support target-state result and nonzero online
adaptation. Hard support nearly eliminates local action-support violations but
reduces RFF performance. Linear-TS posterior updates are active, but its affine
action score often preserves endpoint actions. Saved-GP one-step prediction is
substantially stronger than recursive fidelity.

These are simulation-based algorithmic findings. Observational simulator data
do not identify causal feedback effects, and empirical support is not a medical
or physiological safety guarantee.

## Remaining Release Decisions

- Replace the manuscript repository-link placeholder with the final URL/tag.
- Confirm citation metadata with the mentor or institution. The software uses
  the [MIT License](LICENSE).
- Update manuscript recursive simulator metrics to the reset-aware values in
  `docs/RESULTS.md`; controller and adaptation tables are unchanged.
