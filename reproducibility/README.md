# Reproducibility Bundle

This directory contains compact, reviewed evidence suitable for version
control. Source run directories remain in the ignored local `results/` tree.

Final-rerun-v3 outputs are written to new versioned directories. Existing V2
outputs are preserved unchanged for provenance and comparison.

## Version Map

| Path | Status | Contents |
| --- | --- | --- |
| `final_rerun_v3/` | Current | Compact completed V3 controller, adaptation, aggregation, audit, and reset-aware simulator evidence |
| `controllers/` | Historical V2 | Previous RFF-TS and Linear-TS controller packages |
| `adaptation/` | Historical V2 | Previous manuscript-era frozen-versus-online package |
| `simulator_validation/` | Supporting V2 audit | Previous matched one-step and 79-transition rollout package |
| `audits/` | Supporting audits | Targeted Linear trace and excluded-MLP functional evidence |
| `historical_results/pre_v2_tables/` | Pre-V2 | Earlier manuscript table drafts |
| `historical_v2/` | Index | Compact map to preserved V2 evidence and hashes |

Full V3 evaluation traces and environment schedules remain local and are
intentionally excluded from version control.

## Not Included

- Full raw EEG/fMRI acquisition files. The ten score derivatives and exact V3
  vectors/models are distributed separately under `data/` and `artifacts/`.
- Full posterior traces and duplicated schedules.
- Smoke or deprecated result packages.

V3 controller tables average the three seeds within each subject and then
bootstrap 10 subjects with 10,000 resamples, seed `20260731`, and NumPy's linear
percentile method. See `docs/RESULTS_PROVENANCE.md` for the current chain and
`docs/historical/` for previous configurations and investigations.

Machine-specific paths are redacted in curated manifests. Supply external paths
through the active scripts' CLI arguments.

The V3 compact evidence was created non-destructively by
`scripts/package_reproducibility_v3.py`; it does not overwrite the V2 bundle.
