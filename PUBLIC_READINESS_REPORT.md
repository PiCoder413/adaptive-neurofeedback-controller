# Public Readiness Report

Audit date: 2026-07-22

No full controller experiment, adaptation experiment, or LOOCV job was run
during this audit.

Final-rerun-v3 outputs are written to new versioned directories. Existing V2
outputs are preserved unchanged for provenance and comparison. The v3 pipeline
is prospective; the numerical findings below remain V2/manuscript-era evidence.

## Checklist

| Area | Status | Evidence or remaining action |
| --- | --- | --- |
| README consistency | Complete | Final methods, scope, commands, evidence map, and limitations are aligned. |
| Result provenance | Complete with caveat | Repository controller tables have a demonstrated chain; manuscript-side CIs do not. |
| Numerical agreement | Blocked | Several manuscript bootstrap bounds differ from regenerated repository tables. |
| Adaptation provenance | Complete with caveat | All reported outcomes recompute exactly; unreported final laterality is absent. |
| Simulator-validation provenance | Complete | Corrected 704/79 split and 79-step rollout are curated. |
| Linear audit | Complete | Compact audit summary and manifest are curated; full traces remain local. |
| MLP status | Complete | Audited and retained, but excluded from final reported comparison. |
| Dataset documentation | Complete | Implemented condition, variables, transition construction, filtering, split, files, and limits are documented. |
| Path portability | Complete | Active runners and Linear audit accept CLI path overrides; historical defaults remain. |
| Dependencies | Complete | Active and legacy-only dependencies are separated. |
| Tests | Complete | Compileall, 18 V2 tests, and baseline smoke checks pass. |
| CI | Complete | Windows Python 3.12 workflow installs active requirements and runs compileall plus both test scripts. |
| License | Mentor decision required | No license selected and no reuse terms invented. |
| Citation metadata | Mentor decision required | No author or affiliation metadata invented. |
| Institutional ownership | Mentor decision required | Confirm school, mentor, and ownership requirements. |
| Manuscript consistency | Complete with caveat | Reported adaptation outcomes reproduce; controller bootstrap-CI differences remain documented. |
| Release tag/version | Mentor decision required | Select after provenance blockers are reviewed. |

## Adaptation Search Record

The repository and its surrounding local research directory were searched for
adaptation, frozen, online, summary, detailed-results, and manifest names. The
following candidate files were inspected:

```text
results/requires_rerun/adaptation_ablation_v2/adaptation_detailed_results.csv
results/requires_rerun/adaptation_ablation_v2/subject_level_results.csv
results/requires_rerun/adaptation_ablation_v2/differential_adaptation.csv
results/requires_rerun/adaptation_ablation_v2/summary_subject_level.csv
results/requires_rerun/adaptation_ablation_v2/summary_subject_level.json
results/requires_rerun/adaptation_ablation_v2/seed_level_variability.csv
results/requires_rerun/adaptation_ablation_v2/manifest.json
results/requires_rerun/adaptation_ablation_v2/completed_combinations.json
results/requires_rerun/adaptation_ablation_v2/environment_schedules.json
results/smoke/adaptation_ablation_quick_20260711_01/*
```

The full candidate has 10 subjects, both methods, all three seeds, and Soft
frozen/online comparisons. Each seed-level effect was independently recomputed
as `online - frozen`; subject means and all stored summaries for mean
laterality, slope, and downward volatility matched with zero numerical error.
Compact evidence is curated under `reproducibility/adaptation/`.

Final laterality is absent and its retained summary rows have `n_subjects = 0`.
It was not reported in the manuscript adaptation table. Adaptation provenance
is therefore complete with caveat for reported outcomes and incomplete only for
that unreported terminal metric.

## Numerical Conflicts

| Condition | Manuscript approximate CI | Repository and regenerated CI | Status |
| --- | --- | --- | --- |
| RFF Off mean laterality | [0.027, 0.314] | [0.025816, 0.315052] | Unresolved |
| RFF Soft mean laterality | [0.022, 0.270] | [0.020160, 0.272755] | Unresolved |
| Linear Off mean laterality | [-0.010, 0.293] | [-0.010640, 0.285348] | Unresolved |
| Linear Soft mean laterality | [-0.010, 0.293] | [-0.010640, 0.285348] | Unresolved |

The repository/regenerated values come from the two final 180-row detailed
packages through `aggregate_results_v2.py`, with seed averaging within subject,
10,000 subject resamples, seed `20260731`, finite-value filtering, and linear
percentiles. Bootstrap seed `0` closely reproduces the Linear manuscript bound
but does not reproduce every quoted RFF bound. No source artifact establishes a
single manuscript configuration.

## Preserved Historical Evidence

- `results/deprecated/final_experiment_20260528_135138/`
- `results/deprecated/simulator_validation_v2_final/`
- `results/requires_rerun/adaptation_ablation_v2/`
- `reproducibility/historical_results/pre_v2_tables/`
- Smoke outputs under `results/smoke/`

Nothing above was overwritten or deleted.

`docs/HISTORICAL_RESULTS_MAP.md` records package hashes, previous precise
preliminary tuned parameters, the legacy flattened downward-volatility
definition, and intended v3 supersession status without moving these artifacts.

## Readiness Scores

- Mentor readiness: **9.0/10**. The repository is organized, tested, and candid
  about its scientific and provenance limits.
- Broad public-release readiness: **8.0/10**. Resolve or explicitly waive the
  manuscript-CI mismatch, then select license and citation metadata before
  release.
