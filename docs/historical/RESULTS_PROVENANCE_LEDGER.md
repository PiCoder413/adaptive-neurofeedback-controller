# Detailed Results Provenance Ledger

This preserved ledger records the V2 release audit and the transition to V3.
Use `docs/RESULTS_PROVENANCE.md` for the concise current release chain.

Final-rerun-v3 outputs are written to new versioned directories. Existing V2
outputs are preserved unchanged for provenance and comparison. The source
branch/commit baseline, hashes, previous precise parameters, and package roles
are frozen in `docs/historical/HISTORICAL_RESULTS_MAP.md`.

## Status Definitions

- **Authoritative**: a complete source-to-table chain is demonstrated for the
  repository release.
- **Historical**: preserved evidence from an earlier or incomplete workflow.
- **Blocked**: a required source artifact or configuration is missing.

## Controller Source Chain

### RFF-TS

```text
results/main/final_rff_v2/detailed_results.csv
  -> aggregate_results_v2.py
  -> reproducibility/controllers/rff_ts/paper_tables.csv
```

- Run timestamp: 2026-07-11 00:00:07.
- Rows: 180, including mirror; 90 RFF rows and 90 mirror rows.
- Coverage: subjects `xp101`-`xp110`, seeds `42/0/1`, Off/Soft/Hard, online
  evaluation, bounded mirror.
- Source raw SHA-256:
  `39663C0947812BEA88D639B0D9C7181B62C15C5C5EC3B2772892A2FF4777B6C9`.
- Curated file is semantically identical with normalized line endings.
- Status: authoritative for the repository tables.

### Linear-TS

```text
results/main/final_linear_v2/detailed_results.csv
  -> aggregate_results_v2.py
  -> reproducibility/controllers/linear_ts/paper_tables.csv
```

- Run timestamp: 2026-07-11 08:43:15.
- Rows: 180, including mirror; 90 Linear rows and 90 mirror rows.
- Coverage: subjects `xp101`-`xp110`, seeds `42/0/1`, Off/Soft/Hard, online
  evaluation, bounded mirror.
- Source raw SHA-256:
  `AC92B2F0E8AAE8751D69D4BB4BBC6C993E0FACD1E8B18DDE7DB0C760295E7135`.
- Curated file is semantically identical with normalized line endings.
- Status: authoritative for the repository tables.

## Aggregation Configuration

`aggregate_results_v2.py` performs these operations:

1. Exclude rows whose method is `mirror`.
2. Group rows by subject, method, support mode, evaluation-update mode, and
   mirror mode.
3. Remove nonfinite values separately for each metric.
4. Average the three seed values within each subject and condition.
5. Summarize the 10 subject means.
6. Draw 10,000 bootstrap samples of 10 subjects with replacement using
   `numpy.random.default_rng(20260731)`.
7. Report the linear 2.5 and 97.5 percentiles of bootstrap means.

Command for each curated folder:

```powershell
python -m legacy.aggregate_results_v2 `
  --results-dir <controller-folder> `
  --bootstrap-resamples 10000 `
  --bootstrap-seed 20260731
```

On 2026-07-22, non-destructive regenerations were written under
`results/provenance_checks/`. Both regenerated `paper_tables.csv` files matched
the committed tables exactly after newline normalization.

## Manuscript Confidence-Interval Conflict

The manuscript-side file and aggregation manifest were not found in the
repository or the surrounding local research directory. Values supplied for
the audit are therefore clues, not an authoritative artifact.

| Condition | Manuscript approximate CI | Repository/regenerated CI |
| --- | --- | --- |
| RFF Off mean laterality improvement | [0.027, 0.314] | [0.025816, 0.315052] |
| RFF Soft mean laterality improvement | [0.022, 0.270] | [0.020160, 0.272755] |
| Linear Off mean laterality improvement | [-0.010, 0.293] | [-0.010640, 0.285348] |
| Linear Soft mean laterality improvement | [-0.010, 0.293] | [-0.010640, 0.285348] |

The means agree with the current detailed packages. A sensitivity check using
the same subject means found that 10,000 resamples with bootstrap seed `0`
produce Linear `[-0.010641, 0.293361]`, which closely reproduces the manuscript
Linear interval. The same seed produces RFF Off `[0.028683, 0.315837]` and RFF
Soft `[0.021615, 0.273555]`, which do not reproduce all quoted RFF bounds. Seeds
`1`, `42`, and `20260731`, and 1,000 versus 10,000 resamples, were also checked;
no inspected single configuration established the complete manuscript chain.

Resolution: **unresolved**. The repository tables have a demonstrated chain;
the manuscript values must not be changed until its source detailed CSV and
bootstrap configuration are located or a mentor designates the intended table.

## Adaptation

Searched paths included the full repository and the surrounding local research
directory. The only non-smoke full package found was:

```text
results/requires_rerun/adaptation_ablation_v2/
```

It contains 60 detailed rows: 10 subjects x 3 seeds x 2 methods, Soft support,
and frozen/online comparisons. Every reported seed effect was independently
recomputed from the frozen and online columns, then averaged within subject.
The resulting subject rows and 10,000-resample summaries matched the stored
files with zero numerical error.

| Method | Outcome | Recomputed mean | Recomputed 95% CI |
| --- | --- | ---: | ---: |
| RFF-TS | Mean laterality | 0.00613649 | [0.00031469, 0.01328353] |
| RFF-TS | Slope | -0.00137978 | [-0.00603502, 0.00193574] |
| RFF-TS | Downward volatility | -0.44992823 | [-1.43714214, 0.08075560] |
| Linear-TS | All three reported outcomes | 0 | [0, 0] |

Authoritative compact folder for the reported adaptation outcomes:

```text
reproducibility/adaptation/
```

Status: **complete with caveat**. Final laterality is absent and its retained
summary rows report zero subjects, but final laterality was not reported in the
manuscript adaptation table. The package is complete for mean laterality,
slope, and downward volatility, and incomplete for that unreported terminal
metric. The original local folder is preserved unchanged.

## Historical V2 Simulator Validation

Authoritative folder:

```text
reproducibility/simulator_validation/
```

Source local folder: `results/main/simulator_validation_v2_2/`, created
2026-07-15. The manifest records 10 subjects, 783 finite transitions per
subject, 704 training rows, rollout start 704, and horizon 79. Aggregate rollout
metrics are MAE `0.271262`, RMSE `0.323494`, trajectory correlation `0.091528`,
absolute bias `0.156976`, predicted SD `0.079638`, and true SD `0.258458`.

Historical folder `results/deprecated/simulator_validation_v2_final/` used a
72-step rollout after incorrectly advancing the held-out start to row 711. It is
preserved and superseded.

The later local V3 package `results/final_rerun_v3/simulator_validation/`
started at 704 and evaluated 79 rows, but recursively carried its lag state
across the real block reset at filtered index 711. It remains preserved as
non-reset-aware evidence and is not authoritative for recursive metrics.

## Linear Audit

Authoritative compact folder:

```text
reproducibility/audits/linear_trace/
```

Source local folder: `results/main/linear_trace_audit_v1/`, created 2026-07-20.
The full local traces are intentionally uncommitted. The summary records reward,
posterior, and frozen/online divergence at step 0; action divergence never; 790
evaluation steps; and all assertions passed.

## MLP Audit

`reproducibility/audits/mlp/` preserves the functional audit. Its historical
`PASS_MAIN` label means the predefined implementation checks passed; it does not
override the later release decision to exclude MLP from the final reported
controller comparison.

## Historical Controller Results

`results/deprecated/final_experiment_20260528_135138/` is a 360-row predecessor
covering RFF, Linear, MLP, mirror, three seeds, and three support modes. It was
created 2026-05-28 and later received a mirror-diagnostics patch. It predates the
separate V2 RFF/Linear packages and is not used for current repository tables.
Its SHA-256 is
`6C22CFDC5A31E9B844BB7BFC39AB6ADDB07CEBEB05A91BA04F3628D8A3C0C41D`.

Historical LaTeX result drafts derived from that predecessor are retained under
`reproducibility/historical_results/pre_v2_tables/` and explicitly excluded
from current evidence.

## Final Rerun V3

Final-rerun-v3 completed under config SHA-256
`bfa42e43cb3553503b564a65bbc6e2e6c0b153f549b0c2bd358447c79908ba96`.
The full local source packages are:

```text
results/final_rerun_v3/rff_ts/
results/final_rerun_v3/linear_ts/
results/final_rerun_v3/adaptation/
results/final_rerun_v3/aggregation/
results/final_rerun_v3/audits/consistency/
results/final_rerun_v3/simulator_validation_reset_aware_v2/
```

RFF-TS and Linear-TS each contain 180 completed detailed rows and 142,200
evaluation-trace rows. The consistency audit reproduces saved metrics within
`1e-12`, verifies paired schedules and mirror equality, and rejects legacy
metric columns. Adaptation contains 60 detailed rows covering both methods,
three seeds, and Soft frozen/online evaluation.

The authoritative reset-aware simulator package was generated from commit
`9c150001a137083403f4935965f8c772d399c0b8`. Every subject has 704 training
rows, 79 held-out rows, rollout start 704, horizon 79, and one restored block
reset at index 711. Aggregate recursive metrics are MAE `0.273128`, RMSE
`0.325558`, correlation `0.170193`, absolute bias `0.163829`, predicted SD
`0.092718`, and true SD `0.258458`.

Compact public evidence is generated under `reproducibility/final_rerun_v3/`.
Full traces, schedules, raw arrays, and simulator models remain local. Previous
V2 packages and values are preserved unchanged as historical evidence.
