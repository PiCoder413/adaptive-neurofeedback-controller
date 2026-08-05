# Adaptation Ablation Evidence

Status: preserved V2 package, complete with caveat for the outcomes reported in
the manuscript. The current V3 adaptation package is under
`reproducibility/final_rerun_v3/adaptation/`.

## Scope

- Local source: `results/requires_rerun/adaptation_ablation_v2/`
- Detailed source rows: 60
- Subjects: `xp101` through `xp110`
- Seeds: `42`, `0`, and `1`
- Methods: RFF-TS and Linear-TS
- Support mode: Soft
- Comparison: online minus frozen evaluation from matched trained-controller
  copies and environment schedules
- Detailed source SHA-256:
  `084F8E2940D579AE1E9CA814D5DF549CD32CC497F6C51BA467BD9449021D8BC5`

The compact files in this folder are content-equivalent copies of the source
manifest, subject-level results, and summary tables; fields and numerical values
are unchanged. Git may normalize line endings. The large schedules and
completion checkpoint are intentionally excluded.

## Independent Recomputation

For every detailed seed row and each reported outcome, the effect was
recomputed directly as `online - frozen`. The three seed effects were then
averaged within subject and method. Group summaries and 10,000 subject-bootstrap
resamples with seed `20260731` were recomputed from those subject means.

All seed effects, subject means, and stored summary values matched with zero
numerical error.

| Method | Outcome | Mean online-minus-frozen | 95% bootstrap CI | Positive subjects |
| --- | --- | ---: | ---: | ---: |
| RFF-TS | Mean laterality | 0.00613649 | [0.00031469, 0.01328353] | 8/10 |
| RFF-TS | Slope | -0.00137978 | [-0.00603502, 0.00193574] | 8/10 |
| RFF-TS | Downward volatility | -0.44992823 | [-1.43714214, 0.08075560] | 6/10 |
| Linear-TS | Mean laterality | 0 | [0, 0] | 0/10 |
| Linear-TS | Slope | 0 | [0, 0] | 0/10 |
| Linear-TS | Downward volatility | 0 | [0, 0] | 0/10 |

## Caveat

Final laterality is absent from the detailed source, and its retained summary
rows therefore contain no valid subjects. Final laterality was not reported in
the manuscript adaptation table. The package is complete for the reported mean
laterality, slope, and downward-volatility outcomes, but incomplete for that
unreported terminal metric. No final-laterality value or missing manifest
metadata has been invented.

These are simulation-based adaptation results, not clinical evidence.
