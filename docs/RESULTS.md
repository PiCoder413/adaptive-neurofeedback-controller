# Final Rerun V3 Results

Final-rerun-v3 is complete. Full local packages are under
`results/final_rerun_v3/`; compact evidence without evaluation traces is under
`reproducibility/final_rerun_v3/`. Historical V2 evidence remains unchanged.

## Controller Comparison

Each condition covers subjects `xp101`-`xp110`, seeds `42/0/1`, bounded mirror,
and online held-out evaluation. Values are controller-minus-mirror means after
averaging seeds within subject.

| Method | Support | Mean laterality | Downward variation | Slope | Final laterality |
| --- | --- | ---: | ---: | ---: | ---: |
| RFF-TS | Off | 0.1489 | -0.4154 | -0.00006 | 0.2267 |
| RFF-TS | Soft | 0.1093 | 0.2007 | 0.00430 | 0.2306 |
| RFF-TS | Hard | 0.0125 | -1.9753 | 0.00297 | 0.0855 |
| Linear-TS | Off | 0.1308 | -1.3472 | -0.00183 | 0.1382 |
| Linear-TS | Soft | 0.1308 | -1.3472 | -0.00183 | 0.1382 |
| Linear-TS | Hard | 0.1079 | -4.5182 | 0.00248 | 0.1975 |

Positive downward-variation improvement means less accumulated within-block
downward movement than mirror. Exact intervals, medians, positive-subject
counts, and influence analyses are in `aggregation/controllers/` in the compact
package.

## Adaptation

Under Soft support, RFF-TS online-minus-frozen mean laterality is `0.02664`,
downward-variation improvement is `1.43757`, slope improvement is `0.00907`, and
final-laterality improvement is `0.10725`. Linear-TS differences are exactly
zero because posterior changes did not change its selected actions.

## Simulator Validation

The authoritative reset-aware package uses 704 training rows and all 79
held-out rows for every subject. It restores the recorded lag context at the
task-block reset at filtered index 711.

| Recursive saved-GP metric | Mean |
| --- | ---: |
| MAE | 0.27313 |
| RMSE | 0.32556 |
| Trajectory correlation | 0.17019 |
| Absolute bias | 0.16383 |
| Predicted trajectory SD | 0.09272 |
| True trajectory SD | 0.25846 |

The saved GP's one-step MAE remains `0.06414`. The earlier non-reset-aware V3
package is preserved locally and is superseded only for recursive metrics.

## Verification

The final consistency audit passed 180 combinations and 142,200 trace rows for
each controller, exact metric recomputation within `1e-12`, paired environment
schedules, mirror equality across methods, and exclusion of block-reset gaps
from downward variation.

These are simulation-based algorithmic findings, not causal or clinical
treatment effects. See `RESULTS_PROVENANCE.md` and
`historical/HISTORICAL_RESULTS_MAP.md` for complete provenance and historical
V2 results.
