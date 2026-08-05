# Historical V2 Evidence

Final-rerun-v3 outputs are written to new versioned directories. Existing V2
outputs are preserved unchanged for provenance and comparison.

The numerical artifacts are intentionally not duplicated here. Their existing
locations, roles, baseline hashes, precise preliminary tuned hyperparameters,
legacy flattened downward-volatility definition, aggregation settings, and
supersession status are recorded in
[`docs/historical/HISTORICAL_RESULTS_MAP.md`](../../docs/historical/HISTORICAL_RESULTS_MAP.md).

Primary preserved locations:

- `reproducibility/controllers/rff_ts/`
- `reproducibility/controllers/linear_ts/`
- `reproducibility/adaptation/`
- `reproducibility/simulator_validation/`
- `reproducibility/audits/linear_trace/`
- `reproducibility/audits/mlp/`
- `reproducibility/historical_results/pre_v2_tables/`
- local, ignored source packages under `results/main/`,
  `results/requires_rerun/`, and `results/deprecated/`

The previous configuration used the legacy flattened downward-volatility metric
and preliminary tuned hyperparameters. It remains historical evidence for all
recorded outcomes and audits, including unaffected mean laterality, slope,
final laterality, support/OOD behavior, simulator validation, Linear tracing,
and reproducibility comparisons.
