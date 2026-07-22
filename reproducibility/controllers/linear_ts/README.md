# Linear-TS Controller Evidence

Status: authoritative repository package for the final Linear-TS comparison.

- Local source run: `results/main/final_linear_v2/`
- Source detailed rows: 180, including matched mirror rows
- Coverage: 10 subjects, seeds `42/0/1`, Off/Soft/Hard, online evaluation,
  bounded mirror
- Local raw detailed CSV SHA-256:
  `AC92B2F0E8AAE8751D69D4BB4BBC6C993E0FACD1E8B18DDE7DB0C760295E7135`
- Curated detailed CSV SHA-256:
  `489E206A1D2629A048D7A23199BFD4957042ED8829F6AF91827B9B506431285F`

The two detailed files are semantically identical; the hash difference is from
CRLF-to-LF normalization during curation.

Aggregation command:

```powershell
python aggregate_results_v2.py `
  --results-dir reproducibility\controllers\linear_ts `
  --bootstrap-resamples 10000 `
  --bootstrap-seed 20260731
```

The aggregator excludes mirror rows, removes nonfinite metric values, averages
seeds within subject and condition, and then bootstraps the 10 subject means.
Intervals use NumPy's linear 2.5/97.5 percentile method. The generated tables
were independently regenerated in
`results/provenance_checks/linear_current_default` and matched
`paper_tables.csv` exactly after newline normalization.

See `aggregation_manifest.json` and `docs/RESULTS_PROVENANCE.md` for the open
manuscript confidence-interval mismatch.
