# RFF-TS Controller Evidence

Status: preserved V2 package for the previous RFF-TS comparison. The current
V3 package is under `reproducibility/final_rerun_v3/`.

- Local source run: `results/main/final_rff_v2/`
- Source detailed rows: 180, including matched mirror rows
- Coverage: 10 subjects, seeds `42/0/1`, Off/Soft/Hard, online evaluation,
  bounded mirror
- Local raw detailed CSV SHA-256:
  `39663C0947812BEA88D639B0D9C7181B62C15C5C5EC3B2772892A2FF4777B6C9`
- Curated detailed CSV SHA-256:
  `D1BC961056023E8BDE3609B0F8EA8F7885308F302EABC5E64DF0896E512C59C3`

The two detailed files are semantically identical; the hash difference is from
CRLF-to-LF normalization during curation.

Aggregation command:

```powershell
python aggregate_results_v2.py `
  --results-dir reproducibility\controllers\rff_ts `
  --bootstrap-resamples 10000 `
  --bootstrap-seed 20260731
```

The aggregator excludes mirror rows, removes nonfinite metric values, averages
seeds within subject and condition, and then bootstraps the 10 subject means.
Intervals use NumPy's linear 2.5/97.5 percentile method. The generated tables
were independently regenerated in `results/provenance_checks/rff_current_default`
and matched `paper_tables.csv` exactly after newline normalization.

See `aggregation_manifest.json` and
`docs/historical/RESULTS_PROVENANCE_LEDGER.md` for the manuscript-era
confidence-interval investigation.
