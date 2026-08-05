# Public Readiness Report

Audit date: 2026-08-05

Final-rerun-v3 is complete. Existing V2 results are preserved unchanged for
provenance and comparison. Full traces remain local; compact V3 evidence is
prepared for version control.

## Checklist

| Area | Status | Evidence or remaining action |
| --- | --- | --- |
| Controller runs | Complete | RFF-TS and Linear-TS each cover 10 subjects, three seeds, and Off/Soft/Hard. |
| Adaptation | Complete | RFF-TS and Linear-TS Soft frozen/online comparisons cover all subjects and seeds. |
| Aggregation | Complete | Seeds are averaged within subject before 10,000 subject bootstraps. |
| Simulator validation | Complete | Reset-aware 704/79 validation honors the internal block reset at index 711. |
| Consistency audit | Complete | Trace recomputation, schedules, hashes, mirrors, combinations, and metric schema passed. |
| Reproducibility package | Complete | Compact V3 evidence excludes full traces and external model/data files. |
| Historical provenance | Complete | V2, smoke, deprecated, and supporting packages remain separated and documented. |
| Tests | Complete | Compileall, 18 experiment tests, baseline smoke checks, and 17 V3 tests pass. |
| MLP status | Complete | Functional audit retained; MLP excluded from the final comparison. |
| Manuscript results | Complete with correction | Controller/adaptation values match V3; recursive simulator values must use reset-aware metrics. |
| Repository URL | Required | Replace the manuscript placeholder after the final push/tag. |
| License and citation metadata | Mentor decision required | No ownership or reuse terms are invented. |

## Preserved Evidence

- Historical V2 results remain under their existing local and compact paths.
- The earlier non-reset-aware V3 simulator validation remains local and is
  superseded only for recursive-rollout reporting.
- No controller, adaptation, or aggregation result was overwritten.
- Full raw EEG/fMRI acquisition files, full traces, and local environment
  schedules are not committed. The ten CC0 score files and exact V3
  vectors/models are distributed under `data/` and `artifacts/`.

## Release Assessment

The code and compact evidence are ready for mentor handoff and a public branch.
Public release still requires the repository URL in the manuscript and an
explicit license/citation decision. Scientific claims must remain bounded to
the learned simulation environments.
