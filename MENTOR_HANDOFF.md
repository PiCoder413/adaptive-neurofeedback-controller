# Mentor Handoff

## Project Status

The repository is prepared for mentor review on branch
`codex/mentor-release-cleanup`. The final V2 controller code, compact evidence,
corrected simulator validation, and targeted audits are organized and tested.
No controller was retuned and no full LOOCV experiment was rerun during cleanup.

The prospective correction is prepared on `codex/final-rerun-v3`.
Final-rerun-v3 outputs are written to new versioned directories. Existing V2
outputs are preserved unchanged for provenance and comparison. No v3 full run
or manuscript-number replacement is part of the implementation commit.

## Complete

- Final RFF-TS and Linear-TS packages cover 10 subjects, three seeds, and three
  support modes with bounded mirror feedback.
- Repository controller tables regenerate exactly from the curated detailed
  CSVs using the documented subject-bootstrap configuration.
- Corrected simulator validation uses the 704/79 split and a 79-step rollout for
  every subject.
- The Linear-TS trace audit verifies Soft reward flow and online posterior
  updates without changing controller behavior.
- The adaptation package independently reproduces all three manuscript-reported
  outcomes from its detailed rows; final laterality is absent and unreported.
- MLP functional-audit evidence is preserved while its exclusion from the final
  reported comparison is explicit.
- Data, path, dependency, CI, legacy-code, and result-provenance documentation is
  release-oriented and free of public personal paths.

## Central Findings

- RFF-TS has the strongest curated mean-laterality improvement under Off and
  Soft support.
- Linear-TS retains more mean-laterality improvement under Hard support.
- One-step simulator prediction is substantially stronger than 79-step
  recursive-rollout fidelity.
- In the targeted Linear audit, posterior updates occur but the affine action
  score preserves endpoint action selection over all 790 audited steps.
- RFF-TS online-minus-frozen mean laterality is `0.00613649`; Linear-TS has no
  behavioral frozen-versus-online difference in the retained adaptation run.

These are simulation-based algorithmic findings, not clinical or causal
treatment claims.

## Strongest Contribution

The strongest contribution is the controlled comparison of controller classes
and empirical-support modes under matched held-out simulation schedules, paired
with explicit checks of random-feature matching, recursive simulator validity,
and Linear-TS update behavior.

## Key Limitations

- Subject-specific GP environments learn an observational action-response
  relationship and have limited recursive-rollout fidelity.
- Results cover 10 subjects and externally supplied GP artifacts.
- Empirical support diagnostics are not clinical safety guarantees.
- The adaptation package lacks final laterality, an unreported terminal metric.
- Manuscript and repository bootstrap confidence intervals are not fully
  reconciled.

## Authoritative Files

- Experiment: `final_experiment_v2.py`
- Aggregation: `aggregate_results_v2.py`
- Specification: `docs/EXPERIMENT_SPEC_V2.md`
- Frozen v3 specification: `docs/FINAL_RERUN_SPEC.md`
- V3 runbook: `docs/FINAL_RERUN_RUNBOOK.md`
- Historical package map: `docs/HISTORICAL_RESULTS_MAP.md`
- Controller evidence: `reproducibility/controllers/rff_ts/` and
  `reproducibility/controllers/linear_ts/`
- Simulator evidence: `reproducibility/simulator_validation/`
- Adaptation evidence: `reproducibility/adaptation/`
- Linear audit: `reproducibility/audits/linear_trace/`
- Provenance ledger: `docs/RESULTS_PROVENANCE.md`
- Public-readiness checklist: `PUBLIC_READINESS_REPORT.md`

## Verification

Run on 2026-07-22:

```text
python -m compileall .       PASS
python test_experiment_v2.py PASS, 18 tests
python test_baselines.py     PASS
```

Two controller aggregate packages were also regenerated in new ignored
diagnostic folders; each `paper_tables.csv` matched its committed counterpart
exactly after newline normalization.

## Unresolved Issues

1. **Bootstrap intervals:** The repository tables have a complete provenance
   chain, but several manuscript intervals differ and the manuscript-side
   bootstrap configuration was not found.
2. **Release metadata:** License, authorship/citation metadata, institutional
   ownership, and release tag require mentor or institutional decisions.

## Suggested Mentor Questions

1. Is the simulator limitation framed appropriately for a methods or
   proof-of-concept paper?
2. Is the support-performance interpretation scientifically convincing?
3. What publication or competition destination is most appropriate?
