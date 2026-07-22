# Local Results

Generated outputs are ignored by Git and grouped locally by status:

- `main/`: completed outputs currently used as primary evidence.
- `requires_rerun/`: potentially important outputs that are incomplete or stale.
- `smoke/`: quick checks and partial runs that are not reportable results.
- `deprecated/`: superseded outputs retained only for comparison or provenance.

The current `requires_rerun/adaptation_ablation_v2` run predates the addition of
final-laterality fields. Reproduce it into a new folder before publishing those
metrics. The deprecated simulator validation used a 72-step rollout; the
corrected main validation uses all 79 held-out transitions.

Before a release, copy only compact manifests, final per-subject tables,
aggregate tables, and audit summaries into a separately reviewed
`reproducibility/` bundle. Do not commit raw data, trained models, full posterior
traces, or duplicated environment schedules.
