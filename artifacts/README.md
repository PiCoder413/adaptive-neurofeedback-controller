# Final V3 Source Artifacts

These are the exact local input artifacts referenced by the completed V3 run
manifests:

- `task_feature_vectors_lagged_FIXED/`: per-subject lagged vectors and targets.
- `gp_patient_simulators_full/`: fitted subject-specific Rational Quadratic GP
  simulator packages.

The files were copied without modification from the original V3 source
directories. Their SHA-256 values match the hashes recorded in the checked-in
V3 manifests. `SHA256SUMS.txt` provides a compact inventory.

The GP packages are fixed experiment inputs, not newly trained models. They
were created with scikit-learn and are loaded with the repository's pinned
`scikit-learn==1.7.0` environment. Full final runs can use these directories
directly; no model retraining is required.
