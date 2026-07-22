# Legacy Scripts

These scripts document earlier experiment stages and are not the authoritative
V2 workflow. They are retained for provenance and should not be used to produce
new reported results.

- `final_experiment.py`: predecessor to `final_experiment_v2.py`.
- `evaluate_baselines.py`: early baseline evaluator.
- `three_seed_test.py`: early three-seed experiment and plotting script.
- `patch_mirror_diagnostics.py`: one-time repair utility for legacy outputs.
- `optuna_optim.py`: historical hyperparameter search. The selected constants
  are frozen in the V2 experiment; do not rerun tuning for reproduction.

Some scripts retain historical hard-coded paths and terminology. They have not
been modernized because doing so could obscure the provenance of earlier runs.
