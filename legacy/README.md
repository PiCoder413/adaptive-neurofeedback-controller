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
- `GPsimV1.py`: historical simulator-training implementation. It is not imported
  by active V2 code or tests, and its all-subject saving path is not a supported
  public reproduction entry point.

Some scripts retain historical hard-coded paths and terminology. They have not
been modernized because doing so could obscure the provenance of earlier runs.
Install both `requirements.txt` and `requirements-legacy.txt` before using a
historical preprocessing or tuning script.
