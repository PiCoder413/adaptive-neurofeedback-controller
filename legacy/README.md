# Legacy Scripts

These scripts document earlier experiment stages. The main runbook covers V3.
Run historical modules from the repository root when reproducing earlier work.

- `python -m legacy.adaptation_ablation`: historical V2 adaptation runner.
- `python -m legacy.aggregate_results_v2`: historical V2 aggregation.

Older result packages record the commands under their original file names.
For example, use `python -m legacy.aggregate_results_v2` in place of the old
`python aggregate_results_v2.py` command.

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
Install both `requirements.txt` and `legacy/requirements-legacy.txt` before using a
historical preprocessing or tuning script.
