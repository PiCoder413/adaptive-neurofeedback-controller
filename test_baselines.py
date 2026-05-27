"""Smoke checks for baseline bandits and evaluator wiring."""

import os
import subprocess
import sys

import numpy as np

from baseline_bandits import BayesianLinearThompsonBandit, BootstrappedMLPThompsonBandit


def has_sklearn():
    try:
        import sklearn  # noqa: F401
    except ImportError:
        return False
    return True


def test_bayesian_linear_bandit():
    bandit = BayesianLinearThompsonBandit(action_bins=7)
    context = np.zeros(5)

    action = bandit.select_action(context)
    assert action in bandit.actions

    old_mu = bandit.mu.copy()
    bandit.update(context, action, 1.0)
    assert not np.allclose(old_mu, bandit.mu)

    candidates = np.array([-0.2, 0.1])
    action = bandit.select_action(context, candidate_actions=candidates)
    assert action in candidates


def test_bootstrapped_mlp_bandit():
    if not has_sklearn():
        print("Skipping MLP smoke check: scikit-learn is not installed.")
        return

    bandit = BootstrappedMLPThompsonBandit(
        action_bins=7,
        n_models=3,
        min_samples=5,
        retrain_interval=5,
        max_iter=20,
        random_state=123,
    )
    context = np.zeros(5)

    action = bandit.select_action(context)
    assert action in bandit.actions

    for i in range(5):
        bandit.update(context + i * 0.01, bandit.actions[i % len(bandit.actions)], float(i))

    assert len(bandit.X_buffer) == 5
    assert bandit.is_fitted
    assert len(bandit.fitted_model_indices) >= 1

    candidates = np.array([-0.2, 0.1])
    action = bandit.select_action(context, candidate_actions=candidates)
    assert action in candidates


def test_evaluate_baselines_quick_missing_path_message():
    if os.path.exists(r"C:\Users\bhara\OneDrive\Desktop\gp_patient_simulators_full"):
        return

    result = subprocess.run(
        [sys.executable, "evaluate_baselines.py", "--quick", "--methods", "linear_ts"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert "No simulators were loaded" in output


if __name__ == "__main__":
    test_bayesian_linear_bandit()
    test_bootstrapped_mlp_bandit()
    test_evaluate_baselines_quick_missing_path_message()
    print("All baseline smoke checks passed.")
