import copy
import unittest

import numpy as np

from neurofeedback.final_experiment_v2 import make_bandit, representation_seed_for
from legacy.aggregate_results_v2 import aggregate_subject_level
from neurofeedback.baseline_bandits import BayesianLinearThompsonBandit
from scripts import linear_trace_audit
from scripts.linear_trace_audit import configure_paths, parse_args as parse_linear_trace_args
from neurofeedback.rff_bandit import RFFThompsonBandit
from neurofeedback.simulation_core_v2 import (
    gp_std_original_units,
    make_rest_seed_indices,
    run_episode_v2,
    stable_seed,
)
from neurofeedback.support_constraints import SupportConfig
from neurofeedback.validate_simulators import rollout_blocks, train_validation_rq_gp


class FakeGP:
    def predict(self, X, return_std=True):
        X = np.asarray(X, dtype=float)
        pred = 0.2 * X[:, 0] + 0.1 * X[:, -1]
        std = np.full(len(X), 0.5)
        return pred, std


class FakeScaler:
    scale_ = np.array([2.0])

    def inverse_transform(self, values):
        return np.asarray(values, dtype=float) * self.scale_[0]


def fake_sim(rest_windows=None, y_scaler=None):
    if rest_windows is None:
        rest_windows = np.column_stack(
            [
                np.linspace(-0.4, 0.5, 10),
                np.linspace(-0.3, 0.4, 10),
                np.linspace(-0.2, 0.3, 10),
                np.linspace(-0.1, 0.2, 10),
                np.linspace(0.0, 0.1, 10),
            ]
        ).astype(np.float32)
    return {"gp": FakeGP(), "X_scaler": None, "y_scaler": y_scaler, "rest_seed_windows": rest_windows}


class ExperimentV2Tests(unittest.TestCase):
    def test_balanced_mode_uses_each_window_once_for_ten_blocks(self):
        indices = make_rest_seed_indices(10, 10, "balanced_permutation", np.random.default_rng(1))
        self.assertEqual(sorted(indices), list(range(10)))
        self.assertEqual(len(set(indices)), 10)

    def test_same_environment_seed_reproduces_permutation_and_noise(self):
        seed = stable_seed(42, "xp101", "eval", 0, "environment")
        rng1 = np.random.default_rng(seed)
        rng2 = np.random.default_rng(seed)
        self.assertEqual(
            make_rest_seed_indices(10, 10, "balanced_permutation", rng1),
            make_rest_seed_indices(10, 10, "balanced_permutation", rng2),
        )
        self.assertTrue(np.allclose(rng1.normal(0, 0.02, 20), rng2.normal(0, 0.02, 20)))

    def test_different_policy_seeds_do_not_alter_environment_schedule(self):
        env_seed = stable_seed(42, "xp101", "eval", 0, "environment")
        policy_a = stable_seed(42, "xp101", "rff_ts", "off", "eval", "policy")
        policy_b = stable_seed(42, "xp101", "linear_ts", "hard", "eval", "policy")
        self.assertNotEqual(policy_a, policy_b)
        schedule_a = make_rest_seed_indices(10, 10, "balanced_permutation", np.random.default_rng(env_seed))
        schedule_b = make_rest_seed_indices(10, 10, "balanced_permutation", np.random.default_rng(env_seed))
        self.assertEqual(schedule_a, schedule_b)

    def test_random_with_replacement_has_legacy_replacement_semantics(self):
        indices = make_rest_seed_indices(100, 10, "random_with_replacement", np.random.default_rng(7))
        self.assertEqual(len(indices), 100)
        self.assertTrue(all(0 <= idx < 10 for idx in indices))
        self.assertLess(len(set(indices)), 100)

    def test_mirror_identical_across_support_modes_when_environment_reused(self):
        sim = fake_sim()
        rest = list(range(10))
        noise = [0.0] * 30
        off = run_episode_v2(
            sim,
            use_mirror=True,
            n_blocks=10,
            block_steps=3,
            return_actions=True,
            return_diagnostics=True,
            support_config=SupportConfig(mode="off"),
            rest_seed_indices=rest,
            simulator_noise_values=noise,
            simulator_noise_enabled=False,
            mirror_mode="bounded",
        )
        hard = run_episode_v2(
            sim,
            use_mirror=True,
            n_blocks=10,
            block_steps=3,
            return_actions=True,
            return_diagnostics=True,
            support_config=SupportConfig(mode="hard"),
            rest_seed_indices=rest,
            simulator_noise_values=noise,
            simulator_noise_enabled=False,
            mirror_mode="bounded",
        )
        self.assertTrue(np.allclose(off[0], hard[0]))
        self.assertTrue(np.allclose(off[2], hard[2]))

    def test_update_false_does_not_change_rff_posterior(self):
        sim = fake_sim()
        bandit = RFFThompsonBandit(n_features=8, noise_var=0.01)
        run_episode_v2(
            sim,
            bandit=bandit,
            n_blocks=1,
            block_steps=1,
            rest_seed_indices=[0],
            simulator_noise_values=[0.0],
            simulator_noise_enabled=False,
            update_bandit=False,
            policy_rng=np.random.default_rng(3),
        )
        self.assertTrue(np.allclose(bandit.mu, 0.0))
        self.assertTrue(np.allclose(bandit.Sigma, bandit.prior_var * np.eye(bandit.n_features)))

    def test_update_true_changes_linear_posterior(self):
        sim = fake_sim()
        bandit = BayesianLinearThompsonBandit(noise_var=0.01)
        run_episode_v2(
            sim,
            bandit=bandit,
            n_blocks=1,
            block_steps=1,
            rest_seed_indices=[0],
            simulator_noise_values=[0.0],
            simulator_noise_enabled=False,
            update_bandit=True,
            policy_rng=np.random.default_rng(3),
        )
        self.assertFalse(np.allclose(bandit.mu, 0.0))

    def test_bounded_and_native_mirror_ranges(self):
        rest_windows = np.array([[0.8, 0.8, 0.8, 0.8, 0.8]], dtype=np.float32)
        sim = fake_sim(rest_windows=rest_windows)
        bounded = run_episode_v2(
            sim,
            use_mirror=True,
            n_blocks=1,
            block_steps=1,
            rest_seed_indices=[0],
            simulator_noise_values=[0.0],
            simulator_noise_enabled=False,
            return_actions=True,
            mirror_mode="bounded",
        )
        native = run_episode_v2(
            sim,
            use_mirror=True,
            n_blocks=1,
            block_steps=1,
            rest_seed_indices=[0],
            simulator_noise_values=[0.0],
            simulator_noise_enabled=False,
            return_actions=True,
            mirror_mode="native",
        )
        self.assertLessEqual(float(bounded[2][0]), 0.50)
        self.assertAlmostEqual(float(native[2][0]), 0.8)

    def test_supplied_rest_and_noise_schedules_are_followed(self):
        sim = fake_sim()
        result = run_episode_v2(
            sim,
            bandit=BayesianLinearThompsonBandit(),
            n_blocks=2,
            block_steps=2,
            rest_seed_indices=[2, 4],
            simulator_noise_values=[0.01, 0.02, 0.03, 0.04],
            return_diagnostics=True,
            update_bandit=False,
        )
        diagnostics = result[2]
        self.assertEqual(diagnostics["rest_seed_indices"], [2, 4])
        self.assertTrue(np.allclose(diagnostics["simulator_noise_values"], [0.01, 0.02, 0.03, 0.04]))

    def test_gp_std_original_units(self):
        self.assertAlmostEqual(gp_std_original_units(0.5, FakeScaler()), 1.0)

    def test_subject_level_aggregation_counts_subjects_not_seeds(self):
        rows = []
        for subject_idx in range(10):
            for seed in [42, 0, 1]:
                rows.append(
                    {
                        "seed": seed,
                        "test_subject": f"xp{101 + subject_idx}",
                        "method": "rff_ts",
                        "support_mode": "soft",
                        "evaluation_update_mode": "online",
                        "mirror_mode": "bounded",
                        "slope_improvement": "1.0",
                        "mean_laterality_improvement": "1.0",
                        "downward_vol_improvement": "1.0",
                        "final_laterality_improvement": "1.0",
                    }
                )
        _, summary, _ = aggregate_subject_level(rows, n_bootstrap=10)
        slope_summary = [row for row in summary if row["metric"] == "slope_improvement"][0]
        self.assertEqual(slope_summary["n_subjects"], 10)

    def test_rff_same_representation_seed_has_identical_features(self):
        a = RFFThompsonBandit(n_features=16, random_state=123)
        b = RFFThompsonBandit(n_features=16, random_state=123)
        a.select_action(np.zeros(5))
        b.select_action(np.zeros(5))
        self.assertTrue(np.allclose(a.W, b.W))
        self.assertTrue(np.allclose(a.b, b.b))

    def test_support_mode_does_not_change_rff_representation_seed(self):
        rep_seed = representation_seed_for(42, "xp101", "rff_ts")
        off = make_bandit("rff_ts", seed=111, representation_seed=rep_seed)
        hard = make_bandit("rff_ts", seed=222, representation_seed=rep_seed)
        self.assertTrue(np.allclose(off.W, hard.W))
        self.assertTrue(np.allclose(off.b, hard.b))

    def test_top_level_seed_changes_rff_representation(self):
        rep_a = representation_seed_for(42, "xp101", "rff_ts")
        rep_b = representation_seed_for(0, "xp101", "rff_ts")
        a = make_bandit("rff_ts", seed=111, representation_seed=rep_a)
        b = make_bandit("rff_ts", seed=111, representation_seed=rep_b)
        self.assertFalse(np.allclose(a.W, b.W) and np.allclose(a.b, b.b))

    def test_legacy_rff_without_random_state_still_runs(self):
        bandit = RFFThompsonBandit(n_features=8)
        action = bandit.select_action(np.zeros(5))
        bandit.update(np.zeros(5), action, 0.1)
        self.assertTrue(np.isfinite(action))
        self.assertIsNotNone(bandit.W)

    def test_matched_gp_pair_uses_same_rows_and_only_dimensionality_differs(self):
        rng = np.random.default_rng(123)
        X = rng.normal(size=(14, 6))
        y = 0.5 * X[:, 0] - 0.25 * X[:, -1] + rng.normal(scale=0.01, size=14)
        without_nf = train_validation_rq_gp(X, y, include_nf=False)
        with_nf = train_validation_rq_gp(X, y, include_nf=True)
        self.assertEqual(without_nf["training_row_count"], with_nf["training_row_count"])
        self.assertEqual(without_nf["input_dim"], 5)
        self.assertEqual(with_nf["input_dim"], 6)
        self.assertEqual(without_nf["random_state"], with_nf["random_state"])
        self.assertEqual(without_nf["n_restarts_optimizer"], with_nf["n_restarts_optimizer"])

    def test_recursive_rollout_starts_at_train_count_and_uses_all_test_rows(self):
        X = np.zeros((783, 6), dtype=float)
        y = np.linspace(-0.2, 0.2, 783)
        rows = rollout_blocks("xp101", fake_sim(), X, y, train_count=704)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["train_count"], 704)
        self.assertEqual(rows[0]["test_count"], 79)
        self.assertEqual(rows[0]["rollout_start"], 704)
        self.assertEqual(rows[0]["rollout_horizon"], 79)

    def test_linear_trace_cli_path_overrides(self):
        args = parse_linear_trace_args(
            [
                "--output-dir",
                "trace-output",
                "--simulator-dir",
                "simulators",
                "--training-vector-dir",
                "vectors",
            ]
        )
        self.assertEqual(args.output_dir, "trace-output")
        self.assertEqual(args.simulator_dir, "simulators")
        self.assertEqual(args.training_vector_dir, "vectors")
        original_simulator_dir = linear_trace_audit.exp.SIMULATOR_DIR
        original_vector_dir = linear_trace_audit.exp.TRAINING_VECTOR_DIR
        try:
            configure_paths(args)
            self.assertEqual(linear_trace_audit.exp.SIMULATOR_DIR, "simulators")
            self.assertEqual(linear_trace_audit.exp.TRAINING_VECTOR_DIR, "vectors")
        finally:
            linear_trace_audit.exp.SIMULATOR_DIR = original_simulator_dir
            linear_trace_audit.exp.TRAINING_VECTOR_DIR = original_vector_dir


if __name__ == "__main__":
    unittest.main()
