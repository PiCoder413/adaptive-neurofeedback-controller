import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from neurofeedback import validate_simulators
from neurofeedback.metrics_v3 import (
    compute_block_aware_downward_variation,
    downward_variation_comparison,
    episode_metrics_from_trace,
    episode_metrics_v3,
    legacy_flattened_downward_volatility,
)
from neurofeedback.simulation_core import compute_downward_volatility
from neurofeedback.v3_runtime import (
    EXPECTED_CONFIG_SHA256,
    load_config,
    support_config,
    validate_output_path,
)


class BlockAwareDownwardVariationTests(unittest.TestCase):
    def test_hand_calculated_two_block_example(self):
        trajectory = [2.0, 1.0, 3.0, 8.0, 7.0, 9.0]
        initial = [3.0, 10.0]
        self.assertEqual(
            compute_block_aware_downward_variation(
                trajectory, initial, n_blocks=2, block_steps=3
            ),
            5.0,
        )

    def test_large_reset_between_blocks_contributes_zero(self):
        trajectory = [100.0, 101.0, -100.0, -99.0]
        initial = [99.0, -101.0]
        self.assertEqual(
            compute_block_aware_downward_variation(
                trajectory, initial, n_blocks=2, block_steps=2
            ),
            0.0,
        )

    def test_first_actual_transition_is_included(self):
        self.assertEqual(
            compute_block_aware_downward_variation(
                [4.0, 5.0], [10.0], n_blocks=1, block_steps=2
            ),
            6.0,
        )

    def test_one_block_trajectory(self):
        self.assertEqual(
            compute_block_aware_downward_variation(
                [1.0, 0.5, 0.75], [2.0], n_blocks=1, block_steps=3
            ),
            1.5,
        )

    def test_all_increasing_is_zero(self):
        self.assertEqual(
            compute_block_aware_downward_variation(
                [1.0, 2.0, 3.0], [0.0], n_blocks=1, block_steps=3
            ),
            0.0,
        )

    def test_fully_decreasing_has_expected_cost(self):
        self.assertEqual(
            compute_block_aware_downward_variation(
                [3.0, 2.0, 1.0], [4.0], n_blocks=1, block_steps=3
            ),
            3.0,
        )

    def test_improvement_is_mirror_minus_controller(self):
        result = downward_variation_comparison(
            [2.0, 1.0],
            [3.0],
            [1.0, -2.0],
            [3.0],
            n_blocks=1,
            block_steps=2,
        )
        self.assertEqual(result["downward_variation"], 2.0)
        self.assertEqual(result["mirror_downward_variation"], 5.0)
        self.assertEqual(result["downward_variation_improvement"], 3.0)
        self.assertTrue(result["downward_variation_win"])

    def test_invalid_trajectory_length(self):
        with self.assertRaisesRegex(ValueError, "trajectory length"):
            compute_block_aware_downward_variation(
                [1.0], [0.0], n_blocks=1, block_steps=2
            )

    def test_incorrect_block_count(self):
        with self.assertRaisesRegex(ValueError, "initial block states"):
            compute_block_aware_downward_variation(
                [1.0, 2.0], [0.0], n_blocks=2, block_steps=1
            )

    def test_missing_initial_block_states(self):
        with self.assertRaisesRegex(ValueError, "initial block states"):
            compute_block_aware_downward_variation(
                [1.0, 2.0], [], n_blocks=1, block_steps=2
            )

    def test_trace_recomputation_matches_episode_summary(self):
        trajectory = [2.0, 1.0, 5.0, 4.0]
        initial = [3.0, 6.0]
        blocks = [1.5, 4.5]
        rows = []
        for block_index in range(2):
            for step_index in range(2):
                flat = block_index * 2 + step_index
                rows.append(
                    {
                        "block_index": block_index,
                        "step_index": step_index,
                        "initial_block_laterality": initial[block_index],
                        "lat_next": trajectory[flat],
                    }
                )
        direct = episode_metrics_v3(
            trajectory, blocks, initial, n_blocks=2, block_steps=2
        )
        traced = episode_metrics_from_trace(rows, n_blocks=2, block_steps=2)
        for key in direct:
            self.assertAlmostEqual(direct[key], traced[key])

    def test_historical_function_is_unchanged(self):
        trajectory = np.array([1.0, 0.0, 10.0, 9.0])
        expected = compute_downward_volatility(trajectory)
        self.assertEqual(legacy_flattened_downward_volatility(trajectory), expected)
        self.assertEqual(expected, -2.0)


class FinalRerunConfigAndProvenanceTests(unittest.TestCase):
    def test_frozen_config_hash_and_version(self):
        config, config_hash = load_config("configs/final_rerun_v3.json")
        self.assertEqual(config_hash, EXPECTED_CONFIG_SHA256)
        self.assertEqual(config["experiment_version"], "final-rerun-v3")
        self.assertEqual(
            config["metric_schema_version"],
            "block-aware-downward-variation-v1",
        )

    def test_rounded_controller_configuration(self):
        config, _ = load_config("configs/final_rerun_v3.json")
        self.assertEqual(config["lengthscale"], 0.5)
        self.assertEqual(config["train_exploration_scale"], 1.0)
        self.assertEqual(config["evaluation_exploration_scale"], 0.1)
        self.assertEqual(config["negative_change_reward_weight"], 2.5)
        self.assertEqual(config["methods"], ["rff_ts", "linear_ts"])

    def test_support_config_records_inactive_action_change(self):
        config, _ = load_config("configs/final_rerun_v3.json")
        soft = support_config(config, "soft")
        self.assertEqual(soft.lambda_action_change, 0.0)
        self.assertTrue(soft.use_safe_reward)
        self.assertFalse(soft.use_hard_filter)

    def test_v3_output_guard_accepts_only_versioned_root(self):
        accepted = validate_output_path("results/final_rerun_v3/unit-test-package")
        expected = (
            Path.cwd() / "results" / "final_rerun_v3" / "unit-test-package"
        ).resolve()
        self.assertEqual(accepted, expected)
        with self.assertRaisesRegex(ValueError, "v3 output"):
            validate_output_path("results/main/final_rff_v2")


class SimulatorRolloutResetTests(unittest.TestCase):
    def test_recursive_rollout_restores_lag_context_at_block_boundary(self):
        X = np.zeros((5, 6), dtype=float)
        y = np.array([0.0, 0.0, 0.1, 0.1, 0.8])
        X[2, :5] = 0.1
        X[3, :5] = 0.1
        X[4, :5] = 0.8

        def predict_from_current(_sim_data, features, return_std=True):
            return float(features[0]), 0.0

        with patch.object(
            validate_simulators,
            "gp_predict_original_units",
            side_effect=predict_from_current,
        ):
            rows = validate_simulators.rollout_blocks(
                "xp-test", {}, X, y, train_count=2
            )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["rollout_horizon"], 3)
        self.assertEqual(rows[0]["rollout_reset_count"], 1)
        self.assertEqual(rows[0]["rollout_reset_indices"], "4")
        self.assertEqual(rows[0]["rollout_mae"], 0.0)


if __name__ == "__main__":
    unittest.main()
