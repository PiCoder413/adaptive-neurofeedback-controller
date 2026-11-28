"""LOOCV evaluation for RFF, linear, and bootstrapped-MLP TS baselines."""

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

from neurofeedback.baseline_bandits import BayesianLinearThompsonBandit, BootstrappedMLPThompsonBandit
from neurofeedback.rff_bandit import RFFThompsonBandit
from neurofeedback.simulation_core import (
    compute_downward_volatility,
    compute_laterality_slope,
    load_simulators,
    run_episode,
)


SIMULATOR_DIR = r"C:\Users\bhara\OneDrive\Desktop\gp_patient_simulators_full"
TRAINING_VECTOR_DIR = r"C:\Users\bhara\OneDrive\Desktop\ISEF data visuals\task_feature_vectors_lagged_FIXED"

SUBJECTS = [f"xp10{i}" for i in range(1, 10)] + ["xp110"]
SIM_KERNEL = "rational_quadratic"
N_BLOCKS = 10
BLOCK_STEPS = 79
LAG_DEPTH = 5
ACTION_LOW = -0.70
ACTION_HIGH = 0.50
ACTION_BINS = 50
EVAL_SEEDS = [42, 0, 1]
METHODS = ["linear_ts", "mlp_boot_ts", "rff_ts"]


def make_bandit(method, seed):
    if method == "rff_ts":
        return RFFThompsonBandit(
            n_features=100,
            kernel_type="rational_quadratic",
            lengthscale=0.5426,
            prior_var=1.0,
            noise_var=0.1,
            exploration_scale=1.0,
            action_low=ACTION_LOW,
            action_high=ACTION_HIGH,
            action_bins=ACTION_BINS,
        )
    if method == "linear_ts":
        return BayesianLinearThompsonBandit(
            prior_var=1.0,
            noise_var=0.1,
            exploration_scale=1.0,
            action_low=ACTION_LOW,
            action_high=ACTION_HIGH,
            action_bins=ACTION_BINS,
        )
    if method == "mlp_boot_ts":
        return BootstrappedMLPThompsonBandit(
            n_models=5,
            hidden_layer_sizes=(32,),
            max_iter=150,
            min_samples=30,
            retrain_interval=BLOCK_STEPS,
            random_state=seed,
            action_low=ACTION_LOW,
            action_high=ACTION_HIGH,
            action_bins=ACTION_BINS,
        )
    raise ValueError(f"Unknown method: {method}")


def load_all_simulators(subjects=None):
    subjects = subjects or SUBJECTS
    try:
        return load_simulators(
            subjects,
            SIMULATOR_DIR,
            SIM_KERNEL,
            TRAINING_VECTOR_DIR,
            BLOCK_STEPS,
            LAG_DEPTH,
            warn_missing=True,
        )
    except ModuleNotFoundError as exc:
        if exc.name == "joblib":
            raise SystemExit(
                "Simulator loading requires joblib. Run this script from the "
                "same Python environment used to train/save the GP simulators, "
                "or install joblib in the current environment."
            ) from exc
        raise


def run_loocv_for_method(
    simulators,
    method,
    seed,
    train_repeats=1,
    volatility_weight=2.0,
):
    np.random.seed(seed)
    rows = []
    subject_list = list(simulators.keys())

    for test_subject in subject_list:
        train_subjects = [s for s in subject_list if s != test_subject]
        bandit = make_bandit(method, seed)

        for train_subj in train_subjects:
            for _ in range(train_repeats):
                run_episode(
                    simulators[train_subj],
                    bandit=bandit,
                    n_blocks=N_BLOCKS,
                    block_steps=BLOCK_STEPS,
                    lag_depth=LAG_DEPTH,
                    volatility_weight=volatility_weight,
                )

        traj_method, blocks_method = run_episode(
            simulators[test_subject],
            bandit=bandit,
            n_blocks=N_BLOCKS,
            block_steps=BLOCK_STEPS,
            lag_depth=LAG_DEPTH,
            volatility_weight=volatility_weight,
        )
        traj_mirror, blocks_mirror = run_episode(
            simulators[test_subject],
            use_mirror=True,
            n_blocks=N_BLOCKS,
            block_steps=BLOCK_STEPS,
            lag_depth=LAG_DEPTH,
            volatility_weight=volatility_weight,
        )

        slope_method = compute_laterality_slope(blocks_method)
        slope_mirror = compute_laterality_slope(blocks_mirror)
        downward_vol_method = compute_downward_volatility(traj_method)
        downward_vol_mirror = compute_downward_volatility(traj_mirror)
        mean_lat_method = float(np.mean(traj_method))
        mean_lat_mirror = float(np.mean(traj_mirror))

        slope_improvement = slope_method - slope_mirror
        downward_vol_improvement = downward_vol_method - downward_vol_mirror
        mean_lat_improvement = mean_lat_method - mean_lat_mirror
        slope_win = slope_improvement > 0
        volatility_win = downward_vol_improvement > 0

        rows.append(
            {
                "seed": seed,
                "method": method,
                "test_subject": test_subject,
                "slope_method": slope_method,
                "slope_mirror": slope_mirror,
                "slope_improvement": slope_improvement,
                "downward_vol_method": downward_vol_method,
                "downward_vol_mirror": downward_vol_mirror,
                "downward_vol_improvement": downward_vol_improvement,
                "mean_lat_method": mean_lat_method,
                "mean_lat_mirror": mean_lat_mirror,
                "mean_lat_improvement": mean_lat_improvement,
                "slope_win": slope_win,
                "volatility_win": volatility_win,
                "both_win": slope_win and volatility_win,
            }
        )
    return rows


def _mean(values):
    return float(np.mean(values)) if values else float("nan")


def _std(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def summarize_results(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)

    summary_rows = []
    json_summary = {}
    for method, method_rows in grouped.items():
        total = len(method_rows)
        slope_improvements = [r["slope_improvement"] for r in method_rows]
        vol_improvements = [r["downward_vol_improvement"] for r in method_rows]
        lat_improvements = [r["mean_lat_improvement"] for r in method_rows]
        slope_wins = sum(bool(r["slope_win"]) for r in method_rows)
        vol_wins = sum(bool(r["volatility_win"]) for r in method_rows)
        both_wins = sum(bool(r["both_win"]) for r in method_rows)

        summary = {
            "method": method,
            "n": total,
            "mean_slope_improvement": _mean(slope_improvements),
            "std_slope_improvement": _std(slope_improvements),
            "slope_win_count": slope_wins,
            "mean_downward_vol_improvement": _mean(vol_improvements),
            "volatility_win_count": vol_wins,
            "mean_laterality_improvement": _mean(lat_improvements),
            "both_win_count": both_wins,
        }
        summary_rows.append(summary)
        json_summary[method] = summary

        print(f"\n{method}")
        print(f"  mean slope improvement: {summary['mean_slope_improvement']:+.6f}")
        print(f"  std slope improvement:  {summary['std_slope_improvement']:.6f}")
        print(f"  slope wins:             {slope_wins}/{total}")
        print(f"  mean downward vol imp:  {summary['mean_downward_vol_improvement']:+.6f}")
        print(f"  volatility wins:        {vol_wins}/{total}")
        print(f"  mean laterality imp:    {summary['mean_laterality_improvement']:+.6f}")
        print(f"  both wins:              {both_wins}/{total}")

    if rows:
        with open("baseline_results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    if summary_rows:
        with open("baseline_summary.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        with open("baseline_summary.json", "w") as f:
            json.dump(json_summary, f, indent=2)

    return summary_rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Use first 2 subjects and seed 42.")
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=EVAL_SEEDS)
    parser.add_argument("--train-repeats", type=int, default=1)
    parser.add_argument("--volatility-weight", type=float, default=2.0)
    return parser.parse_args()


def main():
    args = parse_args()
    subjects = SUBJECTS[:2] if args.quick else SUBJECTS
    seeds = [42] if args.quick else args.seeds

    print("Loading simulators...")
    simulators = load_all_simulators(subjects)
    if not simulators:
        raise SystemExit(
            "No simulators were loaded. Check SIMULATOR_DIR and the expected "
            f"gp_simulator_<subject>_{SIM_KERNEL}.joblib files:\n  {SIMULATOR_DIR}"
        )
    if len(simulators) < 2:
        raise SystemExit(
            "At least two simulators are required for LOOCV. Loaded "
            f"{len(simulators)} from:\n  {SIMULATOR_DIR}"
        )

    missing = [s for s in subjects if s not in simulators]
    if missing:
        print(f"Proceeding with {len(simulators)} simulators; missing: {', '.join(missing)}")

    rows = []
    for method in args.methods:
        for seed in seeds:
            print(f"\nRunning {method} with seed {seed}...")
            try:
                rows.extend(
                    run_loocv_for_method(
                        simulators,
                        method,
                        seed,
                        train_repeats=args.train_repeats,
                        volatility_weight=args.volatility_weight,
                    )
                )
            except ImportError as exc:
                raise SystemExit(str(exc)) from exc

    summarize_results(rows)
    print("\nSaved baseline_results.csv, baseline_summary.csv, baseline_summary.json")


if __name__ == "__main__":
    main()
