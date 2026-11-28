"""Final LOOCV experiment runner for neurofeedback controller baselines.

This script keeps the existing simulator and feature-vector assumptions intact:

    [lat(t), lat(t-1), lat(t-2), lat(t-3), lat(t-4), NF_action(t)] -> lat(t+1)

The hard-coded local defaults intentionally match the original research scripts.
Use the CLI overrides when running from a different local layout, but do not need
to change the older scripts.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import struct
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from neurofeedback.baseline_bandits import BayesianLinearThompsonBandit, BootstrappedMLPThompsonBandit
from neurofeedback.rff_bandit import RFFThompsonBandit
from neurofeedback.simulation_core import (
    compute_downward_volatility,
    compute_laterality_slope,
    load_simulators,
    run_episode,
)
from neurofeedback.support_constraints import SupportConfig, build_support_stats


SIMULATOR_DIR = r"C:\Users\bhara\OneDrive\Desktop\gp_patient_simulators_full"
TRAINING_VECTOR_DIR = r"C:\Users\bhara\OneDrive\Desktop\ISEF data visuals\task_feature_vectors_lagged_FIXED"

SUBJECTS = [f"xp10{i}" for i in range(1, 10)] + ["xp110"]
SIM_KERNEL = "rational_quadratic"

N_BLOCKS = 10
BLOCK_STEPS = 79
LAG_DEPTH = 5

ACTION_LOW = -0.70 #bottom 5th percentile 
ACTION_HIGH = 0.50 # top 95th percentile 
ACTION_BINS = 50

N_RFF_FEATURES = 100
BANDIT_KERNEL = "rational_quadratic"
PRIOR_VAR = 1.0
NOISE_VAR = 0.01
TRAIN_EXPLORATION = 1.0337
EVAL_EXPLORATION = 0.1023
VOLATILITY_WEIGHT = 2.7084
N_TRAIN_EPISODES = 2

EVAL_SEEDS = [42, 0, 1]
TRAINABLE_METHODS = ["rff_ts", "linear_ts", "mlp_boot_ts"]
SUPPORT_MODES = ["off", "soft", "hard"]
QUICK_METHODS = ["rff_ts", "linear_ts"]
QUICK_SUPPORT_MODES = ["off", "hard"]
DIAGNOSTIC_KEYS = [
    "mean_ood_score",
    "max_ood_score",
    "mean_nn_distance",
    "max_nn_distance",
    "pct_action_support_violation",
    "pct_saturated",
    "pct_global_fallback",
    "pct_clipped_before_noise",
    "pct_clipped_after_noise",
    "mean_jump",
    "max_jump",
    "mean_num_valid_actions",
    "min_num_valid_actions",
    "mean_local_support_width",
    "mean_reward",
    "mean_final_laterality",
]


def sklearn_available():
    try:
        import sklearn  # noqa: F401
    except Exception:
        return False
    return True


def environment_info():
    return {
        "sys_executable": sys.executable,
        "python_version": sys.version.replace("\n", " "),
        "python_version_short": platform.python_version(),
        "is_64_bit": struct.calcsize("P") * 8 == 64,
        "is_python_3_12": sys.version_info[:2] == (3, 12),
        "sklearn_importable": sklearn_available(),
    }


def print_environment_info(info):
    print("Python environment")
    print(f"  sys.executable      : {info['sys_executable']}")
    print(f"  Python version      : {info['python_version']}")
    print(f"  64-bit              : {info['is_64_bit']}")
    print(f"  Python 3.12         : {info['is_python_3_12']}")
    print(f"  scikit-learn import : {info['sklearn_importable']}")


def stable_seed(base_seed, *parts):
    payload = "|".join([str(base_seed), *[str(part) for part in parts]])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], "little")
    return int((int(base_seed) + offset) % (2**32 - 1))


def make_bandit(method, seed):
    if method == "rff_ts":
        return RFFThompsonBandit(
            n_features=N_RFF_FEATURES,
            kernel_type=BANDIT_KERNEL,
            prior_var=PRIOR_VAR,
            noise_var=NOISE_VAR,
            exploration_scale=TRAIN_EXPLORATION,
            action_low=ACTION_LOW,
            action_high=ACTION_HIGH,
            action_bins=ACTION_BINS,
        )
    if method == "linear_ts":
        return BayesianLinearThompsonBandit(
            prior_var=PRIOR_VAR,
            noise_var=NOISE_VAR,
            exploration_scale=TRAIN_EXPLORATION,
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


def support_config_for_mode(mode):
    return SupportConfig(mode=mode)


def load_all_simulators(simulator_dir, training_vector_dir):
    try:
        return load_simulators(
            SUBJECTS,
            simulator_dir,
            SIM_KERNEL,
            training_vector_dir,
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


def ordered_available_simulators(simulators):
    return {subject: simulators[subject] for subject in SUBJECTS if subject in simulators}


def load_subject_vectors(subject, training_vector_dir, vector_cache):
    if subject in vector_cache:
        return vector_cache[subject]

    x_path = os.path.join(training_vector_dir, f"{subject}_X_vectors.npy")
    y_path = os.path.join(training_vector_dir, f"{subject}_y_targets.npy")
    if not os.path.exists(x_path) or not os.path.exists(y_path):
        vector_cache[subject] = (None, None, f"missing {x_path} or {y_path}")
        return vector_cache[subject]

    try:
        X = np.load(x_path)
        y = np.load(y_path)
    except Exception as exc:
        vector_cache[subject] = (None, None, f"could not load vectors for {subject}: {exc}")
        return vector_cache[subject]

    vector_cache[subject] = (X, y, None)
    return vector_cache[subject]


def build_fold_support_stats(train_subjects, training_vector_dir, config, vector_cache):
    X_parts = []
    y_parts = []
    issues = []
    for subject in train_subjects:
        X, y, issue = load_subject_vectors(subject, training_vector_dir, vector_cache)
        if issue is not None:
            issues.append(f"{subject}: {issue}")
            continue
        X_parts.append(X)
        y_parts.append(y)

    if issues:
        return None, issues
    if not X_parts:
        return None, ["no training feature-vector files were available"]

    try:
        X_train = np.vstack(X_parts)
        y_train = np.concatenate(y_parts)
        return build_support_stats(X_train, y_train, lag_depth=LAG_DEPTH, config=config), []
    except Exception as exc:
        return None, [f"could not build fold support statistics: {exc}"]


def run_episode_collect(
    sim_data,
    support_config,
    support_stats,
    diagnostics_enabled,
    bandit=None,
    use_mirror=False,
    volatility_weight=VOLATILITY_WEIGHT,
):
    result = run_episode(
        sim_data,
        bandit=bandit,
        use_mirror=use_mirror,
        n_blocks=N_BLOCKS,
        block_steps=BLOCK_STEPS,
        lag_depth=LAG_DEPTH,
        volatility_weight=volatility_weight,
        return_actions=True,
        support_stats=support_stats,
        support_config=support_config,
        return_diagnostics=diagnostics_enabled,
    )
    if diagnostics_enabled:
        traj, blocks, actions, diagnostics = result
    else:
        traj, blocks, actions = result
        diagnostics = {"summary": {}, "steps": []}

    return {
        "trajectory": traj,
        "blocks": blocks,
        "actions": actions,
        "diagnostics": diagnostics,
        "slope": compute_laterality_slope(blocks),
        "downward_volatility": compute_downward_volatility(traj),
        "mean_laterality": float(np.mean(traj)),
        "final_laterality": float(traj[-1]) if len(traj) else float("nan"),
    }


def result_row(
    seed,
    test_subject,
    method,
    support_mode,
    metrics,
    mirror_metrics,
    train_subjects,
    train_repeats,
    support_stats,
):
    slope_improvement = metrics["slope"] - mirror_metrics["slope"]
    vol_improvement = metrics["downward_volatility"] - mirror_metrics["downward_volatility"]
    mean_lat_improvement = metrics["mean_laterality"] - mirror_metrics["mean_laterality"]
    final_lat_improvement = metrics["final_laterality"] - mirror_metrics["final_laterality"]
    slope_win = slope_improvement > 0
    volatility_win = vol_improvement > 0

    row = {
        "seed": seed,
        "test_subject": test_subject,
        "method": method,
        "support_mode": support_mode,
        "slope": metrics["slope"],
        "mirror_slope": mirror_metrics["slope"],
        "slope_improvement": slope_improvement,
        "slope_win": slope_win,
        "downward_volatility": metrics["downward_volatility"],
        "mirror_downward_volatility": mirror_metrics["downward_volatility"],
        "downward_vol_improvement": vol_improvement,
        "volatility_win": volatility_win,
        "mean_laterality": metrics["mean_laterality"],
        "mirror_mean_laterality": mirror_metrics["mean_laterality"],
        "mean_laterality_improvement": mean_lat_improvement,
        "final_laterality": metrics["final_laterality"],
        "mirror_final_laterality": mirror_metrics["final_laterality"],
        "final_laterality_improvement": final_lat_improvement,
        "both_win": slope_win and volatility_win,
        "n_train_subjects": len(train_subjects),
        "train_repeats": train_repeats,
        "support_stats_n_samples": support_stats["n_samples"] if support_stats else 0,
    }
    return row


def diagnostic_summary_row(seed, test_subject, method, support_mode, metrics):
    row = {
        "seed": seed,
        "test_subject": test_subject,
        "method": method,
        "support_mode": support_mode,
    }
    row.update(metrics.get("diagnostics", {}).get("summary", {}))
    return row


def run_method_on_fold(
    simulators,
    seed,
    test_subject,
    method,
    support_mode,
    support_config,
    support_stats,
    train_subjects,
    train_repeats,
    diagnostics_enabled,
    volatility_weight,
):
    run_seed = stable_seed(seed, test_subject, support_mode, method)
    np.random.seed(run_seed)

    if method == "mirror":
        return run_episode_collect(
            simulators[test_subject],
            support_config=support_config,
            support_stats=support_stats,
            diagnostics_enabled=diagnostics_enabled,
            use_mirror=True,
            volatility_weight=volatility_weight,
        )

    bandit = make_bandit(method, run_seed)
    for train_subject in train_subjects:
        for _ in range(train_repeats):
            run_episode(
                simulators[train_subject],
                bandit=bandit,
                n_blocks=N_BLOCKS,
                block_steps=BLOCK_STEPS,
                lag_depth=LAG_DEPTH,
                volatility_weight=volatility_weight,
                support_stats=support_stats,
                support_config=support_config,
            )

    if hasattr(bandit, "exploration_scale"):
        bandit.exploration_scale = EVAL_EXPLORATION

    # Existing research scripts evaluate the controller online through
    # run_episode(), which updates after each held-out step. Held-out feature
    # vectors are still not used for pre-fitting or support/OOD statistics.
    return run_episode_collect(
        simulators[test_subject],
        support_config=support_config,
        support_stats=support_stats,
        diagnostics_enabled=diagnostics_enabled,
        bandit=bandit,
        volatility_weight=volatility_weight,
    )


def run_final_experiment(
    simulators,
    seeds,
    methods,
    support_modes,
    train_repeats,
    training_vector_dir,
    diagnostics_enabled,
    volatility_weight,
):
    rows = []
    diagnostics_rows = []
    vector_cache = {}
    subject_list = list(simulators.keys())
    support_required = any(mode in {"soft", "hard"} for mode in support_modes)

    for seed in seeds:
        print(f"\nSeed {seed}")
        for test_subject in subject_list:
            train_subjects = [subject for subject in subject_list if subject != test_subject]
            print(f"  Held-out subject: {test_subject}")

            fold_support_config = support_config_for_mode("soft")
            support_stats, support_issues = build_fold_support_stats(
                train_subjects,
                training_vector_dir,
                fold_support_config,
                vector_cache,
            )
            if support_required and support_stats is None:
                issue_text = "\n    ".join(support_issues)
                raise SystemExit(
                    "Cannot run soft/hard support modes without fold support "
                    "statistics from the non-held-out training subjects.\n"
                    f"  Held-out subject: {test_subject}\n"
                    f"  Training vector dir: {training_vector_dir}\n"
                    f"  Issues:\n    {issue_text}"
                )
            if support_stats is None and diagnostics_enabled:
                print("    Support/OOD diagnostics unavailable for this fold.")

            for support_mode in support_modes:
                support_config = support_config_for_mode(support_mode)
                print(f"    Support mode: {support_mode}")

                mirror_metrics = run_method_on_fold(
                    simulators=simulators,
                    seed=seed,
                    test_subject=test_subject,
                    method="mirror",
                    support_mode=support_mode,
                    support_config=support_config,
                    support_stats=support_stats,
                    train_subjects=train_subjects,
                    train_repeats=train_repeats,
                    diagnostics_enabled=diagnostics_enabled,
                    volatility_weight=volatility_weight,
                )
                rows.append(
                    result_row(
                        seed,
                        test_subject,
                        "mirror",
                        support_mode,
                        mirror_metrics,
                        mirror_metrics,
                        train_subjects,
                        train_repeats,
                        support_stats,
                    )
                )
                if diagnostics_enabled:
                    diagnostics_rows.append(
                        diagnostic_summary_row(
                            seed, test_subject, "mirror", support_mode, mirror_metrics
                        )
                    )

                for method in methods:
                    print(f"      Running {method}...")
                    metrics = run_method_on_fold(
                        simulators=simulators,
                        seed=seed,
                        test_subject=test_subject,
                        method=method,
                        support_mode=support_mode,
                        support_config=support_config,
                        support_stats=support_stats,
                        train_subjects=train_subjects,
                        train_repeats=train_repeats,
                        diagnostics_enabled=diagnostics_enabled,
                        volatility_weight=volatility_weight,
                    )
                    rows.append(
                        result_row(
                            seed,
                            test_subject,
                            method,
                            support_mode,
                            metrics,
                            mirror_metrics,
                            train_subjects,
                            train_repeats,
                            support_stats,
                        )
                    )
                    if diagnostics_enabled:
                        diagnostics_rows.append(
                            diagnostic_summary_row(
                                seed, test_subject, method, support_mode, metrics
                            )
                        )

    return rows, diagnostics_rows


def finite_mean(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if len(arr) else float("nan")


def finite_std(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0


def summarize_results(rows, diagnostics_rows):
    diagnostics_by_group = defaultdict(list)
    for row in diagnostics_rows:
        diagnostics_by_group[(row["method"], row["support_mode"])].append(row)

    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["support_mode"])].append(row)

    summary_rows = []
    for (method, support_mode), group_rows in sorted(groups.items()):
        total = len(group_rows)
        summary = {
            "method": method,
            "support_mode": support_mode,
            "n": total,
            "mean_slope_improvement": finite_mean(
                [row["slope_improvement"] for row in group_rows]
            ),
            "std_slope_improvement": finite_std(
                [row["slope_improvement"] for row in group_rows]
            ),
            "slope_win_rate": float(np.mean([row["slope_win"] for row in group_rows])),
            "mean_laterality_improvement": finite_mean(
                [row["mean_laterality_improvement"] for row in group_rows]
            ),
            "mean_downward_vol_improvement": finite_mean(
                [row["downward_vol_improvement"] for row in group_rows]
            ),
            "volatility_win_rate": float(
                np.mean([row["volatility_win"] for row in group_rows])
            ),
            "both_win_rate": float(np.mean([row["both_win"] for row in group_rows])),
            "mean_final_laterality": finite_mean(
                [row["final_laterality"] for row in group_rows]
            ),
            "mean_final_laterality_improvement": finite_mean(
                [row["final_laterality_improvement"] for row in group_rows]
            ),
        }

        diag_group = diagnostics_by_group.get((method, support_mode), [])
        for key in DIAGNOSTIC_KEYS:
            summary[key] = finite_mean([row.get(key, np.nan) for row in diag_group])

        summary_rows.append(summary)
    return summary_rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def json_ready(value):
    if isinstance(value, np.ndarray):
        return [json_ready(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    return value


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(payload), handle, indent=2)


def prepare_results_dir(results_dir, overwrite):
    if results_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_dir = Path("results") / f"final_experiment_{stamp}"
    else:
        results_dir = Path(results_dir)

    if results_dir.exists() and any(results_dir.iterdir()) and not overwrite:
        raise SystemExit(
            f"Results directory already exists and is not empty:\n  {results_dir}\n"
            "Use --overwrite or choose a new --results-dir."
        )

    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


def save_outputs(results_dir, rows, summary_rows, diagnostics_rows, manifest):
    write_csv(results_dir / "detailed_results.csv", rows)
    write_csv(results_dir / "summary_results.csv", summary_rows)
    write_json(results_dir / "summary_results.json", summary_rows)

    if diagnostics_rows:
        write_csv(results_dir / "diagnostics_summary.csv", diagnostics_rows)
        write_json(results_dir / "diagnostics_summary.json", diagnostics_rows)

    write_json(results_dir / "manifest.json", manifest)


def fmt(value, precision=4):
    if value is None:
        return "n/a"
    try:
        if not np.isfinite(float(value)):
            return "n/a"
    except (TypeError, ValueError):
        return str(value)
    return f"{float(value):+.{precision}f}"


def fmt_rate(value):
    if value is None or not np.isfinite(float(value)):
        return "n/a"
    return f"{100.0 * float(value):.1f}%"


def print_console_summary(summary_rows):
    print("\nFinal summary by method and support mode")
    header = (
        "method       mode   slope_imp  slope_win  mean_lat_imp  "
        "vol_imp    vol_win  both_win  mean_ood  viol_rate"
    )
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        print(
            f"{row['method']:<12} "
            f"{row['support_mode']:<5} "
            f"{fmt(row['mean_slope_improvement'], 5):>10} "
            f"{fmt_rate(row['slope_win_rate']):>10} "
            f"{fmt(row['mean_laterality_improvement'], 4):>13} "
            f"{fmt(row['mean_downward_vol_improvement'], 4):>9} "
            f"{fmt_rate(row['volatility_win_rate']):>8} "
            f"{fmt_rate(row['both_win_rate']):>9} "
            f"{fmt(row.get('mean_ood_score'), 4):>9} "
            f"{fmt_rate(row.get('pct_action_support_violation')):>9}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run a small smoke experiment.")
    parser.add_argument("--skip-mlp", action="store_true", help="Skip Bootstrapped MLP-TS.")
    parser.add_argument("--results-dir", default=None, help="Folder for final outputs.")
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into a non-empty results folder.")
    parser.add_argument("--methods", nargs="+", choices=TRAINABLE_METHODS, default=None)
    parser.add_argument("--support-modes", nargs="+", choices=SUPPORT_MODES, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--train-repeats", type=int, default=None)
    parser.add_argument("--volatility-weight", type=float, default=VOLATILITY_WEIGHT)
    parser.add_argument("--simulator-dir", default=SIMULATOR_DIR)
    parser.add_argument("--training-vector-dir", default=TRAINING_VECTOR_DIR)
    parser.add_argument("--no-diagnostics", action="store_true")
    return parser.parse_args()


def resolve_run_config(args):
    methods = args.methods if args.methods is not None else TRAINABLE_METHODS.copy()
    support_modes = args.support_modes if args.support_modes is not None else SUPPORT_MODES.copy()
    seeds = args.seeds if args.seeds is not None else EVAL_SEEDS.copy()
    train_repeats = args.train_repeats if args.train_repeats is not None else N_TRAIN_EPISODES

    if args.quick:
        if args.methods is None:
            methods = QUICK_METHODS.copy()
        if args.support_modes is None:
            support_modes = QUICK_SUPPORT_MODES.copy()
        if args.seeds is None:
            seeds = [42]
        if args.train_repeats is None:
            train_repeats = 1

    if args.skip_mlp and "mlp_boot_ts" in methods:
        methods = [method for method in methods if method != "mlp_boot_ts"]
    elif "mlp_boot_ts" in methods and not sklearn_available():
        print(
            "WARNING: scikit-learn is not importable, so mlp_boot_ts will be "
            "skipped. Install scikit-learn to include it, or pass --skip-mlp "
            "to make this explicit."
        )
        methods = [method for method in methods if method != "mlp_boot_ts"]

    return methods, support_modes, seeds, train_repeats


def main():
    args = parse_args()
    env = environment_info()
    print_environment_info(env)

    methods, support_modes, seeds, train_repeats = resolve_run_config(args)
    results_dir = prepare_results_dir(args.results_dir, args.overwrite)

    print(f"\nResults directory   : {results_dir}")
    print(f"Simulator dir       : {args.simulator_dir}")
    print(f"Training vector dir : {args.training_vector_dir}")
    print(f"Seeds               : {seeds}")
    print(f"Methods             : {['mirror', *methods]}")
    print(f"Support modes       : {support_modes}")
    print(f"Train repeats       : {train_repeats}")
    print(f"Diagnostics enabled : {not args.no_diagnostics}")

    print("\nLoading GP patient simulators...")
    simulators = ordered_available_simulators(
        load_all_simulators(args.simulator_dir, args.training_vector_dir)
    )
    if args.quick:
        simulators = dict(list(simulators.items())[:2])

    if not simulators:
        raise SystemExit(
            "No simulators were loaded. Check the simulator directory and the "
            f"expected gp_simulator_<subject>_{SIM_KERNEL}.joblib files:\n"
            f"  {args.simulator_dir}"
        )
    if len(simulators) < 2:
        raise SystemExit(
            "At least two simulators are required for LOOCV. Loaded "
            f"{len(simulators)} from:\n  {args.simulator_dir}"
        )

    missing_subjects = [subject for subject in SUBJECTS if subject not in simulators]
    if missing_subjects and not args.quick:
        print(f"Proceeding with {len(simulators)} available simulators.")
        print(f"Missing simulators: {', '.join(missing_subjects)}")
    print(f"Loaded subjects     : {list(simulators.keys())}")

    rows, diagnostics_rows = run_final_experiment(
        simulators=simulators,
        seeds=seeds,
        methods=methods,
        support_modes=support_modes,
        train_repeats=train_repeats,
        training_vector_dir=args.training_vector_dir,
        diagnostics_enabled=not args.no_diagnostics,
        volatility_weight=args.volatility_weight,
    )
    summary_rows = summarize_results(rows, diagnostics_rows)

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "environment": env,
        "simulator_dir": args.simulator_dir,
        "training_vector_dir": args.training_vector_dir,
        "subjects": list(simulators.keys()),
        "seeds": seeds,
        "methods": ["mirror", *methods],
        "support_modes": support_modes,
        "train_repeats": train_repeats,
        "volatility_weight": args.volatility_weight,
        "diagnostics_enabled": not args.no_diagnostics,
        "notes": [
            "Support/OOD statistics are built separately for each LOOCV fold "
            "from non-held-out training subjects only.",
            "run_episode is used unchanged, preserving the existing simulator "
            "step logic and online controller update behavior.",
        ],
    }
    save_outputs(results_dir, rows, summary_rows, diagnostics_rows, manifest)
    print_console_summary(summary_rows)
    print(f"\nSaved final experiment outputs to: {results_dir}")


if __name__ == "__main__":
    main()
