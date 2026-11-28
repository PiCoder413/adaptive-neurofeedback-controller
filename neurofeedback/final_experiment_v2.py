"""Previous V2 LOOCV runner and compatibility implementation for V3.

This runner preserves the original local paths and hyperparameters while adding
balanced rest initialization, separated policy/environment randomness, explicit
environment schedules, mirror reuse, and resumable fold-level outputs.

Use ``python -m neurofeedback.final_rerun_v3`` for the current experiment.
V3 imports shared
training helpers from this module to preserve the audited controller behavior.
"""

import argparse
import copy
import csv
import json
import os
import platform
import struct
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from neurofeedback.baseline_bandits import BayesianLinearThompsonBandit, BootstrappedMLPThompsonBandit
from neurofeedback.rff_bandit import RFFThompsonBandit
from neurofeedback.simulation_core_v2 import (
    episode_metrics,
    load_simulators,
    make_rest_seed_indices,
    run_episode_v2,
    stable_seed,
)
from neurofeedback.support_constraints import SupportConfig, build_support_stats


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

N_RFF_FEATURES = 100
BANDIT_KERNEL = "rational_quadratic"
LENGTHSCALE = 0.5426
PRIOR_VAR = 1.0
NOISE_VAR = 0.01
TRAIN_EXPLORATION = 1.0337
EVAL_EXPLORATION = 0.1023
VOLATILITY_WEIGHT = 2.7084
N_TRAIN_EPISODES = 2
EVAL_SEEDS = [42, 0, 1]

TRAINABLE_METHODS = ["rff_ts", "linear_ts", "mlp_boot_ts"]
SUPPORT_MODES = ["off", "soft", "hard"]
EVALUATION_UPDATE_MODES = ["online", "frozen"]
MIRROR_MODES = ["bounded", "native"]
REST_SEED_MODES = ["balanced_permutation", "random_with_replacement", "ordered"]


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


def representation_seed_for(seed, test_subject, method):
    return stable_seed(seed, test_subject, method, "representation")


def make_bandit(method, seed, representation_seed=None):
    if method == "rff_ts":
        bandit = RFFThompsonBandit(
            n_features=N_RFF_FEATURES,
            kernel_type=BANDIT_KERNEL,
            lengthscale=LENGTHSCALE,
            prior_var=PRIOR_VAR,
            noise_var=NOISE_VAR,
            exploration_scale=TRAIN_EXPLORATION,
            action_low=ACTION_LOW,
            action_high=ACTION_HIGH,
            action_bins=ACTION_BINS,
            random_state=representation_seed if representation_seed is not None else seed,
        )
        if representation_seed is not None:
            bandit._initialize(LAG_DEPTH)
            bandit.set_random_state(seed)
        return bandit
    if method == "linear_ts":
        return BayesianLinearThompsonBandit(
            prior_var=PRIOR_VAR,
            noise_var=NOISE_VAR,
            exploration_scale=TRAIN_EXPLORATION,
            action_low=ACTION_LOW,
            action_high=ACTION_HIGH,
            action_bins=ACTION_BINS,
            random_state=seed,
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


def load_subject_vectors(subject, training_vector_dir, vector_cache):
    if subject in vector_cache:
        return vector_cache[subject]
    x_path = os.path.join(training_vector_dir, f"{subject}_X_vectors.npy")
    y_path = os.path.join(training_vector_dir, f"{subject}_y_targets.npy")
    if not os.path.exists(x_path) or not os.path.exists(y_path):
        vector_cache[subject] = (None, None, f"missing {x_path} or {y_path}")
        return vector_cache[subject]
    try:
        vector_cache[subject] = (np.load(x_path), np.load(y_path), None)
    except Exception as exc:
        vector_cache[subject] = (None, None, f"could not load vectors: {exc}")
    return vector_cache[subject]


def build_fold_support_stats(train_subjects, training_vector_dir, config, vector_cache):
    X_parts = []
    y_parts = []
    issues = []
    for subject in train_subjects:
        X, y, issue = load_subject_vectors(subject, training_vector_dir, vector_cache)
        if issue:
            issues.append(f"{subject}: {issue}")
        else:
            X_parts.append(X)
            y_parts.append(y)
    if issues:
        return None, issues
    if not X_parts:
        return None, ["no training feature-vector files were available"]
    X_train = np.vstack(X_parts)
    y_train = np.concatenate(y_parts)
    return build_support_stats(X_train, y_train, lag_depth=LAG_DEPTH, config=config), []


def valid_seed_window_count(sim_data):
    windows = sim_data.get("rest_seed_windows")
    if windows is None:
        return 0
    windows = np.asarray(windows)
    if windows.ndim != 2:
        return 0
    return int(np.isfinite(windows).all(axis=1).sum())


def make_environment_schedule(sim_data, base_seed, subject, phase, repeat_index, rest_seed_mode, noise_enabled):
    env_seed = stable_seed(base_seed, subject, phase, repeat_index, "environment")
    rng = np.random.default_rng(env_seed)
    n_windows = valid_seed_window_count(sim_data)
    rest_seed_indices = make_rest_seed_indices(N_BLOCKS, n_windows, rest_seed_mode, rng)
    noise_values = rng.normal(0.0, 0.02, size=N_BLOCKS * BLOCK_STEPS).astype(float).tolist()
    if not noise_enabled:
        noise_values = [0.0 for _ in noise_values]
    return {
        "environment_seed": env_seed,
        "subject": subject,
        "phase": phase,
        "repeat_index": repeat_index,
        "rest_seed_mode": rest_seed_mode,
        "rest_seed_indices": rest_seed_indices,
        "simulator_noise_values": noise_values,
        "simulator_noise_enabled": bool(noise_enabled),
    }


def run_episode_collect(
    sim_data,
    support_config,
    support_stats,
    diagnostics_enabled,
    schedule,
    bandit=None,
    use_mirror=False,
    update_bandit=True,
    policy_seed=None,
    mirror_mode="bounded",
):
    if policy_seed is not None and hasattr(bandit, "set_random_state"):
        bandit.set_random_state(policy_seed)
    result = run_episode_v2(
        sim_data,
        bandit=bandit,
        use_mirror=use_mirror,
        n_blocks=N_BLOCKS,
        block_steps=BLOCK_STEPS,
        lag_depth=LAG_DEPTH,
        volatility_weight=VOLATILITY_WEIGHT,
        return_actions=True,
        support_stats=support_stats,
        support_config=support_config,
        return_diagnostics=True,
        update_bandit=update_bandit,
        policy_rng=np.random.default_rng(policy_seed) if policy_seed is not None else None,
        environment_rng=np.random.default_rng(schedule["environment_seed"]),
        rest_seed_mode=schedule["rest_seed_mode"],
        rest_seed_indices=schedule["rest_seed_indices"],
        simulator_noise_values=schedule["simulator_noise_values"],
        simulator_noise_enabled=schedule["simulator_noise_enabled"],
        mirror_mode=mirror_mode,
    )
    traj, blocks, actions, diagnostics = result
    metrics = episode_metrics(traj, blocks)
    metrics.update(
        {
            "trajectory": traj,
            "blocks": blocks,
            "actions": actions,
            "diagnostics": diagnostics if diagnostics_enabled else {"summary": {}, "steps": []},
        }
    )
    return metrics


def metric_row(seed, test_subject, method, support_mode, eval_mode, mirror_mode, metrics, mirror_metrics, train_subjects, support_stats, env_seed, policy_seed):
    row = {
        "seed": seed,
        "test_subject": test_subject,
        "method": method,
        "support_mode": support_mode,
        "evaluation_update_mode": eval_mode,
        "mirror_mode": mirror_mode,
        "environment_seed": env_seed,
        "policy_seed": policy_seed,
        "slope": metrics["slope"],
        "mirror_slope": mirror_metrics["slope"],
        "slope_improvement": metrics["slope"] - mirror_metrics["slope"],
        "downward_volatility": metrics["downward_volatility"],
        "mirror_downward_volatility": mirror_metrics["downward_volatility"],
        "downward_vol_improvement": metrics["downward_volatility"] - mirror_metrics["downward_volatility"],
        "mean_laterality": metrics["mean_laterality"],
        "mirror_mean_laterality": mirror_metrics["mean_laterality"],
        "mean_laterality_improvement": metrics["mean_laterality"] - mirror_metrics["mean_laterality"],
        "final_laterality": metrics["final_laterality"],
        "mirror_final_laterality": mirror_metrics["final_laterality"],
        "final_laterality_improvement": metrics["final_laterality"] - mirror_metrics["final_laterality"],
        "n_train_subjects": len(train_subjects),
        "train_repeats": N_TRAIN_EPISODES,
        "support_stats_n_samples": support_stats["n_samples"] if support_stats else 0,
    }
    row["slope_win"] = bool(row["slope_improvement"] > 0)
    row["volatility_win"] = bool(row["downward_vol_improvement"] > 0)
    row["both_win"] = bool(row["slope_win"] and row["volatility_win"])
    return row


def diagnostic_row(seed, test_subject, method, support_mode, eval_mode, mirror_mode, metrics):
    row = {
        "seed": seed,
        "test_subject": test_subject,
        "method": method,
        "support_mode": support_mode,
        "evaluation_update_mode": eval_mode,
        "mirror_mode": mirror_mode,
    }
    row.update(metrics.get("diagnostics", {}).get("summary", {}))
    return row


def combo_key(seed, test_subject, method, support_mode, eval_mode, mirror_mode):
    return "|".join(map(str, [seed, test_subject, method, support_mode, eval_mode, mirror_mode]))


def write_csv(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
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
    if isinstance(value, (list, tuple, set)):
        return [json_ready(v) for v in value]
    return value


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(payload), handle, indent=2)


def load_existing(results_dir, resume):
    rows_path = results_dir / "detailed_results.csv"
    diag_path = results_dir / "diagnostics_subject_seed.csv"
    completed_path = results_dir / "completed_combinations.json"
    schedule_path = results_dir / "environment_schedules.json"
    rows = []
    diagnostics = []
    completed = set()
    schedules = {}
    if resume:
        if rows_path.exists() and rows_path.read_text(encoding="utf-8").strip():
            with rows_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        if diag_path.exists() and diag_path.read_text(encoding="utf-8").strip():
            with diag_path.open(newline="", encoding="utf-8") as handle:
                diagnostics = list(csv.DictReader(handle))
        if completed_path.exists():
            completed = set(json.loads(completed_path.read_text(encoding="utf-8")))
        if schedule_path.exists():
            schedules = json.loads(schedule_path.read_text(encoding="utf-8"))
    return rows, diagnostics, completed, schedules


def flush_outputs(results_dir, rows, diagnostics_rows, schedules, completed, manifest):
    write_csv(results_dir / "detailed_results.csv", rows)
    write_csv(results_dir / "diagnostics_subject_seed.csv", diagnostics_rows)
    write_json(results_dir / "environment_schedules.json", schedules)
    write_json(results_dir / "completed_combinations.json", sorted(completed))
    write_json(results_dir / "manifest.json", manifest)


def train_controller(simulators, train_subjects, test_subject, method, support_config, support_stats, seed, support_mode, schedules):
    policy_seed = stable_seed(seed, "training", method, support_mode, "policy")
    bandit = make_bandit(
        method,
        policy_seed,
        representation_seed=representation_seed_for(seed, test_subject, method),
    )
    for train_subject in train_subjects:
        for repeat_index in range(N_TRAIN_EPISODES):
            sched_key = f"{seed}|{train_subject}|train|{repeat_index}"
            schedule = schedules[sched_key]
            run_episode_collect(
                simulators[train_subject],
                support_config=support_config,
                support_stats=support_stats,
                diagnostics_enabled=False,
                schedule=schedule,
                bandit=bandit,
                update_bandit=True,
                policy_seed=stable_seed(seed, train_subject, method, support_mode, "train", repeat_index, "policy"),
            )
    if hasattr(bandit, "exploration_scale"):
        bandit.exploration_scale = EVAL_EXPLORATION
    return bandit


def run_final_experiment_v2(args, simulators):
    results_dir = Path(args.results_dir or Path("results") / f"final_experiment_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    results_dir.mkdir(parents=True, exist_ok=True)
    rows, diagnostics_rows, completed, schedules = load_existing(results_dir, args.resume)
    vector_cache = {}

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "environment": environment_info(),
        "simulator_dir": args.simulator_dir,
        "training_vector_dir": args.training_vector_dir,
        "subjects": list(simulators.keys()),
        "methods": args.methods,
        "support_modes": args.support_modes,
        "seeds": args.seeds,
        "evaluation_update_mode": args.evaluation_update_mode,
        "mirror_mode": args.mirror_mode,
        "rest_seed_mode": args.rest_seed_mode,
        "simulator_noise_enabled": args.simulator_noise_enabled,
        "hyperparameters": {
            "N_RFF_FEATURES": N_RFF_FEATURES,
            "BANDIT_KERNEL": BANDIT_KERNEL,
            "LENGTHSCALE": LENGTHSCALE,
            "PRIOR_VAR": PRIOR_VAR,
            "NOISE_VAR": NOISE_VAR,
            "TRAIN_EXPLORATION": TRAIN_EXPLORATION,
            "EVAL_EXPLORATION": EVAL_EXPLORATION,
            "VOLATILITY_WEIGHT": VOLATILITY_WEIGHT,
            "N_TRAIN_EPISODES": N_TRAIN_EPISODES,
            "ACTION_LOW": ACTION_LOW,
            "ACTION_HIGH": ACTION_HIGH,
            "ACTION_BINS": ACTION_BINS,
        },
        "notes": [
            "Support statistics are built from the nine non-held-out subjects only.",
            "Environment schedules are independent of method and support mode.",
            "Mirror trajectories are computed once per held-out subject, seed, and mirror mode, then reused.",
        ],
    }

    for seed in args.seeds:
        for subject in simulators:
            for repeat_index in range(N_TRAIN_EPISODES):
                key = f"{seed}|{subject}|train|{repeat_index}"
                schedules.setdefault(
                    key,
                    make_environment_schedule(
                        simulators[subject], seed, subject, "train", repeat_index, args.rest_seed_mode, args.simulator_noise_enabled
                    ),
                )
            eval_key = f"{seed}|{subject}|eval|0"
            schedules.setdefault(
                eval_key,
                make_environment_schedule(
                    simulators[subject], seed, subject, "eval", 0, args.rest_seed_mode, args.simulator_noise_enabled
                ),
            )

    mirror_cache = {}
    for seed in args.seeds:
        print(f"\nSeed {seed}")
        for test_subject in simulators:
            train_subjects = [subject for subject in simulators if subject != test_subject]
            print(f"  Held-out subject: {test_subject}")
            fold_support_config = support_config_for_mode("soft")
            support_stats, issues = build_fold_support_stats(
                train_subjects, args.training_vector_dir, fold_support_config, vector_cache
            )
            if support_stats is None and any(mode in {"soft", "hard"} for mode in args.support_modes):
                raise SystemExit("Cannot build fold support statistics:\n  " + "\n  ".join(issues))

            eval_schedule = schedules[f"{seed}|{test_subject}|eval|0"]
            mirror_key = (seed, test_subject, args.mirror_mode)
            if mirror_key not in mirror_cache:
                mirror_cache[mirror_key] = run_episode_collect(
                    simulators[test_subject],
                    support_config=support_config_for_mode("off"),
                    support_stats=support_stats,
                    diagnostics_enabled=True,
                    schedule=eval_schedule,
                    use_mirror=True,
                    update_bandit=False,
                    policy_seed=None,
                    mirror_mode=args.mirror_mode,
                )

            for support_mode in args.support_modes:
                support_config = support_config_for_mode(support_mode)
                mirror_metrics = mirror_cache[mirror_key]
                mirror_combo = combo_key(seed, test_subject, "mirror", support_mode, args.evaluation_update_mode, args.mirror_mode)
                if mirror_combo not in completed:
                    rows.append(
                        metric_row(
                            seed, test_subject, "mirror", support_mode, args.evaluation_update_mode,
                            args.mirror_mode, mirror_metrics, mirror_metrics, train_subjects, support_stats,
                            eval_schedule["environment_seed"], None,
                        )
                    )
                    diagnostics_rows.append(
                        diagnostic_row(seed, test_subject, "mirror", support_mode, args.evaluation_update_mode, args.mirror_mode, mirror_metrics)
                    )
                    completed.add(mirror_combo)

                for method in args.methods:
                    key = combo_key(seed, test_subject, method, support_mode, args.evaluation_update_mode, args.mirror_mode)
                    if key in completed:
                        print(f"    Skipping completed {method}/{support_mode}")
                        continue
                    print(f"    Running {method}/{support_mode}")
                    bandit = train_controller(
                        simulators, train_subjects, test_subject, method, support_config, support_stats, seed, support_mode, schedules
                    )
                    eval_bandit = copy.deepcopy(bandit)
                    policy_seed = stable_seed(seed, test_subject, method, support_mode, "eval", "policy")
                    metrics = run_episode_collect(
                        simulators[test_subject],
                        support_config=support_config,
                        support_stats=support_stats,
                        diagnostics_enabled=True,
                        schedule=eval_schedule,
                        bandit=eval_bandit,
                        update_bandit=args.evaluation_update_mode == "online",
                        policy_seed=policy_seed,
                        mirror_mode=args.mirror_mode,
                    )
                    rows.append(
                        metric_row(
                            seed, test_subject, method, support_mode, args.evaluation_update_mode,
                            args.mirror_mode, metrics, mirror_metrics, train_subjects, support_stats,
                            eval_schedule["environment_seed"], policy_seed,
                        )
                    )
                    diagnostics_rows.append(
                        diagnostic_row(seed, test_subject, method, support_mode, args.evaluation_update_mode, args.mirror_mode, metrics)
                    )
                    completed.add(key)
                    if args.checkpoint_every_fold:
                        flush_outputs(results_dir, rows, diagnostics_rows, schedules, completed, manifest)

    flush_outputs(results_dir, rows, diagnostics_rows, schedules, completed, manifest)
    return results_dir


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=None,
        help="Use the isolated final-rerun-v3 path when a config is supplied.",
    )
    parser.add_argument("--evaluation-update-mode", choices=EVALUATION_UPDATE_MODES, default="online")
    parser.add_argument("--mirror-mode", choices=MIRROR_MODES, default="bounded")
    parser.add_argument("--rest-seed-mode", choices=REST_SEED_MODES, default="balanced_permutation")
    parser.add_argument("--simulator-noise-enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every-fold", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--methods", nargs="+", choices=TRAINABLE_METHODS, default=None)
    parser.add_argument("--support-modes", nargs="+", choices=SUPPORT_MODES, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--simulator-dir", default=SIMULATOR_DIR)
    parser.add_argument("--training-vector-dir", default=TRAINING_VECTOR_DIR)
    parser.add_argument("--allow-dirty", action="store_true")
    return parser.parse_args()


def resolve_args(args):
    if args.quick:
        if args.methods is None:
            args.methods = ["rff_ts", "linear_ts"]
        if args.support_modes is None:
            args.support_modes = ["off", "soft"]
        if args.seeds is None:
            args.seeds = [42]
    args.methods = args.methods or ["rff_ts", "linear_ts"]
    args.support_modes = args.support_modes or SUPPORT_MODES.copy()
    args.seeds = args.seeds or EVAL_SEEDS.copy()
    if "mlp_boot_ts" in args.methods and not sklearn_available():
        print("WARNING: scikit-learn is unavailable; skipping mlp_boot_ts.")
        args.methods = [method for method in args.methods if method != "mlp_boot_ts"]
    return args


def main():
    args = parse_args()
    if args.config:
        from neurofeedback.final_rerun_v3 import run as run_final_rerun_v3

        if not args.results_dir:
            raise SystemExit("--results-dir is required with --config")
        run_final_rerun_v3(args)
        return
    args = resolve_args(args)
    simulators = load_simulators(
        SUBJECTS,
        args.simulator_dir,
        SIM_KERNEL,
        args.training_vector_dir,
        BLOCK_STEPS,
        LAG_DEPTH,
        warn_missing=True,
    )
    simulators = {subject: simulators[subject] for subject in SUBJECTS if subject in simulators}
    if args.quick:
        simulators = dict(list(simulators.items())[:2])
    if len(simulators) < 2:
        raise SystemExit("At least two simulators are required.")
    results_dir = run_final_experiment_v2(args, simulators)
    print(f"\nSaved V2 experiment outputs to: {results_dir}")


if __name__ == "__main__":
    main()
