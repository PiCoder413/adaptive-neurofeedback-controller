"""Previous adaptation runner and compatibility entry point for V3."""

import argparse
import copy
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from neurofeedback import final_experiment_v2 as exp
from legacy.aggregate_results_v2 import aggregate_subject_level


METHODS = ["rff_ts", "linear_ts"]


def combo_key(seed, test_subject, method):
    return f"{seed}|{test_subject}|{method}"


def read_existing(results_dir, resume):
    rows_path = results_dir / "adaptation_detailed_results.csv"
    completed_path = results_dir / "completed_combinations.json"
    rows = []
    completed = set()
    if resume:
        if rows_path.exists() and rows_path.read_text(encoding="utf-8").strip():
            with rows_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        if completed_path.exists():
            completed = set(json.loads(completed_path.read_text(encoding="utf-8")))
    return rows, completed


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
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_ready(v) for v in value]
    return value


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(payload), handle, indent=2)


def diagnostic_prefix(metrics, prefix):
    summary = metrics.get("diagnostics", {}).get("summary", {})
    return {
        f"{prefix}_mean_ood_score": summary.get("mean_ood_score", np.nan),
        f"{prefix}_pct_action_support_violation": summary.get("pct_action_support_violation", np.nan),
        f"{prefix}_pct_saturated": summary.get("pct_saturated", np.nan),
    }


def row_for(seed, test_subject, method, frozen, online, schedule, policy_seed):
    row = {
        "seed": seed,
        "test_subject": test_subject,
        "subject": test_subject,
        "method": method,
        "support_mode": "soft",
        "evaluation_update_mode": "online_minus_frozen",
        "mirror_mode": "bounded",
        "environment_seed": schedule["environment_seed"],
        "policy_seed": policy_seed,
    }
    for metric in ["mean_laterality", "slope", "downward_volatility", "final_laterality"]:
        row[f"frozen_{metric}"] = frozen[metric]
        row[f"online_{metric}"] = online[metric]
        row[f"{metric}_adaptation_effect"] = online[metric] - frozen[metric]
    row["slope_improvement"] = row["slope_adaptation_effect"]
    row["mean_laterality_improvement"] = row["mean_laterality_adaptation_effect"]
    row["downward_vol_improvement"] = row["downward_volatility_adaptation_effect"]
    row["final_laterality_improvement"] = row["final_laterality_adaptation_effect"]
    row.update(diagnostic_prefix(frozen, "frozen"))
    row.update(diagnostic_prefix(online, "online"))
    return row


def differential_rows(rows):
    grouped = {}
    for row in rows:
        key = (row["seed"], row["test_subject"])
        grouped.setdefault(key, {})[row["method"]] = row
    out = []
    for (seed, subject), methods in grouped.items():
        if not all(method in methods for method in METHODS):
            continue
        row = {
            "seed": seed,
            "test_subject": subject,
            "subject": subject,
            "method": "rff_minus_linear_adaptation",
            "support_mode": "soft",
            "evaluation_update_mode": "differential_adaptation",
            "mirror_mode": "bounded",
        }
        for metric in ["mean_laterality", "slope", "downward_volatility", "final_laterality"]:
            rff_gain = float(methods["rff_ts"][f"{metric}_adaptation_effect"])
            linear_gain = float(methods["linear_ts"][f"{metric}_adaptation_effect"])
            row[f"adaptation_gain_rff_{metric}"] = rff_gain
            row[f"adaptation_gain_linear_{metric}"] = linear_gain
            row[f"differential_adaptation_{metric}"] = rff_gain - linear_gain
        row["slope_improvement"] = row["differential_adaptation_slope"]
        row["mean_laterality_improvement"] = row["differential_adaptation_mean_laterality"]
        row["downward_vol_improvement"] = row["differential_adaptation_downward_volatility"]
        row["final_laterality_improvement"] = row["differential_adaptation_final_laterality"]
        out.append(row)
    return out


def flush(results_dir, rows, completed, schedules, manifest):
    write_csv(results_dir / "adaptation_detailed_results.csv", rows)
    diff = differential_rows(rows)
    write_csv(results_dir / "differential_adaptation.csv", diff)
    subject_rows, summary_rows, seed_var = aggregate_subject_level(rows + diff)
    write_csv(results_dir / "subject_level_results.csv", subject_rows)
    write_csv(results_dir / "summary_subject_level.csv", summary_rows)
    write_csv(results_dir / "seed_level_variability.csv", seed_var)
    write_json(results_dir / "summary_subject_level.json", summary_rows)
    write_json(results_dir / "environment_schedules.json", schedules)
    write_json(results_dir / "completed_combinations.json", sorted(completed))
    write_json(results_dir / "manifest.json", manifest)


def run(args):
    if args.seeds is None:
        args.seeds = [42] if args.quick else exp.EVAL_SEEDS.copy()
    results_dir = Path(args.results_dir or Path("results") / f"adaptation_ablation_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    results_dir.mkdir(parents=True, exist_ok=True)
    rows, completed = read_existing(results_dir, args.resume)

    simulators = exp.load_simulators(
        exp.SUBJECTS,
        args.simulator_dir,
        exp.SIM_KERNEL,
        args.training_vector_dir,
        exp.BLOCK_STEPS,
        exp.LAG_DEPTH,
        warn_missing=True,
    )
    simulators = {subject: simulators[subject] for subject in exp.SUBJECTS if subject in simulators}
    if args.quick:
        simulators = dict(list(simulators.items())[:2])
    if len(simulators) < 2:
        raise SystemExit("At least two simulators are required.")

    schedules = {}
    for seed in args.seeds:
        for subject in simulators:
            for repeat_index in range(exp.N_TRAIN_EPISODES):
                schedules[f"{seed}|{subject}|train|{repeat_index}"] = exp.make_environment_schedule(
                    simulators[subject], seed, subject, "train", repeat_index, "balanced_permutation", True
                )
            schedules[f"{seed}|{subject}|eval|0"] = exp.make_environment_schedule(
                simulators[subject], seed, subject, "eval", 0, "balanced_permutation", True
            )

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "methods": METHODS,
        "support_modes": ["soft"],
        "mirror_mode": "bounded",
        "rest_seed_mode": "balanced_permutation",
        "notes": [
            "One trained controller is deep-copied before held-out evaluation.",
            "Frozen and online copies use the same environment schedule and policy seed.",
        ],
    }
    vector_cache = {}
    for seed in args.seeds:
        for test_subject in simulators:
            train_subjects = [subject for subject in simulators if subject != test_subject]
            support_config = exp.support_config_for_mode("soft")
            support_stats, issues = exp.build_fold_support_stats(train_subjects, args.training_vector_dir, support_config, vector_cache)
            if support_stats is None:
                raise SystemExit("Cannot build fold support statistics:\n  " + "\n  ".join(issues))
            schedule = schedules[f"{seed}|{test_subject}|eval|0"]
            for method in METHODS:
                key = combo_key(seed, test_subject, method)
                if key in completed:
                    print(f"Skipping completed {key}")
                    continue
                print(f"Running adaptation ablation: seed={seed} subject={test_subject} method={method}")
                trained = exp.train_controller(simulators, train_subjects, test_subject, method, support_config, support_stats, seed, "soft", schedules)
                frozen_bandit = copy.deepcopy(trained)
                online_bandit = copy.deepcopy(trained)
                policy_seed = exp.stable_seed(seed, test_subject, method, "soft", "adaptation", "policy")
                frozen = exp.run_episode_collect(
                    simulators[test_subject],
                    support_config,
                    support_stats,
                    True,
                    schedule,
                    bandit=frozen_bandit,
                    update_bandit=False,
                    policy_seed=policy_seed,
                    mirror_mode="bounded",
                )
                online = exp.run_episode_collect(
                    simulators[test_subject],
                    support_config,
                    support_stats,
                    True,
                    schedule,
                    bandit=online_bandit,
                    update_bandit=True,
                    policy_seed=policy_seed,
                    mirror_mode="bounded",
                )
                rows.append(row_for(seed, test_subject, method, frozen, online, schedule, policy_seed))
                completed.add(key)
                flush(results_dir, rows, completed, schedules, manifest)
    flush(results_dir, rows, completed, schedules, manifest)
    print(f"Saved adaptation ablation outputs to: {results_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=None,
        help="Use the isolated final-rerun-v3 adaptation path.",
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--simulator-dir", default=exp.SIMULATOR_DIR)
    parser.add_argument("--training-vector-dir", default=exp.TRAINING_VECTOR_DIR)
    parser.add_argument("--allow-dirty", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.config:
        from neurofeedback.adaptation_rerun_v3 import run as run_adaptation_v3

        if not args.results_dir:
            raise SystemExit("--results-dir is required with --config")
        run_adaptation_v3(args)
        return
    run(args)


if __name__ == "__main__":
    main()
