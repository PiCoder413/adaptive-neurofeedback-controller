"""Final-rerun-v3 paired frozen-versus-online adaptation runner."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from neurofeedback import final_experiment_v2 as legacy
from neurofeedback.final_rerun_v3 import (
    apply_v3_metrics,
    diagnostic_row,
    metadata_for,
    read_csv_if_present,
    trace_rows,
    write_csv_atomic,
)
from neurofeedback.v3_runtime import (
    DEFAULT_CONFIG_PATH,
    configure_experiment_module,
    finish_manifest,
    invoked_command,
    load_config,
    preflight_inputs,
    prepare_output_dir,
    support_config,
    utc_now,
    write_json,
)


def pair_key(seed, subject, method, support_mode):
    return f"{seed}|{subject}|{method}|{support_mode}|online-vs-frozen"


def comparison_row(manifest, seed, subject, method, frozen, online, schedule,
                   policy_seed, representation_seed, support_mode):
    row = metadata_for(
        manifest,
        seed,
        subject,
        method,
        support_mode,
        "online_minus_frozen",
        "bounded",
        schedule["environment_seed"],
        policy_seed,
        representation_seed,
    )
    for metric in ("mean_laterality", "slope", "final_laterality"):
        row[f"frozen_{metric}"] = frozen[metric]
        row[f"online_{metric}"] = online[metric]
        row[f"{metric}_improvement"] = online[metric] - frozen[metric]
    row["frozen_downward_variation"] = frozen["downward_variation"]
    row["online_downward_variation"] = online["downward_variation"]
    row["downward_variation_improvement"] = (
        frozen["downward_variation"] - online["downward_variation"]
    )
    row["downward_variation_win"] = bool(row["downward_variation_improvement"] > 0)
    return row


def evaluation_row(metadata, metrics):
    return {
        **metadata,
        "mean_laterality": metrics["mean_laterality"],
        "slope": metrics["slope"],
        "final_laterality": metrics["final_laterality"],
        "downward_variation": metrics["downward_variation"],
    }


def posterior_state(bandit):
    mean = np.asarray(getattr(bandit, "mu", []), dtype=float)
    covariance = np.asarray(getattr(bandit, "Sigma", []), dtype=float)
    diagonal = np.diag(covariance) if covariance.ndim == 2 else np.asarray([])
    return {"mean": mean, "covariance_diagonal": diagonal}


def posterior_snapshot(metadata, before, after):
    return {
        **metadata,
        "mean_before": before["mean"].tolist(),
        "mean_after": after["mean"].tolist(),
        "covariance_diagonal_before": before["covariance_diagonal"].tolist(),
        "covariance_diagonal_after": after["covariance_diagonal"].tolist(),
        "mean_change_norm": float(np.linalg.norm(after["mean"] - before["mean"])),
        "covariance_change_norm": float(
            np.linalg.norm(
                after["covariance_diagonal"] - before["covariance_diagonal"]
            )
        ),
    }


def flush(output, comparisons, evaluations, diagnostics, traces, snapshots,
          schedules, completed, manifest):
    manifest["completed_combinations"] = sorted(completed)
    write_csv_atomic(output / "adaptation_detailed_results.csv", comparisons)
    write_csv_atomic(output / "evaluation_metrics.csv", evaluations)
    write_csv_atomic(output / "diagnostics_subject_seed.csv", diagnostics)
    write_csv_atomic(output / "evaluation_traces.csv", traces)
    write_json(output / "posterior_snapshots.json", snapshots)
    write_json(output / "environment_schedules.json", schedules)
    write_json(output / "completed_combinations.json", sorted(completed))
    write_json(output / "manifest.json", manifest)


def run(args):
    config, config_hash = load_config(args.config)
    configure_experiment_module(legacy, config)
    adaptation_support_mode = config["adaptation_support_mode"]
    subjects = list(config["subjects"][:2] if args.quick else config["subjects"])
    seeds = [config["seeds"][0]] if args.quick else list(config["seeds"])
    preflight = preflight_inputs(
        config,
        args.simulator_dir,
        args.training_vector_dir,
        subjects=subjects,
        require_clean=not args.quick,
        allow_dirty=args.allow_dirty,
    )
    output, manifest = prepare_output_dir(
        args.results_dir,
        args.config,
        config_hash,
        preflight,
        invoked_command(),
        resume=args.resume,
    )
    manifest.update(
        {
            "subjects": subjects,
            "seeds": seeds,
            "methods": list(config["methods"]),
            "support_modes": [adaptation_support_mode],
            "adaptation_modes": list(config["adaptation_modes"]),
            "paired_schedules": True,
            "quick_mode": bool(args.quick),
        }
    )

    comparisons = (
        read_csv_if_present(output / "adaptation_detailed_results.csv")
        if args.resume
        else []
    )
    evaluations = (
        read_csv_if_present(output / "evaluation_metrics.csv") if args.resume else []
    )
    diagnostics = (
        read_csv_if_present(output / "diagnostics_subject_seed.csv")
        if args.resume
        else []
    )
    traces = read_csv_if_present(output / "evaluation_traces.csv") if args.resume else []
    snapshots_path = output / "posterior_snapshots.json"
    snapshots = (
        json.loads(snapshots_path.read_text(encoding="utf-8"))
        if args.resume and snapshots_path.is_file()
        else []
    )
    completed_path = output / "completed_combinations.json"
    completed = (
        set(json.loads(completed_path.read_text(encoding="utf-8")))
        if args.resume and completed_path.is_file()
        else set()
    )
    schedule_path = output / "environment_schedules.json"
    schedules = (
        json.loads(schedule_path.read_text(encoding="utf-8"))
        if args.resume and schedule_path.is_file()
        else {}
    )

    expected_steps = int(config["n_blocks"]) * int(config["block_steps"])
    for key in completed:
        seed, subject, method, _, _ = key.split("|")
        matches = [
            row
            for row in comparisons
            if str(row["seed"]) == seed
            and row["test_subject"] == subject
            and row["method"] == method
        ]
        if len(matches) != 1:
            raise ValueError(f"resume refused: invalid comparison rows for {key}")
        evaluation_count = sum(
            str(row["seed"]) == seed
            and row["test_subject"] == subject
            and row["method"] == method
            for row in evaluations
        )
        diagnostic_count = sum(
            str(row["seed"]) == seed
            and row["test_subject"] == subject
            and row["method"] == method
            for row in diagnostics
        )
        if evaluation_count != 2 or diagnostic_count != 2:
            raise ValueError(f"resume refused: invalid mode summaries for {key}")
        snapshot_count = sum(
            str(row["seed"]) == seed
            and row["test_subject"] == subject
            and row["method"] == method
            for row in snapshots
        )
        if snapshot_count != 2:
            raise ValueError(f"resume refused: invalid posterior snapshots for {key}")
        for mode in config["adaptation_modes"]:
            count = sum(
                str(row["seed"]) == seed
                and row["test_subject"] == subject
                and row["method"] == method
                and row["evaluation_update_mode"] == mode
                for row in traces
            )
            if count != expected_steps:
                raise ValueError(f"resume refused: invalid {mode} trace rows for {key}")

    simulators = legacy.load_simulators(
        subjects,
        args.simulator_dir,
        config["simulator_kernel"],
        args.training_vector_dir,
        config["block_steps"],
        config["lag_depth"],
        warn_missing=True,
    )
    if list(simulators) != subjects:
        raise ValueError("loaded simulator IDs do not match preflight")
    for seed in seeds:
        for subject in subjects:
            for repeat_index in range(config["training_episodes_per_nonheldout_subject"]):
                key = f"{seed}|{subject}|train|{repeat_index}"
                schedules.setdefault(
                    key,
                    legacy.make_environment_schedule(
                        simulators[subject],
                        seed,
                        subject,
                        "train",
                        repeat_index,
                        config["rest_seed_mode"],
                        config["simulator_noise_enabled"],
                    ),
                )
            key = f"{seed}|{subject}|eval|0"
            schedules.setdefault(
                key,
                legacy.make_environment_schedule(
                    simulators[subject],
                    seed,
                    subject,
                    "eval",
                    0,
                    config["rest_seed_mode"],
                    config["simulator_noise_enabled"],
                ),
            )

    vector_cache = {}
    failed = []
    current_key = None
    try:
        for seed in seeds:
            for test_subject in subjects:
                train_subjects = [subject for subject in subjects if subject != test_subject]
                stats, issues = legacy.build_fold_support_stats(
                    train_subjects,
                    args.training_vector_dir,
                    support_config(config, adaptation_support_mode),
                    vector_cache,
                )
                if stats is None:
                    raise ValueError("cannot build support statistics: " + "; ".join(issues))
                schedule = schedules[f"{seed}|{test_subject}|eval|0"]
                for method in config["methods"]:
                    key = pair_key(seed, test_subject, method, adaptation_support_mode)
                    current_key = key
                    if key in completed:
                        print(f"Skipping verified completed adaptation pair {key}")
                        continue
                    comparisons = [
                        row
                        for row in comparisons
                        if not (
                            str(row["seed"]) == str(seed)
                            and row["test_subject"] == test_subject
                            and row["method"] == method
                        )
                    ]
                    evaluations = [
                        row
                        for row in evaluations
                        if not (
                            str(row["seed"]) == str(seed)
                            and row["test_subject"] == test_subject
                            and row["method"] == method
                        )
                    ]
                    diagnostics = [
                        row
                        for row in diagnostics
                        if not (
                            str(row["seed"]) == str(seed)
                            and row["test_subject"] == test_subject
                            and row["method"] == method
                        )
                    ]
                    traces = [
                        row
                        for row in traces
                        if not (
                            str(row["seed"]) == str(seed)
                            and row["test_subject"] == test_subject
                            and row["method"] == method
                        )
                    ]
                    snapshots = [
                        row
                        for row in snapshots
                        if not (
                            str(row["seed"]) == str(seed)
                            and row["test_subject"] == test_subject
                            and row["method"] == method
                        )
                    ]
                    print(f"Running adaptation pair {key}")
                    trained = legacy.train_controller(
                        simulators,
                        train_subjects,
                        test_subject,
                        method,
                        support_config(config, adaptation_support_mode),
                        stats,
                        seed,
                        adaptation_support_mode,
                        schedules,
                    )
                    policy_seed = legacy.stable_seed(
                        seed,
                        test_subject,
                        method,
                        adaptation_support_mode,
                        "adaptation",
                        "policy",
                    )
                    representation_seed = (
                        legacy.representation_seed_for(seed, test_subject, method)
                        if method == "rff_ts"
                        else None
                    )
                    results = {}
                    for mode, update in (("frozen", False), ("online", True)):
                        evaluation_bandit = copy.deepcopy(trained)
                        before = posterior_state(evaluation_bandit)
                        result = legacy.run_episode_collect(
                            simulators[test_subject],
                            support_config(config, adaptation_support_mode),
                            stats,
                            True,
                            schedule,
                            bandit=evaluation_bandit,
                            update_bandit=update,
                            policy_seed=policy_seed,
                            mirror_mode="bounded",
                        )
                        result = apply_v3_metrics(result, config)
                        meta = metadata_for(
                            manifest,
                            seed,
                            test_subject,
                            method,
                            adaptation_support_mode,
                            mode,
                            "bounded",
                            schedule["environment_seed"],
                            policy_seed,
                            representation_seed,
                        )
                        results[mode] = result
                        evaluations.append(evaluation_row(meta, result))
                        diagnostics.append(diagnostic_row(meta, result))
                        traces.extend(trace_rows(meta, result, schedule))
                        snapshots.append(
                            posterior_snapshot(
                                meta,
                                before,
                                posterior_state(evaluation_bandit),
                            )
                        )
                    comparisons.append(
                        comparison_row(
                            manifest,
                            seed,
                            test_subject,
                            method,
                            results["frozen"],
                            results["online"],
                            schedule,
                            policy_seed,
                            representation_seed,
                            adaptation_support_mode,
                        )
                    )
                    completed.add(key)
                    flush(
                        output,
                        comparisons,
                        evaluations,
                        diagnostics,
                        traces,
                        snapshots,
                        schedules,
                        completed,
                        manifest,
                    )
    except Exception as exc:
        failed.append(
            {
                "timestamp": utc_now(),
                "combination": current_key,
                "error": str(exc),
            }
        )
        manifest["failed_combinations"] = failed
        manifest["status"] = "interrupted"
        flush(
            output,
            comparisons,
            evaluations,
            diagnostics,
            traces,
            snapshots,
            schedules,
            completed,
            manifest,
        )
        raise

    flush(
        output,
        comparisons,
        evaluations,
        diagnostics,
        traces,
        snapshots,
        schedules,
        completed,
        manifest,
    )
    finish_manifest(output, manifest, completed, failed)
    print(f"Saved final-rerun-v3 adaptation package to: {output}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--simulator-dir", required=True)
    parser.add_argument("--training-vector-dir", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    return parser.parse_args(argv)


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
