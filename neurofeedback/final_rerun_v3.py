"""Corrected, checkpointable final-rerun-v3 controller experiment."""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np

from neurofeedback import final_experiment_v2 as legacy
from neurofeedback.metrics_v3 import (
    downward_variation_comparison,
    episode_metrics_v3,
)
from neurofeedback.v3_runtime import (
    DEFAULT_CONFIG_PATH,
    EXPERIMENT_VERSION,
    METRIC_SCHEMA_VERSION,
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


TRACE_FILENAME = "evaluation_traces.csv"


def write_csv_atomic(path, rows):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if not rows:
        temporary.write_text("", encoding="utf-8")
    else:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    temporary.replace(path)


def read_csv_if_present(path):
    path = Path(path)
    if not path.is_file() or not path.read_text(encoding="utf-8").strip():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def combo_key(seed, subject, method, support_mode, evaluation_update_mode, mirror_mode):
    return "|".join(
        map(
            str,
            [
                seed,
                subject,
                method,
                support_mode,
                evaluation_update_mode,
                mirror_mode,
            ],
        )
    )


def row_combo_key(row):
    return combo_key(
        row["seed"],
        row["test_subject"],
        row["method"],
        row["support_mode"],
        row["evaluation_update_mode"],
        row["mirror_mode"],
    )


def apply_v3_metrics(result, config):
    diagnostics = result["diagnostics"]
    calculated = episode_metrics_v3(
        result["trajectory"],
        result["blocks"],
        diagnostics["initial_laterality_per_block"],
        n_blocks=config["n_blocks"],
        block_steps=config["block_steps"],
    )
    result.update(calculated)
    return result


def run_episode(config, *args, **kwargs):
    return apply_v3_metrics(legacy.run_episode_collect(*args, **kwargs), config)


def metric_row(
    metadata,
    metrics,
    mirror_metrics,
    train_subjects,
    support_stats,
    config,
):
    comparison = downward_variation_comparison(
        metrics["trajectory"],
        metrics["diagnostics"]["initial_laterality_per_block"],
        mirror_metrics["trajectory"],
        mirror_metrics["diagnostics"]["initial_laterality_per_block"],
        n_blocks=config["n_blocks"],
        block_steps=config["block_steps"],
    )
    row = {
        **metadata,
        "slope": metrics["slope"],
        "mirror_slope": mirror_metrics["slope"],
        "slope_improvement": metrics["slope"] - mirror_metrics["slope"],
        "mean_laterality": metrics["mean_laterality"],
        "mirror_mean_laterality": mirror_metrics["mean_laterality"],
        "mean_laterality_improvement": (
            metrics["mean_laterality"] - mirror_metrics["mean_laterality"]
        ),
        "final_laterality": metrics["final_laterality"],
        "mirror_final_laterality": mirror_metrics["final_laterality"],
        "final_laterality_improvement": (
            metrics["final_laterality"] - mirror_metrics["final_laterality"]
        ),
        "n_train_subjects": len(train_subjects),
        "train_repeats": config["training_episodes_per_nonheldout_subject"],
        "support_stats_n_samples": support_stats["n_samples"] if support_stats else 0,
        **comparison,
    }
    row["slope_win"] = bool(row["slope_improvement"] > 0)
    row["mean_laterality_win"] = bool(row["mean_laterality_improvement"] > 0)
    row["final_laterality_win"] = bool(row["final_laterality_improvement"] > 0)
    return row


def diagnostic_row(metadata, metrics):
    row = dict(metadata)
    row.update(metrics["diagnostics"]["summary"])
    return row


def trace_rows(metadata, metrics, schedule):
    diagnostics = metrics["diagnostics"]
    initial = diagnostics["initial_laterality_per_block"]
    rows = []
    for step in diagnostics["steps"]:
        row = {
            **metadata,
            "block_index": int(step["block_index"]),
            "step_index": int(step["step_index"]),
            "initial_block_laterality": float(initial[int(step["block_index"])]),
            "lat_prev": float(step["lat_prev"]),
            "lat_next": float(step["lat_next"]),
            "nf_action": float(step["nf_action"]),
            "base_reward": step.get("base_reward", np.nan),
            "final_reward": step.get("final_reward", step.get("reward", np.nan)),
            "simulator_noise": float(step.get("noise", 0.0)),
            "environment_seed": schedule["environment_seed"],
            "policy_seed": metadata.get("policy_seed"),
            "representation_seed": metadata.get("representation_seed"),
        }
        for key, value in step.items():
            if key not in row and key not in {"reward", "noise"}:
                row[key] = value
        rows.append(row)
    return rows


def metadata_for(manifest, seed, subject, method, support_mode, eval_mode, mirror_mode,
                 environment_seed, policy_seed, representation_seed):
    return {
        "experiment_version": EXPERIMENT_VERSION,
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "config_sha256": manifest["config_sha256"],
        "git_commit": manifest["git_commit"],
        "run_id": manifest["run_id"],
        "created_timestamp": manifest["created_timestamp"],
        "seed": seed,
        "test_subject": subject,
        "method": method,
        "support_mode": support_mode,
        "evaluation_update_mode": eval_mode,
        "mirror_mode": mirror_mode,
        "environment_seed": environment_seed,
        "policy_seed": policy_seed,
        "representation_seed": representation_seed,
    }


def validate_resume_rows(rows, diagnostics, traces, completed, block_steps, n_blocks):
    row_counts = {}
    diagnostic_counts = {}
    trace_counts = {}
    for row in rows:
        key = row_combo_key(row)
        row_counts[key] = row_counts.get(key, 0) + 1
    for row in traces:
        key = row_combo_key(row)
        trace_counts[key] = trace_counts.get(key, 0) + 1
    for row in diagnostics:
        key = row_combo_key(row)
        diagnostic_counts[key] = diagnostic_counts.get(key, 0) + 1
    expected_trace_rows = int(block_steps) * int(n_blocks)
    for key in completed:
        if row_counts.get(key) != 1:
            raise ValueError(f"resume refused: completed combination {key} has invalid row count")
        if diagnostic_counts.get(key) != 1:
            raise ValueError(
                f"resume refused: completed combination {key} has invalid diagnostic count"
            )
        if trace_counts.get(key) != expected_trace_rows:
            raise ValueError(
                f"resume refused: completed combination {key} has "
                f"{trace_counts.get(key, 0)} trace rows"
            )
    if any(count > 1 for count in row_counts.values()):
        raise ValueError("resume refused: duplicate detailed-result combinations")


def remove_incomplete_combo(rows, diagnostics, traces, key):
    return (
        [row for row in rows if row_combo_key(row) != key],
        [row for row in diagnostics if row_combo_key(row) != key],
        [row for row in traces if row_combo_key(row) != key],
    )


def flush(output, rows, diagnostics, traces, schedules, completed, manifest):
    manifest["completed_combinations"] = sorted(completed)
    write_csv_atomic(output / "detailed_results.csv", rows)
    write_csv_atomic(output / "diagnostics_subject_seed.csv", diagnostics)
    write_csv_atomic(output / TRACE_FILENAME, traces)
    write_json(output / "environment_schedules.json", schedules)
    write_json(output / "completed_combinations.json", sorted(completed))
    write_json(output / "manifest.json", manifest)


def run(args):
    config, config_hash = load_config(args.config)
    configure_experiment_module(legacy, config)
    methods = args.methods or list(config["methods"])
    support_modes = args.support_modes or list(config["support_modes"])
    seeds = args.seeds or list(config["seeds"])
    if not set(methods).issubset(config["methods"]) or "mlp_boot_ts" in methods:
        raise ValueError("v3 methods are restricted to rff_ts and linear_ts")
    if not set(support_modes).issubset(config["support_modes"]):
        raise ValueError("requested support mode is outside the frozen v3 configuration")
    if not set(seeds).issubset(config["seeds"]):
        raise ValueError("requested seed is outside the frozen v3 configuration")

    subjects = list(config["subjects"][:2] if args.quick else config["subjects"])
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
            "methods": methods,
            "support_modes": support_modes,
            "seeds": seeds,
            "evaluation_update_mode": config["evaluation_update_mode"],
            "mirror_mode": "bounded",
            "rest_seed_mode": config["rest_seed_mode"],
            "simulator_noise_enabled": config["simulator_noise_enabled"],
            "quick_mode": bool(args.quick),
            "trace_file": TRACE_FILENAME,
        }
    )

    rows = read_csv_if_present(output / "detailed_results.csv") if args.resume else []
    diagnostics = (
        read_csv_if_present(output / "diagnostics_subject_seed.csv") if args.resume else []
    )
    traces = read_csv_if_present(output / TRACE_FILENAME) if args.resume else []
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
    validate_resume_rows(
        rows,
        diagnostics,
        traces,
        completed,
        config["block_steps"],
        config["n_blocks"],
    )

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
        raise ValueError("loaded simulator IDs do not match the preflight subject list")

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

    failed = []
    current_key = None
    vector_cache = {}
    mirror_cache = {}
    try:
        for seed in seeds:
            for test_subject in subjects:
                train_subjects = [subject for subject in subjects if subject != test_subject]
                fold_config = support_config(config, "soft")
                support_stats, issues = legacy.build_fold_support_stats(
                    train_subjects,
                    args.training_vector_dir,
                    fold_config,
                    vector_cache,
                )
                if support_stats is None and any(
                    mode in {"soft", "hard"} for mode in support_modes
                ):
                    raise ValueError("cannot build fold support statistics: " + "; ".join(issues))
                schedule = schedules[f"{seed}|{test_subject}|eval|0"]
                mirror_key = (seed, test_subject)
                if mirror_key not in mirror_cache:
                    mirror_cache[mirror_key] = run_episode(
                        config,
                        simulators[test_subject],
                        support_config=support_config(config, "off"),
                        support_stats=support_stats,
                        diagnostics_enabled=True,
                        schedule=schedule,
                        use_mirror=True,
                        update_bandit=False,
                        policy_seed=None,
                        mirror_mode="bounded",
                    )
                mirror_metrics = mirror_cache[mirror_key]

                for support_mode in support_modes:
                    mirror_combo = combo_key(
                        seed,
                        test_subject,
                        "mirror",
                        support_mode,
                        config["evaluation_update_mode"],
                        "bounded",
                    )
                    current_key = mirror_combo
                    if mirror_combo not in completed:
                        rows, diagnostics, traces = remove_incomplete_combo(
                            rows, diagnostics, traces, mirror_combo
                        )
                        mirror_meta = metadata_for(
                            manifest,
                            seed,
                            test_subject,
                            "mirror",
                            support_mode,
                            config["evaluation_update_mode"],
                            "bounded",
                            schedule["environment_seed"],
                            None,
                            None,
                        )
                        rows.append(
                            metric_row(
                                mirror_meta,
                                mirror_metrics,
                                mirror_metrics,
                                train_subjects,
                                support_stats,
                                config,
                            )
                        )
                        diagnostics.append(diagnostic_row(mirror_meta, mirror_metrics))
                        traces.extend(trace_rows(mirror_meta, mirror_metrics, schedule))
                        completed.add(mirror_combo)

                    for method in methods:
                        key = combo_key(
                            seed,
                            test_subject,
                            method,
                            support_mode,
                            config["evaluation_update_mode"],
                            "bounded",
                        )
                        current_key = key
                        if key in completed:
                            print(f"Skipping verified completed combination {key}")
                            continue
                        rows, diagnostics, traces = remove_incomplete_combo(
                            rows, diagnostics, traces, key
                        )
                        print(f"Running {key}")
                        bandit = legacy.train_controller(
                            simulators,
                            train_subjects,
                            test_subject,
                            method,
                            support_config(config, support_mode),
                            support_stats,
                            seed,
                            support_mode,
                            schedules,
                        )
                        policy_seed = legacy.stable_seed(
                            seed,
                            test_subject,
                            method,
                            support_mode,
                            "eval",
                            "policy",
                        )
                        representation_seed = (
                            legacy.representation_seed_for(seed, test_subject, method)
                            if method == "rff_ts"
                            else None
                        )
                        metrics = run_episode(
                            config,
                            simulators[test_subject],
                            support_config=support_config(config, support_mode),
                            support_stats=support_stats,
                            diagnostics_enabled=True,
                            schedule=schedule,
                            bandit=copy.deepcopy(bandit),
                            update_bandit=config["evaluation_update_mode"] == "online",
                            policy_seed=policy_seed,
                            mirror_mode="bounded",
                        )
                        meta = metadata_for(
                            manifest,
                            seed,
                            test_subject,
                            method,
                            support_mode,
                            config["evaluation_update_mode"],
                            "bounded",
                            schedule["environment_seed"],
                            policy_seed,
                            representation_seed,
                        )
                        rows.append(
                            metric_row(
                                meta,
                                metrics,
                                mirror_metrics,
                                train_subjects,
                                support_stats,
                                config,
                            )
                        )
                        diagnostics.append(diagnostic_row(meta, metrics))
                        traces.extend(trace_rows(meta, metrics, schedule))
                        completed.add(key)
                        flush(
                            output,
                            rows,
                            diagnostics,
                            traces,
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
        flush(output, rows, diagnostics, traces, schedules, completed, manifest)
        raise

    flush(output, rows, diagnostics, traces, schedules, completed, manifest)
    finish_manifest(output, manifest, completed, failed)
    print(f"Saved final-rerun-v3 package to: {output}")
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--methods", nargs="+", choices=["rff_ts", "linear_ts"])
    parser.add_argument("--support-modes", nargs="+", choices=["off", "soft", "hard"])
    parser.add_argument("--seeds", nargs="+", type=int)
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
