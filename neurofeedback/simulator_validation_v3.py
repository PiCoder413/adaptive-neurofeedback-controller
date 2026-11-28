"""Versioned final-rerun-v3 simulator validation wrapper."""

import csv
import json
from pathlib import Path

from neurofeedback import validate_simulators as validation
from neurofeedback.v3_runtime import (
    finish_manifest,
    invoked_command,
    load_config,
    preflight_inputs,
    prepare_output_dir,
    write_json,
)


def read_csv(path):
    path = Path(path)
    if not path.is_file() or not path.read_text(encoding="utf-8").strip():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run(args):
    config, config_hash = load_config(args.config)
    subjects = list(config["subjects"][:1] if args.quick else config["subjects"])
    preflight = preflight_inputs(
        config,
        args.simulator_dir,
        args.training_vector_dir,
        subjects=(config["subjects"][:2] if args.quick else config["subjects"]),
        require_clean=not args.quick,
        allow_dirty=args.allow_dirty,
    )
    output, manifest = prepare_output_dir(
        args.output_dir,
        args.config,
        config_hash,
        preflight,
        invoked_command(),
        resume=args.resume,
    )
    manifest.update(
        {
            "subjects": subjects,
            "validation_scope": "simulator validation, separate from controller LOOCV",
            "models": [
                "persistence_lat_t",
                "linear_lag_autoregression",
                "validation_rq_gp_without_nf",
                "validation_rq_gp_with_nf",
                "saved_full_gp_with_nf",
            ],
            "recursive_rollout_transitions": 79,
            "recursive_rollout_reset_policy": "restore recorded lag context when chronological continuity breaks",
            "saved_gp_retrained": False,
            "quick_mode": bool(args.quick),
        }
    )
    one_step = read_csv(output / "one_step_metrics.csv") if args.resume else []
    rollout = read_csv(output / "rollout_metrics.csv") if args.resume else []
    completed_path = output / "completed_combinations.json"
    completed = (
        set(json.loads(completed_path.read_text(encoding="utf-8")))
        if args.resume and completed_path.is_file()
        else set()
    )
    failed = []
    try:
        for subject in subjects:
            if subject in completed:
                subject_rollout = [
                    row for row in rollout if row.get("subject") == subject
                ]
                if len(subject_rollout) != 1 or int(
                    subject_rollout[0]["rollout_horizon"]
                ) != 79:
                    raise ValueError(
                        f"resume refused: invalid completed rollout for {subject}"
                    )
                print(f"Skipping verified completed validation subject {subject}")
                continue
            print(f"Validating {subject}")
            rows, rolls, split = validation.validate_subject(
                subject,
                args.simulator_dir,
                args.training_vector_dir,
                args.quick,
            )
            one_step.extend(rows)
            rollout.extend(rolls)
            manifest.setdefault("split_manifests", []).append(split)
            completed.add(subject)
            validation.write_csv(output / "one_step_metrics.csv", one_step)
            validation.write_csv(output / "rollout_metrics.csv", rollout)
            write_json(output / "completed_combinations.json", sorted(completed))
            manifest["completed_combinations"] = sorted(completed)
            write_json(output / "manifest.json", manifest)
    except Exception as exc:
        failed.append({"error": str(exc)})
        manifest["failed_combinations"] = failed
        write_json(output / "manifest.json", manifest)
        raise

    split_manifests = manifest.get("split_manifests", [])
    subject_summary = validation.summarize_subjects(
        one_step, rollout, split_manifests
    )
    aggregate = validation.aggregate_rollout_metrics(rollout)
    validation.write_csv(output / "subject_summary.csv", subject_summary)
    validation.write_csv(output / "aggregate_summary.csv", [aggregate])
    validation.write_json(output / "aggregate_summary.json", aggregate)
    validation.write_json(
        output / "simulator_validation.json",
        {
            "experiment_version": config["experiment_version"],
            "metric_schema_version": config["metric_schema_version"],
            "config_sha256": config_hash,
            "one_step": one_step,
            "rollout": rollout,
            "subject_summary": subject_summary,
            "aggregate_summary": aggregate,
        },
    )
    validation.make_figures(output, one_step, rollout)
    old_source, old_aggregate = validation.read_old_rollout_aggregate(output)
    validation.write_rollout_fix_summary(
        output / "rollout_fix_summary.txt",
        aggregate,
        old_source,
        old_aggregate,
    )
    finish_manifest(output, manifest, completed, failed)
    print(f"Saved final-rerun-v3 simulator validation to: {output}")
