"""Aggregate final-rerun-v3 rows at the subject level with influence analysis."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from neurofeedback.final_rerun_v3 import write_csv_atomic
from neurofeedback.v3_runtime import (
    DEFAULT_CONFIG_PATH,
    EXPERIMENT_VERSION,
    METRIC_SCHEMA_VERSION,
    git_state,
    invoked_command,
    load_config,
    package_versions,
    sha256_file,
    utc_now,
    validate_output_path,
    write_json,
)


METRICS = [
    "mean_laterality_improvement",
    "downward_variation_improvement",
    "slope_improvement",
    "final_laterality_improvement",
]


def read_rows(paths):
    rows = []
    for path in paths:
        with Path(path).open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def finite(values):
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]


def bootstrap_ci(values, resamples, seed, percentile_method):
    values = finite(values)
    if not len(values):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.asarray(
        [
            np.mean(rng.choice(values, size=len(values), replace=True))
            for _ in range(int(resamples))
        ]
    )
    return (
        float(np.percentile(means, 2.5, method=percentile_method)),
        float(np.percentile(means, 97.5, method=percentile_method)),
    )


def group_key(row):
    return (
        row["method"],
        row["support_mode"],
        row["evaluation_update_mode"],
        row["mirror_mode"],
    )


def aggregate(rows, config):
    seed_groups = defaultdict(list)
    for row in rows:
        if row["method"] == "mirror":
            continue
        key = (row["test_subject"], *group_key(row))
        seed_groups[key].append(row)

    subject_rows = []
    for key, group in sorted(seed_groups.items()):
        subject, method, support_mode, update_mode, mirror_mode = key
        out = {
            "experiment_version": EXPERIMENT_VERSION,
            "metric_schema_version": METRIC_SCHEMA_VERSION,
            "config_sha256": group[0]["config_sha256"],
            "subject": subject,
            "method": method,
            "support_mode": support_mode,
            "evaluation_update_mode": update_mode,
            "mirror_mode": mirror_mode,
            "n_seeds": len({row["seed"] for row in group}),
        }
        for metric in METRICS:
            values = finite([row.get(metric, np.nan) for row in group])
            out[metric] = float(np.mean(values)) if len(values) else float("nan")
        subject_rows.append(out)

    summary_rows = []
    influence_rows = []
    influence_summary_rows = []
    grouped_subjects = defaultdict(list)
    for row in subject_rows:
        grouped_subjects[group_key(row)].append(row)

    for key, group in sorted(grouped_subjects.items()):
        method, support_mode, update_mode, mirror_mode = key
        for metric in METRICS:
            pairs = [
                (row["subject"], float(row[metric]))
                for row in group
                if np.isfinite(float(row[metric]))
            ]
            subjects = [pair[0] for pair in pairs]
            values = np.asarray([pair[1] for pair in pairs], dtype=float)
            low, high = bootstrap_ci(
                values,
                config["bootstrap_resamples"],
                config["bootstrap_seed"],
                config["percentile_method"],
            )
            mean = float(np.mean(values)) if len(values) else float("nan")
            positive = int(np.sum(values > 0))
            base = {
                "experiment_version": EXPERIMENT_VERSION,
                "metric_schema_version": METRIC_SCHEMA_VERSION,
                "method": method,
                "support_mode": support_mode,
                "evaluation_update_mode": update_mode,
                "mirror_mode": mirror_mode,
                "metric": metric,
            }
            summary_rows.append(
                {
                    **base,
                    "n_subjects": len(values),
                    "mean": mean,
                    "median": float(np.median(values)) if len(values) else float("nan"),
                    "sample_sd": (
                        float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                    ),
                    "bootstrap_ci_low": low,
                    "bootstrap_ci_high": high,
                    "positive_subject_count": positive,
                    "positive_subject_proportion": (
                        float(positive / len(values)) if len(values) else float("nan")
                    ),
                }
            )
            omissions = []
            for omitted_index, omitted_subject in enumerate(subjects):
                retained = np.delete(values, omitted_index)
                omitted_mean = (
                    float(np.mean(retained)) if len(retained) else float("nan")
                )
                omissions.append((omitted_subject, omitted_mean))
                influence_rows.append(
                    {
                        **base,
                        "omitted_subject": omitted_subject,
                        "leave_one_subject_out_mean": omitted_mean,
                    }
                )
            if omissions:
                most_influential = max(
                    omissions,
                    key=lambda item: abs(item[1] - mean),
                )[0]
                largest_positive_index = int(np.argmax(values))
                without_largest = np.delete(values, largest_positive_index)
                without_largest_mean = (
                    float(np.mean(without_largest))
                    if len(without_largest)
                    else float("nan")
                )
                influence_summary_rows.append(
                    {
                        **base,
                        "full_mean": mean,
                        "minimum_leave_one_subject_out_mean": min(
                            value for _, value in omissions
                        ),
                        "maximum_leave_one_subject_out_mean": max(
                            value for _, value in omissions
                        ),
                        "most_influential_subject": most_influential,
                        "largest_positive_responder": subjects[largest_positive_index],
                        "mean_after_removing_largest_positive_responder": (
                            without_largest_mean
                        ),
                        "effect_remains_positive_after_removing_largest": bool(
                            without_largest_mean > 0
                        ),
                    }
                )
    return subject_rows, summary_rows, influence_rows, influence_summary_rows


def run(args):
    config, config_hash = load_config(args.config)
    input_paths = [Path(path) for path in args.input_csv]
    trace_paths = [Path(path) for path in args.trace_csv]
    if not all(path.is_file() for path in input_paths + trace_paths):
        raise FileNotFoundError("one or more detailed-result or trace inputs are missing")
    rows = read_rows(input_paths)
    if any(row.get("experiment_version") != EXPERIMENT_VERSION for row in rows):
        raise ValueError("aggregation accepts final-rerun-v3 rows only")
    if any(row.get("metric_schema_version") != METRIC_SCHEMA_VERSION for row in rows):
        raise ValueError("metric schema mismatch")
    if any(row.get("config_sha256") != config_hash for row in rows):
        raise ValueError("detailed rows do not match the frozen config hash")
    if any("downward_volatility" in row or "downward_vol_improvement" in row for row in rows):
        raise ValueError("legacy metric columns are not allowed in v3 aggregation")

    output = validate_output_path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise ValueError("aggregation output directory must be new and empty")
    output.mkdir(parents=True, exist_ok=True)
    subject, summary, influence, influence_summary = aggregate(rows, config)
    write_csv_atomic(output / "subject_level_results.csv", subject)
    write_csv_atomic(output / "summary_subject_level.csv", summary)
    write_json(output / "summary_subject_level.json", summary)
    write_csv_atomic(output / "leave_one_subject_out.csv", influence)
    write_csv_atomic(output / "subject_influence_summary.csv", influence_summary)
    provenance = {
        "experiment_version": EXPERIMENT_VERSION,
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "config_path": str(args.config),
        "config_sha256": config_hash,
        "created_timestamp": utc_now(),
        "git": git_state(),
        "environment": package_versions(),
        "exact_command": invoked_command(),
        "source_detailed_results": [
            {"path": str(path), "sha256": sha256_file(path)} for path in input_paths
        ],
        "source_trace_packages": [
            {"path": str(path), "sha256": sha256_file(path)} for path in trace_paths
        ],
        "aggregation": {
            "seed_aggregation": config["seed_aggregation"],
            "bootstrap_unit": config["bootstrap_unit"],
            "bootstrap_resamples": config["bootstrap_resamples"],
            "bootstrap_seed": config["bootstrap_seed"],
            "percentile_method": config["percentile_method"],
        },
        "row_counts": {
            "input": len(rows),
            "subject_level": len(subject),
            "summary": len(summary),
            "leave_one_subject_out": len(influence),
        },
    }
    write_json(output / "aggregation_manifest.json", provenance)
    write_json(
        output / "RUN_COMPLETE.json",
        {
            "experiment_version": EXPERIMENT_VERSION,
            "config_sha256": config_hash,
            "completed_timestamp": utc_now(),
        },
    )
    print(f"Saved final-rerun-v3 aggregation to: {output}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--input-csv", nargs="+", required=True)
    parser.add_argument("--trace-csv", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args(argv)


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
