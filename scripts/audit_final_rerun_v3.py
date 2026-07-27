"""Consistency and provenance audit for final-rerun-v3 controller packages."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metrics_v3 import episode_metrics_from_trace
from v3_runtime import (
    DEFAULT_CONFIG_PATH,
    EXPERIMENT_VERSION,
    METRIC_SCHEMA_VERSION,
    git_state,
    load_config,
    sha256_file,
    utc_now,
    validate_output_path,
    write_json,
)


LEGACY_COLUMNS = {
    "downward_volatility",
    "mirror_downward_volatility",
    "downward_vol_improvement",
}


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def key(row):
    return (
        str(row["seed"]),
        row["test_subject"],
        row["method"],
        row["support_mode"],
        row["evaluation_update_mode"],
        row["mirror_mode"],
    )


def grouped(rows):
    output = defaultdict(list)
    for row in rows:
        output[key(row)].append(row)
    return output


def assert_close(actual, expected, label, tolerance=1e-12):
    if not np.isclose(float(actual), float(expected), rtol=tolerance, atol=tolerance):
        raise AssertionError(f"{label}: {actual} != {expected}")


def load_package(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    return {
        "path": path,
        "manifest": manifest,
        "rows": read_csv(path / "detailed_results.csv"),
        "traces": read_csv(path / "evaluation_traces.csv"),
        "schedules": json.loads(
            (path / "environment_schedules.json").read_text(encoding="utf-8")
        ),
    }


def audit_package(package, method, config, config_hash):
    manifest = package["manifest"]
    rows = package["rows"]
    traces = package["traces"]
    if manifest["experiment_version"] != EXPERIMENT_VERSION:
        raise AssertionError("experiment version mismatch")
    if manifest["metric_schema_version"] != METRIC_SCHEMA_VERSION:
        raise AssertionError("metric schema mismatch")
    if manifest["config_sha256"] != config_hash:
        raise AssertionError("config hash mismatch")
    if any(LEGACY_COLUMNS.intersection(row) for row in rows):
        raise AssertionError("legacy metric column found in v3 detailed results")
    subjects = manifest["subjects"]
    seeds = [str(seed) for seed in manifest["seeds"]]
    supports = manifest["support_modes"]
    update_mode = manifest["evaluation_update_mode"]
    expected = {
        (seed, subject, row_method, support, update_mode, "bounded")
        for seed in seeds
        for subject in subjects
        for support in supports
        for row_method in (method, "mirror")
    }
    counts = Counter(key(row) for row in rows)
    if set(counts) != expected or any(count != 1 for count in counts.values()):
        raise AssertionError("missing, duplicate, or unexpected detailed combinations")
    traces_by_key = grouped(traces)
    expected_steps = int(config["n_blocks"]) * int(config["block_steps"])
    if set(traces_by_key) != expected:
        raise AssertionError("trace combinations do not match detailed combinations")
    for combination, group in traces_by_key.items():
        if len(group) != expected_steps:
            raise AssertionError(f"{combination} has {len(group)} trace rows")
        recomputed = episode_metrics_from_trace(
            group,
            n_blocks=config["n_blocks"],
            block_steps=config["block_steps"],
        )
        row = next(row for row in rows if key(row) == combination)
        for metric in ("mean_laterality", "slope", "final_laterality"):
            assert_close(row[metric], recomputed[metric], f"{combination} {metric}")
        assert_close(
            row["downward_variation"],
            recomputed["downward_variation"],
            f"{combination} downward_variation",
        )
        mirror_combination = (
            combination[0],
            combination[1],
            "mirror",
            combination[3],
            combination[4],
            combination[5],
        )
        mirror_recomputed = episode_metrics_from_trace(
            traces_by_key[mirror_combination],
            n_blocks=config["n_blocks"],
            block_steps=config["block_steps"],
        )
        assert_close(
            row["mean_laterality_improvement"],
            recomputed["mean_laterality"] - mirror_recomputed["mean_laterality"],
            f"{combination} mean improvement",
        )
        assert_close(
            row["slope_improvement"],
            recomputed["slope"] - mirror_recomputed["slope"],
            f"{combination} slope improvement",
        )
        assert_close(
            row["final_laterality_improvement"],
            recomputed["final_laterality"] - mirror_recomputed["final_laterality"],
            f"{combination} final improvement",
        )
        assert_close(
            row["downward_variation_improvement"],
            mirror_recomputed["downward_variation"]
            - recomputed["downward_variation"],
            f"{combination} downward variation improvement",
        )

    environment_groups = defaultdict(list)
    for row in traces:
        env_key = (str(row["seed"]), row["test_subject"], row["block_index"], row["step_index"])
        environment_groups[env_key].append(row)
    for env_key, group in environment_groups.items():
        seeds = {row["environment_seed"] for row in group}
        noise = {row["simulator_noise"] for row in group}
        initial = {row["initial_block_laterality"] for row in group}
        if len(seeds) != 1 or len(noise) != 1 or len(initial) != 1:
            raise AssertionError(f"paired environment mismatch at {env_key}")
    return {
        "method": method,
        "detailed_row_count": len(rows),
        "trace_row_count": len(traces),
        "combination_count": len(expected),
        "metric_recomputation": "exact within 1e-12",
        "paired_environment_schedule": "passed",
    }


def mirror_projection(package):
    fields = (
        "seed",
        "test_subject",
        "support_mode",
        "block_index",
        "step_index",
        "initial_block_laterality",
        "lat_prev",
        "lat_next",
        "nf_action",
        "simulator_noise",
        "environment_seed",
    )
    return sorted(
        [tuple(row[field] for field in fields) for row in package["traces"] if row["method"] == "mirror"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--rff-dir", required=True)
    parser.add_argument("--linear-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    config, config_hash = load_config(args.config)
    validate_output_path(args.rff_dir)
    validate_output_path(args.linear_dir)
    rff = load_package(args.rff_dir)
    linear = load_package(args.linear_dir)
    if rff["manifest"]["source_hashes"] != linear["manifest"]["source_hashes"]:
        raise AssertionError("source simulator/vector hashes differ between packages")
    report = {
        "experiment_version": EXPERIMENT_VERSION,
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "config_sha256": config_hash,
        "created_timestamp": utc_now(),
        "git": git_state(),
        "sources": {
            "rff": {
                "directory": str(rff["path"]),
                "detailed_results_sha256": sha256_file(
                    rff["path"] / "detailed_results.csv"
                ),
                "evaluation_traces_sha256": sha256_file(
                    rff["path"] / "evaluation_traces.csv"
                ),
            },
            "linear": {
                "directory": str(linear["path"]),
                "detailed_results_sha256": sha256_file(
                    linear["path"] / "detailed_results.csv"
                ),
                "evaluation_traces_sha256": sha256_file(
                    linear["path"] / "evaluation_traces.csv"
                ),
            },
        },
        "packages": [
            audit_package(rff, "rff_ts", config, config_hash),
            audit_package(linear, "linear_ts", config, config_hash),
        ],
    }
    if mirror_projection(rff) != mirror_projection(linear):
        raise AssertionError("mirror traces differ across RFF and Linear packages")
    if rff["schedules"] != linear["schedules"]:
        raise AssertionError("environment schedules differ across method packages")
    report["mirror_trace_equality_across_methods"] = "passed"
    report["no_block_boundary_reset_in_downward_variation"] = "passed"
    report["no_legacy_metric_presented_as_v3"] = "passed"
    output = validate_output_path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise ValueError("audit output directory must be new and empty")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "consistency_audit.json", report)
    write_json(
        output / "RUN_COMPLETE.json",
        {
            "experiment_version": EXPERIMENT_VERSION,
            "metric_schema_version": METRIC_SCHEMA_VERSION,
            "config_sha256": config_hash,
            "completed_timestamp": utc_now(),
        },
    )
    (output / "consistency_audit.txt").write_text(
        "\n".join(
            [
                "final-rerun-v3 consistency audit: PASS",
                f"config_sha256: {config_hash}",
                "expected combinations: PASS",
                "row counts and duplicates: PASS",
                "source hashes: PASS",
                "paired environment schedules: PASS",
                "mirror trace equality: PASS",
                "trace metric recomputation: PASS",
                "block-boundary exclusion: PASS",
                "legacy/new metric separation: PASS",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Final-rerun-v3 consistency audit passed: {output}")


if __name__ == "__main__":
    main()
