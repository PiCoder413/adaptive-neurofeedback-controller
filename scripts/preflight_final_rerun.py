"""Fail-fast input and provenance preflight for final-rerun-v3."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from v3_runtime import (
    DEFAULT_CONFIG_PATH,
    invoked_command,
    load_config,
    preflight_inputs,
    utc_now,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--simulator-dir", required=True)
    parser.add_argument("--training-vector-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    config, config_hash = load_config(args.config)
    subjects = config["subjects"][:2] if args.quick else config["subjects"]
    report = preflight_inputs(
        config,
        args.simulator_dir,
        args.training_vector_dir,
        subjects=subjects,
        require_clean=not args.quick,
        allow_dirty=args.allow_dirty,
    )
    report.update(
        {
            "experiment_version": config["experiment_version"],
            "metric_schema_version": config["metric_schema_version"],
            "config_path": str(args.config),
            "config_sha256": config_hash,
            "exact_command": invoked_command(),
            "finished_timestamp": utc_now(),
        }
    )
    output = Path(args.output)
    if output.exists():
        raise ValueError(f"preflight report already exists: {output}")
    write_json(output, report)
    print(f"Preflight passed for {len(subjects)} subjects; report: {output}")


if __name__ == "__main__":
    main()
