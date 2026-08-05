"""Build a compact, non-overwriting final-rerun-v3 reproducibility package."""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from v3_runtime import (
    DEFAULT_CONFIG_PATH,
    EXPERIMENT_VERSION,
    load_config,
    sha256_file,
    utc_now,
    write_json,
)


INCLUDE_NAMES = {
    "RUN_COMPLETE.json",
    "manifest.json",
    "aggregation_manifest.json",
    "detailed_results.csv",
    "adaptation_detailed_results.csv",
    "diagnostics_subject_seed.csv",
    "subject_level_results.csv",
    "summary_subject_level.csv",
    "summary_subject_level.json",
    "leave_one_subject_out.csv",
    "subject_influence_summary.csv",
    "aggregate_summary.csv",
    "aggregate_summary.json",
    "one_step_metrics.csv",
    "posterior_snapshots.json",
    "rollout_metrics.csv",
    "subject_summary.csv",
    "rollout_fix_summary.txt",
    "consistency_audit.json",
    "consistency_audit.txt",
    "quick_repro_comparison.json",
    "final_artifact_manifest.json",
}
EXCLUDED_PART_PREFIXES = (
    "quick_repro_",
    "implementation_smoke",
    "preliminary_",
)
EXCLUDED_PARTS = {
    "logs",
    "reproducibility_package",
    # Preserved non-reset-aware V3 validation; the reset-aware package supersedes it.
    "simulator_validation",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--package-dir", required=True)
    args = parser.parse_args()
    config, config_hash = load_config(args.config)
    root = Path(args.output_root)
    package = Path(args.package_dir)
    if package.exists() and any(package.iterdir()):
        raise ValueError(f"reproducibility package must be new and empty: {package}")
    package.mkdir(parents=True, exist_ok=True)
    copied = []
    for source in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = source.relative_to(root)
        if (
            package in source.parents
            or source.name not in INCLUDE_NAMES
            or any(part in EXCLUDED_PARTS for part in relative.parts)
            or any(
                part.startswith(prefix)
                for part in relative.parts
                for prefix in EXCLUDED_PART_PREFIXES
            )
        ):
            continue
        destination = package / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied.append(
            {
                "path": str(relative),
                "source_sha256": sha256_file(source),
                "copy_sha256": sha256_file(destination),
            }
        )
    config_destination = package / "configs" / Path(args.config).name
    config_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, config_destination)
    copied.append(
        {
            "path": str(config_destination.relative_to(package)),
            "source_sha256": sha256_file(args.config),
            "copy_sha256": sha256_file(config_destination),
        }
    )
    if any(row["source_sha256"] != row["copy_sha256"] for row in copied):
        raise AssertionError("copy hash mismatch")
    write_json(
        package / "package_manifest.json",
        {
            "experiment_version": EXPERIMENT_VERSION,
            "metric_schema_version": config["metric_schema_version"],
            "config_sha256": config_hash,
            "created_timestamp": utc_now(),
            "trace_files_excluded": True,
            "copied_file_count": len(copied),
            "files": copied,
        },
    )
    print(f"Packaged {len(copied)} compact files: {package}")


if __name__ == "__main__":
    main()
