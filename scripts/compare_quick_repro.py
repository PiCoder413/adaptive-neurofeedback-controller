"""Require byte-identical scientific CSV/JSON outputs from two v3 quick runs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from v3_runtime import write_json


FILES = [
    "detailed_results.csv",
    "diagnostics_subject_seed.csv",
    "evaluation_traces.csv",
    "environment_schedules.json",
    "completed_combinations.json",
]


def normalized_hash(path):
    data = Path(path).read_text(encoding="utf-8")
    if Path(path).name == "detailed_results.csv" or Path(path).suffix == ".csv":
        lines = data.splitlines()
        if lines:
            header = lines[0].split(",")
            ignored = {
                header.index(name)
                for name in ("run_id", "created_timestamp", "git_commit")
                if name in header
            }
            normalized = [lines[0]]
            for line in lines[1:]:
                values = line.split(",")
                normalized.append(
                    ",".join("" if index in ignored else value for index, value in enumerate(values))
                )
            data = "\n".join(normalized)
    elif Path(path).name == "environment_schedules.json":
        data = json.dumps(json.loads(data), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-a", required=True)
    parser.add_argument("--run-b", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest_a = json.loads(
        (Path(args.run_a) / "manifest.json").read_text(encoding="utf-8")
    )
    manifest_b = json.loads(
        (Path(args.run_b) / "manifest.json").read_text(encoding="utf-8")
    )
    for field in ("experiment_version", "metric_schema_version", "config_sha256"):
        if manifest_a.get(field) != manifest_b.get(field):
            raise AssertionError(f"quick-run manifest mismatch: {field}")
    comparisons = []
    for filename in FILES:
        a = Path(args.run_a) / filename
        b = Path(args.run_b) / filename
        if not a.is_file() or not b.is_file():
            raise FileNotFoundError(filename)
        hash_a = normalized_hash(a)
        hash_b = normalized_hash(b)
        comparisons.append(
            {"file": filename, "run_a_sha256": hash_a, "run_b_sha256": hash_b, "match": hash_a == hash_b}
        )
    if not all(row["match"] for row in comparisons):
        raise AssertionError("quick reproducibility comparison failed")
    output = Path(args.output)
    if output.exists():
        raise ValueError(f"comparison output already exists: {output}")
    write_json(
        output,
        {
            "experiment_version": manifest_a["experiment_version"],
            "metric_schema_version": manifest_a["metric_schema_version"],
            "config_sha256": manifest_a["config_sha256"],
            "status": "passed",
            "comparisons": comparisons,
        },
    )
    print(f"Quick reproducibility comparison passed: {output}")


if __name__ == "__main__":
    main()
