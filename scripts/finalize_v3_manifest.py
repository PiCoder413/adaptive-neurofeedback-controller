"""Create a non-overwriting SHA-256 inventory of final-rerun-v3 outputs."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from v3_runtime import (
    DEFAULT_CONFIG_PATH,
    EXPERIMENT_VERSION,
    git_state,
    load_config,
    sha256_file,
    utc_now,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config, config_hash = load_config(args.config)
    root = Path(args.output_root)
    output = Path(args.output)
    if output.exists():
        raise ValueError(f"artifact manifest already exists: {output}")
    files = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path.resolve() == output.resolve():
            continue
        files.append(
            {
                "path": str(path.relative_to(root)),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    payload = {
        "experiment_version": EXPERIMENT_VERSION,
        "metric_schema_version": config["metric_schema_version"],
        "config_sha256": config_hash,
        "created_timestamp": utc_now(),
        "git": git_state(),
        "output_root": str(root),
        "file_count": len(files),
        "files": files,
    }
    write_json(output, payload)
    print(f"Final artifact manifest contains {len(files)} files: {output}")


if __name__ == "__main__":
    main()
