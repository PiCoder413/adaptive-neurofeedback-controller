"""Verify bundled XP1 score files and frozen V3 source artifacts."""

import csv
import hashlib
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def file_hash(path, algorithm):
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_score_files():
    score_dir = REPO_ROOT / "data" / "xp1_scores"
    manifest_path = score_dir / "SOURCE_MANIFEST.csv"
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 10:
        raise AssertionError(f"expected 10 score manifest rows, found {len(rows)}")

    for row in rows:
        path = score_dir / Path(row["source_path"]).name
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(row["size_bytes"]):
            raise AssertionError(f"size mismatch: {path}")
        if file_hash(path, "md5") != row["md5"]:
            raise AssertionError(f"MD5 mismatch: {path}")
        if file_hash(path, "sha256") != row["sha256"]:
            raise AssertionError(f"SHA-256 mismatch: {path}")
    return rows


def verify_artifacts():
    sums_path = REPO_ROOT / "artifacts" / "SHA256SUMS.txt"
    entries = []
    for line in sums_path.read_text(encoding="ascii").splitlines():
        expected, relative = line.split("  ", 1)
        path = REPO_ROOT / Path(relative)
        if not path.is_file():
            raise FileNotFoundError(path)
        if file_hash(path, "sha256") != expected:
            raise AssertionError(f"SHA-256 mismatch: {path}")
        entries.append(path)
    if len(entries) != 32:
        raise AssertionError(f"expected 32 artifact hashes, found {len(entries)}")
    return entries


def verify_against_v3_manifest():
    manifest_path = REPO_ROOT / "reproducibility" / "final_rerun_v3" / "rff_ts" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_hashes = manifest["source_hashes"]
    for subject in sorted(source_hashes["simulators"]):
        paths = {
            "simulators": REPO_ROOT / "artifacts" / "gp_patient_simulators_full"
            / f"gp_simulator_{subject}_rational_quadratic.joblib",
            "vectors": REPO_ROOT / "artifacts" / "task_feature_vectors_lagged_FIXED"
            / f"{subject}_X_vectors.npy",
            "targets": REPO_ROOT / "artifacts" / "task_feature_vectors_lagged_FIXED"
            / f"{subject}_y_targets.npy",
        }
        for category, path in paths.items():
            if file_hash(path, "sha256") != source_hashes[category][subject]:
                raise AssertionError(f"V3 manifest mismatch: {path}")


def main():
    score_rows = verify_score_files()
    artifacts = verify_artifacts()
    verify_against_v3_manifest()
    print(f"Bundled input verification passed: {len(score_rows)} score files, {len(artifacts)} artifacts.")


if __name__ == "__main__":
    main()
