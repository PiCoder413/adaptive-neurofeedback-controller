"""Subject-level aggregation for V2 experiment outputs."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


DEFAULT_METRICS = [
    "slope_improvement",
    "mean_laterality_improvement",
    "downward_vol_improvement",
    "final_laterality_improvement",
]


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def finite(values):
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def bootstrap_ci(values, n_bootstrap=10000, seed=20260731):
    values = finite(values)
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(int(n_bootstrap)):
        sample = rng.choice(values, size=len(values), replace=True)
        means.append(float(np.mean(sample)))
    return (
        float(np.percentile(means, 2.5, method="linear")),
        float(np.percentile(means, 97.5, method="linear")),
    )


def group_key(row):
    return (
        row.get("test_subject") or row.get("subject"),
        row["method"],
        row["support_mode"],
        row.get("evaluation_update_mode", "online"),
        row.get("mirror_mode", "bounded"),
    )


def aggregate_subject_level(rows, metrics=DEFAULT_METRICS, n_bootstrap=10000, bootstrap_seed=20260731):
    seed_groups = defaultdict(list)
    for row in rows:
        if row.get("method") == "mirror":
            continue
        seed_groups[group_key(row)].append(row)

    subject_rows = []
    seed_variability_rows = []
    for key, group_rows in sorted(seed_groups.items()):
        subject, method, support_mode, eval_mode, mirror_mode = key
        seed_values_by_metric = {}
        out = {
            "subject": subject,
            "method": method,
            "support_mode": support_mode,
            "evaluation_update_mode": eval_mode,
            "mirror_mode": mirror_mode,
            "n_seeds": len({row["seed"] for row in group_rows}),
        }
        for metric in metrics:
            values = finite([as_float(row.get(metric)) for row in group_rows])
            seed_values_by_metric[metric] = values
            out[metric] = float(np.mean(values)) if len(values) else float("nan")
            seed_variability_rows.append(
                {
                    "subject": subject,
                    "method": method,
                    "support_mode": support_mode,
                    "evaluation_update_mode": eval_mode,
                    "mirror_mode": mirror_mode,
                    "metric": metric,
                    "seed_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "seed_min": float(np.min(values)) if len(values) else float("nan"),
                    "seed_max": float(np.max(values)) if len(values) else float("nan"),
                }
            )
        subject_rows.append(out)

    summary_rows = []
    summary_groups = defaultdict(list)
    for row in subject_rows:
        key = (row["method"], row["support_mode"], row["evaluation_update_mode"], row["mirror_mode"])
        summary_groups[key].append(row)

    for key, group_rows in sorted(summary_groups.items()):
        method, support_mode, eval_mode, mirror_mode = key
        for metric in metrics:
            values = finite([row.get(metric, float("nan")) for row in group_rows])
            lo, hi = bootstrap_ci(values, n_bootstrap=n_bootstrap, seed=bootstrap_seed)
            positive = int(np.sum(values > 0)) if len(values) else 0
            summary_rows.append(
                {
                    "method": method,
                    "support_mode": support_mode,
                    "evaluation_update_mode": eval_mode,
                    "mirror_mode": mirror_mode,
                    "metric": metric,
                    "n_subjects": int(len(values)),
                    "subject_level_mean": float(np.mean(values)) if len(values) else float("nan"),
                    "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "median": float(np.median(values)) if len(values) else float("nan"),
                    "bootstrap_ci_low": lo,
                    "bootstrap_ci_high": hi,
                    "positive_subject_count": positive,
                    "positive_subject_percentage": float(100.0 * positive / len(values)) if len(values) else float("nan"),
                }
            )
    return subject_rows, summary_rows, seed_variability_rows


def write_csv(path, rows):
    path = Path(path)
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def json_ready(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_ready(v) for v in value]
    return value


def write_json(path, payload):
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(json_ready(payload), handle, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--input-csv", default="detailed_results.csv")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260731)
    return parser.parse_args()


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    rows = read_csv(results_dir / args.input_csv)
    subject_rows, summary_rows, seed_variability_rows = aggregate_subject_level(
        rows, n_bootstrap=args.bootstrap_resamples, bootstrap_seed=args.bootstrap_seed
    )
    write_csv(results_dir / "subject_level_results.csv", subject_rows)
    write_csv(results_dir / "summary_subject_level.csv", summary_rows)
    write_json(results_dir / "summary_subject_level.json", summary_rows)
    write_csv(results_dir / "paper_tables.csv", summary_rows)
    write_csv(results_dir / "seed_level_variability.csv", seed_variability_rows)
    print(f"Aggregated {len(subject_rows)} subject-level rows in {results_dir}")


if __name__ == "__main__":
    main()
