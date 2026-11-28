"""Validate final subject-specific GP simulators against chronological 90/10 data."""

import argparse
import csv
import json
import math
import os
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

from neurofeedback.final_experiment_v2 import (
    LAG_DEPTH,
    SIM_KERNEL,
    SIMULATOR_DIR,
    SUBJECTS,
    TRAINING_VECTOR_DIR,
)
from neurofeedback.simulation_core_v2 import gp_predict_original_units, gp_std_original_units


def finite_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not mask.any():
        return {"mae": math.nan, "rmse": math.nan, "r2": math.nan, "mean_signed_error": math.nan}
    yt = y_true[mask]
    yp = y_pred[mask]
    err = yp - yt
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else math.nan,
        "mean_signed_error": float(np.mean(err)),
    }


def pearson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2 or np.std(x[mask]) == 0 or np.std(y[mask]) == 0:
        return math.nan
    return float(np.corrcoef(x[mask], y[mask])[0, 1])


def rankdata(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, ranks)
    return sums[inverse] / counts[inverse]


def spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return math.nan
    return pearson(rankdata(x[mask]), rankdata(y[mask]))


def load_vectors(subject, vector_dir):
    X = np.load(os.path.join(vector_dir, f"{subject}_X_vectors.npy"))
    y = np.load(os.path.join(vector_dir, f"{subject}_y_targets.npy"))
    mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
    return X[mask], y[mask]


def validate_split(subject, sim_data, X):
    train_count = int(getattr(sim_data["gp"], "X_train_").shape[0])
    total_count = int(X.shape[0])
    expected = int(total_count * 0.9)
    if abs(train_count - expected) > 1:
        return {
            "subject": subject,
            "status": "split_mismatch",
            "train_count": train_count,
            "total_count": total_count,
            "expected_train_count": expected,
            "test_count": total_count - train_count,
            "ratio": train_count / total_count if total_count else math.nan,
        }
    return {
        "subject": subject,
        "status": "ok",
        "train_count": train_count,
        "total_count": total_count,
        "expected_train_count": expected,
        "test_count": total_count - train_count,
        "ratio": train_count / total_count if total_count else math.nan,
    }


def validation_feature_columns(include_nf):
    if include_nf:
        return list(range(LAG_DEPTH)) + [-1]
    return list(range(LAG_DEPTH))


def make_validation_rq_kernel():
    from sklearn.gaussian_process.kernels import RationalQuadratic, WhiteKernel

    return 1.0 * RationalQuadratic(length_scale=1.0, alpha=1.0) + WhiteKernel(noise_level=0.1)


def train_validation_rq_gp(X_train, y_train, include_nf, random_state=42, n_restarts_optimizer=0):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.preprocessing import StandardScaler

    columns = validation_feature_columns(include_nf)
    X_scaler = StandardScaler()
    y_scaler = StandardScaler()
    X_selected = X_train[:, columns]
    Xs = X_scaler.fit_transform(X_selected)
    ys = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
    gp = GaussianProcessRegressor(
        kernel=make_validation_rq_kernel(),
        random_state=random_state,
        normalize_y=False,
        n_restarts_optimizer=n_restarts_optimizer,
    )
    gp.fit(Xs, ys)
    return {
        "gp": gp,
        "X_scaler": X_scaler,
        "y_scaler": y_scaler,
        "feature_columns": columns,
        "include_nf": bool(include_nf),
        "training_row_count": int(X_selected.shape[0]),
        "input_dim": int(X_selected.shape[1]),
        "random_state": random_state,
        "n_restarts_optimizer": n_restarts_optimizer,
    }


def predict_saved_gp(sim_data, X):
    preds = []
    stds = []
    for row in X:
        pred, std = gp_predict_original_units(sim_data, row, return_std=True)
        preds.append(pred)
        stds.append(std)
    return np.asarray(preds), np.asarray(stds)


def predict_validation_rq_gp(model, X):
    Xs = model["X_scaler"].transform(X[:, model["feature_columns"]])
    pred, std = model["gp"].predict(Xs, return_std=True)
    pred = model["y_scaler"].inverse_transform(pred.reshape(-1, 1)).ravel()
    std = np.asarray([gp_std_original_units(s, model["y_scaler"]) for s in std])
    return pred, std


def rollout_blocks(subject, sim_data, X, y, train_count):
    rollout_start = int(train_count)
    rollout_horizon = int(len(y) - rollout_start)
    if rollout_horizon < 2:
        return []

    lag_window = list(X[rollout_start, :LAG_DEPTH])
    preds = []
    true = []
    reset_indices = []
    for row_idx in range(rollout_start, len(y)):
        if row_idx > rollout_start and not np.isclose(
            X[row_idx, 0], y[row_idx - 1], rtol=0.0, atol=1e-6
        ):
            lag_window = list(X[row_idx, :LAG_DEPTH])
            reset_indices.append(int(row_idx))
        action = float(X[row_idx, -1])
        pred, _ = gp_predict_original_units(sim_data, np.array(lag_window + [action]), return_std=True)
        pred = float(np.clip(pred, -1.0, 1.0))
        preds.append(pred)
        true.append(float(y[row_idx]))
        lag_window = [pred] + lag_window[:-1]

    preds = np.asarray(preds)
    true = np.asarray(true)
    metrics = finite_metrics(true, preds)
    mean_error = float(np.mean(preds) - np.mean(true))
    return [
        {
            "subject": subject,
            "block_index": 0,
            "source_row_start": rollout_start,
            "n_steps": rollout_horizon,
            "train_count": int(train_count),
            "test_count": rollout_horizon,
            "rollout_start": rollout_start,
            "rollout_horizon": rollout_horizon,
            "rollout_reset_count": len(reset_indices),
            "rollout_reset_indices": ";".join(map(str, reset_indices)),
            "rollout_mae": metrics["mae"],
            "rollout_rmse": metrics["rmse"],
            "trajectory_correlation": pearson(true, preds),
            "block_mean_error": mean_error,
            "absolute_bias": abs(mean_error),
            "true_std": float(np.std(true)),
            "predicted_std": float(np.std(preds)),
            "true_min": float(np.min(true)),
            "predicted_min": float(np.min(preds)),
            "true_max": float(np.max(true)),
            "predicted_max": float(np.max(preds)),
        }
    ]


def write_csv(path, rows):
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
    if isinstance(value, np.ndarray):
        return value.tolist()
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
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(payload), handle, indent=2)


def make_figures(out_dir, one_step_rows, rollout_rows):
    try:
        os.environ.setdefault("MPLCONFIGDIR", str((out_dir / ".matplotlib").resolve()))
        (out_dir / ".matplotlib").mkdir(parents=True, exist_ok=True)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    gp_rows = [r for r in one_step_rows if r["model"] == "saved_full_gp_with_nf"]
    if gp_rows:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter([r["mae"] for r in gp_rows], [r["rmse"] for r in gp_rows])
        ax.set_xlabel("MAE")
        ax.set_ylabel("RMSE")
        ax.set_title("Saved GP One-Step Error by Subject")
        fig.tight_layout()
        fig.savefig(fig_dir / "aggregate_one_step_scatter.png", dpi=150)
        plt.close(fig)
    if one_step_rows:
        labels = sorted({r["model"] for r in one_step_rows})
        means = [np.nanmean([r["mae"] for r in one_step_rows if r["model"] == label]) for label in labels]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(labels, means)
        ax.set_ylabel("Mean MAE")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(fig_dir / "aggregate_model_comparison.png", dpi=150)
        plt.close(fig)
    if rollout_rows:
        rows = sorted(rollout_rows, key=lambda r: r["trajectory_correlation"] if np.isfinite(r["trajectory_correlation"]) else -9)
        for filename, row in [("rollout_example_weak.png", rows[0]), ("rollout_example_strong.png", rows[-1])]:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(["MAE", "RMSE"], [row["rollout_mae"], row["rollout_rmse"]])
            ax.set_title(f"{row['subject']} block {row['block_index']}")
            fig.tight_layout()
            fig.savefig(fig_dir / filename, dpi=150)
            plt.close(fig)
        (fig_dir / "per_subject").mkdir(exist_ok=True)


def validate_subject(subject, simulator_dir, vector_dir, quick=False):
    sim_path = os.path.join(simulator_dir, f"gp_simulator_{subject}_{SIM_KERNEL}.joblib")
    sim_data = joblib.load(sim_path)
    X, y = load_vectors(subject, vector_dir)
    split = validate_split(subject, sim_data, X)
    if split["status"] != "ok":
        return [], [], split
    train_count = split["train_count"]
    X_train, y_train = X[:train_count], y[:train_count]
    X_test, y_test = X[train_count:], y[train_count:]
    if quick:
        X_test = X_test[: min(len(X_test), 25)]
        y_test = y_test[: min(len(y_test), 25)]

    rows = []
    persistence_pred = X_test[:, 0]
    rows.append({"subject": subject, "model": "persistence_lat_t", **finite_metrics(y_test, persistence_pred)})

    try:
        from sklearn.linear_model import LinearRegression

        linear = LinearRegression().fit(X_train[:, :LAG_DEPTH], y_train)
        rows.append({"subject": subject, "model": "linear_lag_autoregression", **finite_metrics(y_test, linear.predict(X_test[:, :LAG_DEPTH]))})
    except Exception as exc:
        rows.append({"subject": subject, "model": "linear_lag_autoregression", "error": str(exc)})

    try:
        matched_without_nf = train_validation_rq_gp(X_train, y_train, include_nf=False)
        pred_without_nf, _ = predict_validation_rq_gp(matched_without_nf, X_test)
        rows.append(
            {
                "subject": subject,
                "model": "validation_rq_gp_without_nf",
                "training_row_count": matched_without_nf["training_row_count"],
                "input_dim": matched_without_nf["input_dim"],
                **finite_metrics(y_test, pred_without_nf),
            }
        )
    except Exception as exc:
        rows.append({"subject": subject, "model": "validation_rq_gp_without_nf", "error": str(exc)})

    try:
        matched_with_nf = train_validation_rq_gp(X_train, y_train, include_nf=True)
        pred_with_nf, std_with_nf = predict_validation_rq_gp(matched_with_nf, X_test)
        with_nf_row = {
            "subject": subject,
            "model": "validation_rq_gp_with_nf",
            "training_row_count": matched_with_nf["training_row_count"],
            "input_dim": matched_with_nf["input_dim"],
            **finite_metrics(y_test, pred_with_nf),
        }
        abs_error = np.abs(pred_with_nf - y_test)
        with_nf_row.update(
            {
                "coverage_95": float(np.mean((y_test >= pred_with_nf - 1.96 * std_with_nf) & (y_test <= pred_with_nf + 1.96 * std_with_nf))),
                "mean_predictive_std": float(np.mean(std_with_nf)),
                "pearson_std_abs_error": pearson(std_with_nf, abs_error),
                "spearman_std_abs_error": spearman(std_with_nf, abs_error),
            }
        )
        rows.append(with_nf_row)
    except Exception as exc:
        rows.append({"subject": subject, "model": "validation_rq_gp_with_nf", "error": str(exc)})

    pred_full_gp, std_full_gp = predict_saved_gp(sim_data, X_test)
    full_row = {"subject": subject, "model": "saved_full_gp_with_nf", **finite_metrics(y_test, pred_full_gp)}
    abs_error = np.abs(pred_full_gp - y_test)
    full_row.update(
        {
            "coverage_95": float(np.mean((y_test >= pred_full_gp - 1.96 * std_full_gp) & (y_test <= pred_full_gp + 1.96 * std_full_gp))),
            "mean_predictive_std": float(np.mean(std_full_gp)),
            "pearson_std_abs_error": pearson(std_full_gp, abs_error),
            "spearman_std_abs_error": spearman(std_full_gp, abs_error),
        }
    )
    rows.append(full_row)
    rollout_rows = rollout_blocks(subject, sim_data, X, y, train_count)
    if quick:
        rollout_rows = rollout_rows[:1]
    return rows, rollout_rows, split


def summarize_subjects(one_step_rows, rollout_rows, manifests):
    summary = []
    for subject in sorted({row["subject"] for row in one_step_rows}):
        by_model = {
            row["model"]: row
            for row in one_step_rows
            if row["subject"] == subject
        }
        gp = by_model.get("saved_full_gp_with_nf")
        matched_without_nf = by_model.get("validation_rq_gp_without_nf", {})
        matched_with_nf = by_model.get("validation_rq_gp_with_nf", {})
        roll = [row for row in rollout_rows if row["subject"] == subject]
        rollout = roll[0] if roll else {}
        split = next((m for m in manifests if m["subject"] == subject), {})
        summary.append(
            {
                "subject": subject,
                "split_status": split.get("status", "missing"),
                "train_count": split.get("train_count", math.nan),
                "test_count": split.get("test_count", math.nan),
                "rollout_start": rollout.get("rollout_start", math.nan),
                "rollout_horizon": rollout.get("rollout_horizon", math.nan),
                "rollout_reset_count": rollout.get("rollout_reset_count", math.nan),
                "rollout_reset_indices": rollout.get("rollout_reset_indices", ""),
                "one_step_mae_saved_gp": gp.get("mae") if gp else math.nan,
                "one_step_rmse_saved_gp": gp.get("rmse") if gp else math.nan,
                "matched_action_delta_mae": matched_without_nf.get("mae", math.nan) - matched_with_nf.get("mae", math.nan),
                "matched_action_delta_rmse": matched_without_nf.get("rmse", math.nan) - matched_with_nf.get("rmse", math.nan),
                "matched_action_delta_r2": matched_with_nf.get("r2", math.nan) - matched_without_nf.get("r2", math.nan),
                "rollout_mae_mean": float(np.nanmean([r["rollout_mae"] for r in roll])) if roll else math.nan,
                "rollout_rmse_mean": float(np.nanmean([r["rollout_rmse"] for r in roll])) if roll else math.nan,
                "trajectory_correlation": rollout.get("trajectory_correlation", math.nan),
                "absolute_bias": rollout.get("absolute_bias", math.nan),
                "predicted_std": rollout.get("predicted_std", math.nan),
                "true_std": rollout.get("true_std", math.nan),
                "n_rollout_blocks": len(roll),
            }
        )
    return summary


def aggregate_rollout_metrics(rollout_rows):
    metric_columns = {
        "rollout_mae": "mae",
        "rollout_rmse": "rmse",
        "trajectory_correlation": "trajectory_correlation",
        "absolute_bias": "absolute_bias",
        "predicted_std": "predicted_std",
        "true_std": "true_std",
    }
    aggregate = {
        "n_subjects": len(rollout_rows),
        "all_rollout_horizons_79": bool(rollout_rows) and all(row.get("rollout_horizon") == 79 for row in rollout_rows),
    }
    for source, output in metric_columns.items():
        aggregate[output] = float(np.nanmean([row[source] for row in rollout_rows])) if rollout_rows else math.nan
    return aggregate


def read_old_rollout_aggregate(out_dir):
    candidates = [
        Path("simulator_validation_v2"),
        Path("results") / "simulator_validation_v2",
        Path("simulator_validation_v2_final"),
        Path("results") / "deprecated" / "simulator_validation_v2_final",
    ]
    for candidate in candidates:
        if candidate.resolve() == out_dir.resolve():
            continue
        path = candidate / "rollout_metrics.csv"
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            continue
        aliases = {
            "mae": "rollout_mae",
            "rmse": "rollout_rmse",
            "trajectory_correlation": "trajectory_correlation",
            "absolute_bias": "absolute_bias",
            "predicted_std": "predicted_std",
            "true_std": "true_std",
        }
        aggregate = {}
        for output, source in aliases.items():
            values = []
            for row in rows:
                if source == "absolute_bias" and source not in row and row.get("block_mean_error"):
                    values.append(abs(float(row["block_mean_error"])))
                elif row.get(source):
                    values.append(float(row[source]))
            aggregate[output] = float(np.nanmean(values)) if values else math.nan
        return str(candidate), aggregate
    return None, None


def write_rollout_fix_summary(path, aggregate, old_source, old_aggregate):
    lines = [
        "Simulator recursive-rollout indexing and block-reset fix",
        "",
        "Original bug: the held-out start was advanced from index 704 to the next 79-row block boundary, index 711, so only 72 held-out transitions were evaluated.",
        "First correction: rollout_start is set directly to train_count, and the recursive rollout runs through the end of the filtered transition arrays.",
        "Block-reset correction: when chronological continuity breaks inside the held-out rows, the recursive lag window is restored from that row's recorded block-initialization context before prediction.",
        f"All 10 subjects used a 79-step rollout: {aggregate['all_rollout_horizons_79']}",
        "",
        "Corrected aggregate rollout metrics:",
    ]
    for key in ["mae", "rmse", "trajectory_correlation", "absolute_bias", "predicted_std", "true_std"]:
        lines.append(f"{key}: {aggregate[key]:.12g}")
    lines.extend(["", "Old aggregate rollout metrics:"])
    if old_aggregate is None:
        lines.append("Old rollout outputs were not available in the checked legacy validation folders.")
    else:
        lines.append(f"source: {old_source}")
        for key in ["mae", "rmse", "trajectory_correlation", "absolute_bias", "predicted_std", "true_std"]:
            lines.append(f"{key}: {old_aggregate[key]:.12g}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=None,
        help="Use the isolated final-rerun-v3 validation path.",
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--output-dir", default="simulator_validation")
    parser.add_argument("--simulator-dir", default=SIMULATOR_DIR)
    parser.add_argument("--training-vector-dir", default=TRAINING_VECTOR_DIR)
    parser.add_argument("--subjects", nargs="+", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.config:
        from neurofeedback.simulator_validation_v3 import run as run_validation_v3

        run_validation_v3(args)
        return
    out_dir = Path(args.output_dir)
    subjects = args.subjects or SUBJECTS
    if args.quick:
        subjects = subjects[:1]
    one_step_rows = []
    rollout_rows = []
    manifests = []
    for subject in subjects:
        print(f"Validating {subject}")
        rows, rolls, manifest = validate_subject(subject, args.simulator_dir, args.training_vector_dir, args.quick)
        one_step_rows.extend(rows)
        rollout_rows.extend(rolls)
        manifests.append(manifest)
    subject_summary = summarize_subjects(one_step_rows, rollout_rows, manifests)
    aggregate_summary = aggregate_rollout_metrics(rollout_rows)
    write_csv(out_dir / "one_step_metrics.csv", one_step_rows)
    write_csv(out_dir / "rollout_metrics.csv", rollout_rows)
    write_csv(out_dir / "subject_summary.csv", subject_summary)
    write_csv(out_dir / "aggregate_summary.csv", [aggregate_summary])
    write_json(out_dir / "aggregate_summary.json", aggregate_summary)
    write_json(out_dir / "simulator_validation.json", {"one_step": one_step_rows, "rollout": rollout_rows, "subject_summary": subject_summary, "aggregate_summary": aggregate_summary})
    write_json(out_dir / "manifest.json", {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "subjects": subjects,
        "split_manifests": manifests,
        "rollout_fix": {
            "original_behavior": "Advanced train_count to the next BLOCK_STEPS boundary, skipping held-out rows 704 through 710.",
            "corrected_behavior": "Sets rollout_start = train_count, evaluates every held-out row, and restores the recorded lag window at any block boundary inside the held-out segment.",
            "expected_train_count": 704,
            "expected_test_count": 79,
        },
        "notes": ["Chronological 90/10 split is treated as source of truth.", "Free rollout validation disables artificial simulator noise."],
    })
    make_figures(out_dir, one_step_rows, rollout_rows)
    old_source, old_aggregate = read_old_rollout_aggregate(out_dir)
    write_rollout_fix_summary(out_dir / "rollout_fix_summary.txt", aggregate_summary, old_source, old_aggregate)
    print(f"Saved simulator validation to: {out_dir}")


if __name__ == "__main__":
    main()
