"""Patch existing result artifacts with full mirror diagnostics.

This is a one-off repair script for result folders produced before mirror runs
logged trajectory diagnostics such as jump and saturation. It reruns only the
mirror baseline with the original seeds/subjects/support modes, computes the
missing diagnostics, updates diagnostics_summary.csv/json, and rebuilds
summary_results.csv/json from the existing detailed rows plus patched
diagnostics.

Run:
    python -m legacy.patch_mirror_diagnostics --results-dir results/final_experiment_20260528_135138
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from legacy.final_experiment import (
    ACTION_BINS,
    ACTION_HIGH,
    ACTION_LOW,
    BLOCK_STEPS,
    DIAGNOSTIC_KEYS,
    LAG_DEPTH,
    N_BLOCKS,
    VOLATILITY_WEIGHT,
    build_fold_support_stats,
    finite_mean,
    finite_std,
    load_all_simulators,
    ordered_available_simulators,
    stable_seed,
    support_config_for_mode,
)
from neurofeedback.simulation_core import (
    compute_downward_volatility,
    compute_laterality_slope,
    initial_lag_window,
    simulator_step,
)
from neurofeedback.support_constraints import compute_reward_safe, get_local_valid_actions, summarize_diagnostics


RESULT_FILES = (
    "diagnostics_summary.csv",
    "diagnostics_summary.json",
    "summary_results.csv",
    "summary_results.json",
)

# This key exists in DIAGNOSTIC_KEYS, but in older outputs it was populated from
# per-step lat_next means. Summary endpoint laterality should come from
# detailed_results.csv final_laterality instead.
SUMMARY_DIAGNOSTIC_KEYS = [key for key in DIAGNOSTIC_KEYS if key != "mean_final_laterality"]


def coerce_value(value: str) -> Any:
    value = value.strip()
    if value == "" or value.lower() in {"nan", "none", "null"}:
        return np.nan
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        number = float(value)
    except ValueError:
        return value
    return number if math.isfinite(number) else np.nan


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [
            {key: coerce_value(value or "") for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [json_ready(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(payload), handle, indent=2)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(json_ready(rows))


def load_manifest(results_dir: Path) -> dict[str, Any]:
    manifest_path = results_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Missing manifest: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def backup_outputs(results_dir: Path) -> Path:
    backup_dir = results_dir / f"pre_mirror_diagnostic_patch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    backup_dir.mkdir(parents=True, exist_ok=False)
    for name in RESULT_FILES:
        source = results_dir / name
        if source.exists():
            shutil.copy2(source, backup_dir / name)
    return backup_dir


def mirror_episode_with_full_diagnostics(
    sim_data: dict[str, Any],
    support_config: Any,
    support_stats: dict[str, Any] | None,
    volatility_weight: float,
) -> dict[str, Any]:
    trajectory: list[float] = []
    block_avgs: list[float] = []
    actions_taken: list[float] = []
    step_diagnostics: list[dict[str, Any]] = []
    previous_action = None
    action_grid = np.linspace(ACTION_LOW, ACTION_HIGH, ACTION_BINS)

    for block_index in range(N_BLOCKS):
        lag_window = deque(initial_lag_window(sim_data, LAG_DEPTH), maxlen=LAG_DEPTH)
        current_lat = lag_window[0]
        block_lats: list[float] = []

        for step_index in range(BLOCK_STEPS):
            context = np.asarray(list(lag_window), dtype=np.float32)
            nf_action = float(np.clip(current_lat, -1.0, 1.0))
            _, support_diag = get_local_valid_actions(
                context,
                action_grid,
                support_stats,
                support_config,
            )
            next_lat, gp_std, step_details = simulator_step(
                sim_data,
                lag_window,
                nf_action,
                return_details=True,
            )
            reward, reward_details = compute_reward_safe(
                current_lat,
                next_lat,
                context,
                nf_action,
                support_stats=support_stats,
                config=support_config,
                previous_action=previous_action,
                volatility_weight=volatility_weight,
                return_details=True,
            )

            row = {
                "block_index": block_index,
                "step_index": step_index,
                "lat_prev": float(current_lat),
                "lat_next": float(next_lat),
                "nf_action": float(nf_action),
                "gp_std": float(gp_std),
                "reward": float(reward) if np.isfinite(reward) else np.nan,
            }
            row.update(support_diag)
            row.update(reward_details)
            row.update(step_details)
            step_diagnostics.append(row)

            previous_action = nf_action
            lag_window.appendleft(next_lat)
            current_lat = next_lat
            trajectory.append(float(next_lat))
            block_lats.append(float(next_lat))
            actions_taken.append(nf_action)

        block_avgs.append(float(np.mean(block_lats)))

    trajectory_arr = np.asarray(trajectory, dtype=float)
    block_arr = np.asarray(block_avgs, dtype=float)
    summary = summarize_diagnostics(step_diagnostics)
    summary["final_laterality"] = float(trajectory_arr[-1]) if len(trajectory_arr) else np.nan
    summary["mean_trajectory_laterality"] = float(np.mean(trajectory_arr)) if len(trajectory_arr) else np.nan

    return {
        "trajectory": trajectory_arr,
        "blocks": block_arr,
        "actions": np.asarray(actions_taken, dtype=float),
        "diagnostics": {"summary": summary, "steps": step_diagnostics},
        "slope": compute_laterality_slope(block_arr),
        "downward_volatility": compute_downward_volatility(trajectory_arr),
        "mean_laterality": float(np.mean(trajectory_arr)) if len(trajectory_arr) else np.nan,
        "final_laterality": float(trajectory_arr[-1]) if len(trajectory_arr) else np.nan,
    }


def recompute_summary_rows(
    detailed_rows: list[dict[str, Any]],
    diagnostics_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    diagnostics_by_group: dict[tuple[Any, Any], list[dict[str, Any]]] = defaultdict(list)
    for row in diagnostics_rows:
        diagnostics_by_group[(row["method"], row["support_mode"])].append(row)

    groups: dict[tuple[Any, Any], list[dict[str, Any]]] = defaultdict(list)
    for row in detailed_rows:
        groups[(row["method"], row["support_mode"])].append(row)

    summary_rows = []
    for (method, support_mode), group_rows in sorted(groups.items()):
        summary = {
            "method": method,
            "support_mode": support_mode,
            "n": len(group_rows),
            "mean_slope_improvement": finite_mean(
                [row["slope_improvement"] for row in group_rows]
            ),
            "std_slope_improvement": finite_std(
                [row["slope_improvement"] for row in group_rows]
            ),
            "slope_win_rate": float(np.mean([row["slope_win"] for row in group_rows])),
            "mean_laterality_improvement": finite_mean(
                [row["mean_laterality_improvement"] for row in group_rows]
            ),
            "mean_downward_vol_improvement": finite_mean(
                [row["downward_vol_improvement"] for row in group_rows]
            ),
            "volatility_win_rate": float(
                np.mean([row["volatility_win"] for row in group_rows])
            ),
            "both_win_rate": float(np.mean([row["both_win"] for row in group_rows])),
            "mean_final_laterality": finite_mean(
                [row["final_laterality"] for row in group_rows]
            ),
            "mean_final_laterality_improvement": finite_mean(
                [row["final_laterality_improvement"] for row in group_rows]
            ),
        }
        diag_group = diagnostics_by_group.get((method, support_mode), [])
        for key in SUMMARY_DIAGNOSTIC_KEYS:
            summary[key] = finite_mean([row.get(key, np.nan) for row in diag_group])
        summary_rows.append(summary)
    return summary_rows


def replace_diagnostics_row(
    diagnostics_rows: list[dict[str, Any]],
    replacement: dict[str, Any],
) -> None:
    replacement_key = (
        replacement["seed"],
        replacement["test_subject"],
        replacement["method"],
        replacement["support_mode"],
    )
    for index, row in enumerate(diagnostics_rows):
        row_key = (row["seed"], row["test_subject"], row["method"], row["support_mode"])
        if row_key == replacement_key:
            diagnostics_rows[index] = replacement
            return
    diagnostics_rows.append(replacement)


def patch_results(results_dir: Path, no_backup: bool = False) -> None:
    manifest = load_manifest(results_dir)
    simulator_dir = manifest["simulator_dir"]
    training_vector_dir = manifest["training_vector_dir"]
    subjects = list(manifest["subjects"])
    seeds = list(manifest["seeds"])
    support_modes = list(manifest["support_modes"])
    volatility_weight = float(manifest.get("volatility_weight", VOLATILITY_WEIGHT))

    detailed_path = results_dir / "detailed_results.csv"
    diagnostics_path = results_dir / "diagnostics_summary.csv"
    if not detailed_path.exists() or not diagnostics_path.exists():
        raise SystemExit("Expected detailed_results.csv and diagnostics_summary.csv in the result folder.")

    detailed_rows = read_csv(detailed_path)
    diagnostics_rows = read_csv(diagnostics_path)

    if not no_backup:
        backup_dir = backup_outputs(results_dir)
        print(f"Backed up existing summary/diagnostic outputs to {backup_dir}")

    print("Loading simulators...")
    simulators = ordered_available_simulators(load_all_simulators(simulator_dir, training_vector_dir))
    simulators = {subject: simulators[subject] for subject in subjects if subject in simulators}
    missing_subjects = [subject for subject in subjects if subject not in simulators]
    if missing_subjects:
        raise SystemExit(f"Missing simulators needed for patch: {', '.join(missing_subjects)}")

    vector_cache: dict[str, Any] = {}
    patched = 0
    for seed in seeds:
        print(f"Seed {seed}")
        for test_subject in subjects:
            train_subjects = [subject for subject in subjects if subject != test_subject]
            fold_support_config = support_config_for_mode("soft")
            support_stats, support_issues = build_fold_support_stats(
                train_subjects,
                training_vector_dir,
                fold_support_config,
                vector_cache,
            )
            if support_stats is None:
                issue_text = "; ".join(support_issues)
                raise SystemExit(f"Could not build support stats for {test_subject}: {issue_text}")

            for support_mode in support_modes:
                support_config = support_config_for_mode(support_mode)
                np.random.seed(stable_seed(seed, test_subject, support_mode, "mirror"))
                metrics = mirror_episode_with_full_diagnostics(
                    simulators[test_subject],
                    support_config=support_config,
                    support_stats=support_stats,
                    volatility_weight=volatility_weight,
                )
                replacement = {
                    "seed": seed,
                    "test_subject": test_subject,
                    "method": "mirror",
                    "support_mode": support_mode,
                }
                replacement.update(metrics["diagnostics"]["summary"])
                replace_diagnostics_row(diagnostics_rows, replacement)
                patched += 1

    diagnostics_rows.sort(
        key=lambda row: (
            int(row["seed"]) if isinstance(row["seed"], (int, float)) and np.isfinite(row["seed"]) else str(row["seed"]),
            str(row["test_subject"]),
            str(row["support_mode"]),
            str(row["method"]),
        )
    )
    summary_rows = recompute_summary_rows(detailed_rows, diagnostics_rows)

    write_csv(results_dir / "diagnostics_summary.csv", diagnostics_rows)
    write_json(results_dir / "diagnostics_summary.json", diagnostics_rows)
    write_csv(results_dir / "summary_results.csv", summary_rows)
    write_json(results_dir / "summary_results.json", summary_rows)

    manifest.setdefault("notes", [])
    manifest["notes"].append(
        "Mirror diagnostics were patched by patch_mirror_diagnostics.py; summary "
        "mean_final_laterality is recomputed from detailed final_laterality rows."
    )
    manifest["mirror_diagnostics_patch"] = {
        "patched_at": datetime.now().isoformat(timespec="seconds"),
        "patched_rows": patched,
    }
    write_json(results_dir / "manifest.json", manifest)

    print(f"Patched {patched} mirror diagnostic rows.")
    print(f"Updated {results_dir / 'diagnostics_summary.csv'}")
    print(f"Updated {results_dir / 'summary_results.csv'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        default="results/final_experiment_20260528_135138",
        help="Existing result folder to patch.",
    )
    parser.add_argument("--no-backup", action="store_true", help="Do not copy old outputs first.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    patch_results(Path(args.results_dir).resolve(), no_backup=args.no_backup)


if __name__ == "__main__":
    main()
