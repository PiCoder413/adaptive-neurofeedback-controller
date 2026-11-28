"""Final-rerun-v3 evaluation metrics.

The V2 flattened metric remains in simulation_core.compute_downward_volatility.
This module gives that historical behavior an explicit name and implements the
block-aware replacement under a new schema and column names.
"""

import numpy as np

from neurofeedback.simulation_core import compute_downward_volatility, compute_laterality_slope


METRIC_SCHEMA_VERSION = "block-aware-downward-variation-v1"


def legacy_flattened_downward_volatility(trajectory):
    """Return the unchanged historical flattened-trajectory metric."""
    return compute_downward_volatility(trajectory)


def _validated_blocks(trajectory, initial_block_lateralities, n_blocks, block_steps):
    trajectory = np.asarray(trajectory, dtype=float)
    initial = np.asarray(initial_block_lateralities, dtype=float)
    if trajectory.ndim != 1:
        raise ValueError("trajectory must be one-dimensional")
    if initial.ndim != 1:
        raise ValueError("initial_block_lateralities must be one-dimensional")
    if int(n_blocks) <= 0 or int(block_steps) <= 0:
        raise ValueError("n_blocks and block_steps must be positive")
    if len(initial) != int(n_blocks):
        raise ValueError(
            f"expected {int(n_blocks)} initial block states, found {len(initial)}"
        )
    expected = int(n_blocks) * int(block_steps)
    if len(trajectory) != expected:
        raise ValueError(f"expected trajectory length {expected}, found {len(trajectory)}")
    if not np.isfinite(trajectory).all() or not np.isfinite(initial).all():
        raise ValueError("trajectory and initial block states must be finite")
    return trajectory.reshape(int(n_blocks), int(block_steps)), initial


def compute_block_aware_downward_variation(
    trajectory,
    initial_block_lateralities,
    n_blocks=10,
    block_steps=79,
):
    """Sum nonnegative decreases over real within-block transitions."""
    blocks, initial = _validated_blocks(
        trajectory, initial_block_lateralities, n_blocks, block_steps
    )
    total = 0.0
    for block_index, values in enumerate(blocks):
        with_initial = np.concatenate(([initial[block_index]], values))
        total += float(np.maximum(with_initial[:-1] - with_initial[1:], 0.0).sum())
    return float(total)


def downward_variation_comparison(
    controller_trajectory,
    controller_initial_states,
    mirror_trajectory,
    mirror_initial_states,
    n_blocks=10,
    block_steps=79,
):
    controller = compute_block_aware_downward_variation(
        controller_trajectory,
        controller_initial_states,
        n_blocks=n_blocks,
        block_steps=block_steps,
    )
    mirror = compute_block_aware_downward_variation(
        mirror_trajectory,
        mirror_initial_states,
        n_blocks=n_blocks,
        block_steps=block_steps,
    )
    improvement = float(mirror - controller)
    return {
        "downward_variation": controller,
        "mirror_downward_variation": mirror,
        "downward_variation_improvement": improvement,
        "downward_variation_win": bool(improvement > 0.0),
    }


def episode_metrics_v3(
    trajectory,
    block_avgs,
    initial_block_lateralities,
    n_blocks=10,
    block_steps=79,
):
    trajectory = np.asarray(trajectory, dtype=float)
    block_avgs = np.asarray(block_avgs, dtype=float)
    if len(block_avgs) != int(n_blocks):
        raise ValueError(f"expected {int(n_blocks)} block averages, found {len(block_avgs)}")
    return {
        "slope": compute_laterality_slope(block_avgs),
        "downward_variation": compute_block_aware_downward_variation(
            trajectory,
            initial_block_lateralities,
            n_blocks=n_blocks,
            block_steps=block_steps,
        ),
        "mean_laterality": float(np.mean(trajectory)) if len(trajectory) else float("nan"),
        "final_laterality": float(trajectory[-1]) if len(trajectory) else float("nan"),
    }


def episode_metrics_from_trace(rows, n_blocks=10, block_steps=79):
    rows = list(rows)
    expected = int(n_blocks) * int(block_steps)
    if len(rows) != expected:
        raise ValueError(f"expected {expected} trace rows, found {len(rows)}")
    ordered = sorted(rows, key=lambda row: (int(row["block_index"]), int(row["step_index"])))
    trajectory = np.asarray([float(row["lat_next"]) for row in ordered], dtype=float)
    initial = []
    block_avgs = []
    for block_index in range(int(n_blocks)):
        block_rows = [row for row in ordered if int(row["block_index"]) == block_index]
        if len(block_rows) != int(block_steps):
            raise ValueError(
                f"block {block_index} has {len(block_rows)} rows; expected {int(block_steps)}"
            )
        step_indices = sorted(int(row["step_index"]) for row in block_rows)
        if step_indices != list(range(int(block_steps))):
            raise ValueError(f"block {block_index} has duplicate or missing step indices")
        initial_values = {float(row["initial_block_laterality"]) for row in block_rows}
        if len(initial_values) != 1:
            raise ValueError(f"block {block_index} has inconsistent initial laterality")
        initial.append(initial_values.pop())
        block_avgs.append(float(np.mean([float(row["lat_next"]) for row in block_rows])))
    return episode_metrics_v3(
        trajectory,
        block_avgs,
        initial,
        n_blocks=n_blocks,
        block_steps=block_steps,
    )


__all__ = [
    "METRIC_SCHEMA_VERSION",
    "legacy_flattened_downward_volatility",
    "compute_block_aware_downward_variation",
    "downward_variation_comparison",
    "episode_metrics_v3",
    "episode_metrics_from_trace",
]
