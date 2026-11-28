"""Reproducible simulation controls shared by the V2 and V3 runners.

Legacy callers should continue using ``simulation_core.py`` unchanged.  This
module adds explicit rest schedules, simulator-noise schedules, separated random
generators, and optional frozen held-out updates for the V2 runners.

The historical filename is retained because current V3 code imports this
audited implementation directly.
"""

import hashlib
import warnings
from collections import deque

import numpy as np

from neurofeedback.simulation_core import (
    compute_downward_volatility,
    compute_laterality_slope,
    compute_reward,
    load_seed_windows,
    load_simulators,
)
from neurofeedback.support_constraints import (
    SupportConfig,
    compute_reward_safe,
    get_local_valid_actions,
    summarize_diagnostics,
)


REST_SEED_MODES = {"balanced_permutation", "random_with_replacement", "ordered"}
MIRROR_MODES = {"bounded", "native"}


def stable_seed(base_seed, *parts):
    payload = "|".join([str(base_seed), *[str(part) for part in parts]])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], "little")
    return int((int(base_seed) + offset) % (2**32 - 1))


def make_rng(seed_or_rng=None):
    if isinstance(seed_or_rng, np.random.Generator):
        return seed_or_rng
    return np.random.default_rng(seed_or_rng)


def get_seed_windows(sim_data, lag_depth):
    seed_windows = sim_data.get("rest_seed_windows")
    if seed_windows is None:
        return None
    seed_windows = np.asarray(seed_windows, dtype=np.float32)
    if seed_windows.ndim == 2:
        seed_windows = seed_windows[np.isfinite(seed_windows).all(axis=1)]
    if seed_windows.ndim == 2 and seed_windows.shape[1] == lag_depth and len(seed_windows):
        return seed_windows
    return None


def make_rest_seed_indices(n_blocks, n_windows, mode="balanced_permutation", environment_rng=None):
    if mode not in REST_SEED_MODES:
        raise ValueError(f"Unsupported rest_seed_mode '{mode}'.")
    if n_windows <= 0:
        warnings.warn("No valid rest seed windows; using zero-window fallback.", RuntimeWarning)
        return [None] * int(n_blocks)

    rng = make_rng(environment_rng)
    if mode == "ordered":
        return [int(i % n_windows) for i in range(n_blocks)]
    if mode == "random_with_replacement":
        return [int(i) for i in rng.integers(0, n_windows, size=n_blocks)]

    indices = []
    while len(indices) < n_blocks:
        indices.extend([int(i) for i in rng.permutation(n_windows)])
    return indices[:n_blocks]


def gp_predict_original_units(sim_data, features, return_std=True):
    gp = sim_data["gp"]
    X_scaler = sim_data.get("X_scaler")
    y_scaler = sim_data.get("y_scaler")

    features = np.asarray(features, dtype=np.float32).reshape(1, -1)
    if X_scaler is not None:
        features = X_scaler.transform(features)

    pred, std = gp.predict(features, return_std=True)
    pred = float(pred[0])
    std = float(std[0])
    if y_scaler is not None:
        pred = float(y_scaler.inverse_transform(np.asarray([[pred]])).ravel()[0])
        std = gp_std_original_units(std, y_scaler)
    return (pred, std) if return_std else pred


def gp_std_original_units(std_scaled, y_scaler):
    if y_scaler is None:
        return float(std_scaled)
    return float(std_scaled) * float(np.asarray(y_scaler.scale_).ravel()[0])


def simulator_step_v2(
    sim_data,
    lag_window,
    nf_action,
    environment_rng=None,
    simulator_noise_value=None,
    simulator_noise_enabled=True,
    return_details=False,
):
    features = np.array(list(lag_window) + [nf_action], dtype=np.float32)
    raw_pred, gp_std = gp_predict_original_units(sim_data, features, return_std=True)
    pred = float(np.clip(raw_pred, -1.0, 1.0))

    if simulator_noise_enabled:
        if simulator_noise_value is None:
            noise = float(make_rng(environment_rng).normal(0.0, 0.02))
        else:
            noise = float(simulator_noise_value)
    else:
        noise = 0.0

    noisy_pred = pred + noise
    final_pred = float(np.clip(noisy_pred, -1.0, 1.0))
    if return_details:
        return final_pred, gp_std, {
            "raw_pred_before_clip": raw_pred,
            "pred_after_first_clip": pred,
            "noise": noise,
            "final_pred": final_pred,
            "clipped_before_noise": bool(raw_pred != pred),
            "clipped_after_noise": bool(noisy_pred != final_pred),
            "gp_std": gp_std,
        }
    return final_pred, gp_std


def _mirror_action(current_lat, mirror_mode):
    if mirror_mode == "bounded":
        return float(np.clip(current_lat, -0.70, 0.50))
    if mirror_mode == "native":
        return float(np.clip(current_lat, -1.0, 1.0))
    raise ValueError(f"Unsupported mirror_mode '{mirror_mode}'.")


def run_episode_v2(
    sim_data,
    bandit=None,
    use_mirror=False,
    n_blocks=10,
    block_steps=79,
    lag_depth=5,
    volatility_weight=2.0,
    return_actions=False,
    support_stats=None,
    support_config=None,
    return_diagnostics=False,
    update_bandit=True,
    policy_rng=None,
    environment_rng=None,
    rest_seed_mode="balanced_permutation",
    rest_seed_indices=None,
    simulator_noise_values=None,
    simulator_noise_enabled=True,
    mirror_mode="bounded",
):
    if mirror_mode not in MIRROR_MODES:
        raise ValueError(f"Unsupported mirror_mode '{mirror_mode}'.")
    support_config = support_config or SupportConfig(mode="off")
    environment_rng = make_rng(environment_rng)
    seed_windows = get_seed_windows(sim_data, lag_depth)

    if rest_seed_indices is None:
        n_windows = 0 if seed_windows is None else len(seed_windows)
        rest_seed_indices = make_rest_seed_indices(n_blocks, n_windows, rest_seed_mode, environment_rng)
    else:
        rest_seed_indices = [None if idx is None else int(idx) for idx in rest_seed_indices]
        if len(rest_seed_indices) != n_blocks:
            raise ValueError("rest_seed_indices length must equal n_blocks.")

    if simulator_noise_values is not None:
        simulator_noise_values = np.asarray(simulator_noise_values, dtype=float).reshape(-1)
        expected = n_blocks * block_steps
        if len(simulator_noise_values) != expected:
            raise ValueError(f"simulator_noise_values length must be {expected}.")

    should_collect_diagnostics = (
        return_diagnostics or (support_config.log_diagnostics and support_config.enabled)
    )
    trajectory = []
    block_avgs = []
    actions_taken = []
    step_diagnostics = []
    initial_laterality_per_block = []
    previous_action = None
    noise_values_used = []

    with random_state_context(policy_rng):
        for block_index in range(n_blocks):
            rest_idx = rest_seed_indices[block_index]
            if seed_windows is None or rest_idx is None:
                lag_values = [0.0] * lag_depth
            else:
                lag_values = seed_windows[int(rest_idx)].tolist()
            lag_window = deque(lag_values, maxlen=lag_depth)
            current_lat = float(lag_window[0])
            initial_laterality_per_block.append(current_lat)
            block_lats = []

            for step_index in range(block_steps):
                context = np.array(list(lag_window), dtype=np.float32)
                support_diag = {}
                if use_mirror:
                    nf_action = _mirror_action(current_lat, mirror_mode)
                else:
                    if support_config.enabled or return_diagnostics:
                        action_grid = getattr(bandit, "actions", np.asarray([], dtype=float))
                        valid_actions, support_diag = get_local_valid_actions(
                            context, action_grid, support_stats, support_config
                        )
                    else:
                        valid_actions = None

                    if support_config.use_hard_filter:
                        nf_action = bandit.select_action(context, candidate_actions=valid_actions)
                    else:
                        nf_action = bandit.select_action(context)
                    nf_action = float(nf_action)

                flat_step = block_index * block_steps + step_index
                supplied_noise = (
                    None if simulator_noise_values is None else simulator_noise_values[flat_step]
                )
                next_lat, gp_std, step_details = simulator_step_v2(
                    sim_data,
                    lag_window,
                    nf_action,
                    environment_rng=environment_rng,
                    simulator_noise_value=supplied_noise,
                    simulator_noise_enabled=simulator_noise_enabled,
                    return_details=True,
                )
                noise_values_used.append(float(step_details["noise"]))

                reward = np.nan
                reward_details = {}
                if not use_mirror and bandit is not None:
                    if support_config.use_safe_reward or should_collect_diagnostics:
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
                    else:
                        reward = compute_reward(current_lat, next_lat, volatility_weight)
                    if update_bandit:
                        bandit.update(context, nf_action, reward)

                if should_collect_diagnostics:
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
                current_lat = float(next_lat)
                trajectory.append(next_lat)
                block_lats.append(next_lat)
                actions_taken.append(nf_action)

            block_avgs.append(float(np.mean(block_lats)))

    diagnostics = {
        "summary": summarize_diagnostics(step_diagnostics),
        "steps": step_diagnostics,
        "rest_seed_indices": [None if idx is None else int(idx) for idx in rest_seed_indices],
        "initial_laterality_per_block": initial_laterality_per_block,
        "simulator_noise_values": noise_values_used,
        "simulator_noise_enabled": bool(simulator_noise_enabled),
        "mirror_mode": mirror_mode if use_mirror else None,
        "update_bandit": bool(update_bandit),
    }

    result = (np.array(trajectory), np.array(block_avgs))
    if return_actions:
        result = result + (np.array(actions_taken),)
    if return_diagnostics:
        result = result + (diagnostics,)
    return result


class random_state_context:
    """Temporarily route legacy np.random calls through a supplied Generator seed."""

    def __init__(self, rng=None):
        self.rng = rng
        self.state = None

    def __enter__(self):
        if self.rng is None:
            return
        rng = make_rng(self.rng)
        self.state = np.random.get_state()
        np.random.seed(int(rng.integers(0, 2**32 - 1)))

    def __exit__(self, exc_type, exc, tb):
        if self.state is not None:
            np.random.set_state(self.state)


def episode_metrics(trajectory, block_avgs):
    trajectory = np.asarray(trajectory, dtype=float)
    block_avgs = np.asarray(block_avgs, dtype=float)
    return {
        "slope": compute_laterality_slope(block_avgs),
        "downward_volatility": compute_downward_volatility(trajectory),
        "mean_laterality": float(np.mean(trajectory)) if len(trajectory) else float("nan"),
        "final_laterality": float(trajectory[-1]) if len(trajectory) else float("nan"),
    }


__all__ = [
    "REST_SEED_MODES",
    "MIRROR_MODES",
    "stable_seed",
    "make_rng",
    "load_seed_windows",
    "load_simulators",
    "get_seed_windows",
    "make_rest_seed_indices",
    "gp_std_original_units",
    "gp_predict_original_units",
    "simulator_step_v2",
    "run_episode_v2",
    "episode_metrics",
]
