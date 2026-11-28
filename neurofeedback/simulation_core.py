"""Shared simulator loading, reward, metric, and legacy episode helpers."""

import os
from collections import deque

import numpy as np

from neurofeedback.support_constraints import (
    SupportConfig,
    compute_reward_safe,
    get_local_valid_actions,
    summarize_diagnostics,
)


def load_seed_windows(subject, training_vector_dir, block_steps, lag_depth):
    seed_path = os.path.join(training_vector_dir, f"{subject}_rest_seed_windows.npy")
    if os.path.exists(seed_path):
        return np.load(seed_path).astype(np.float32)

    x_path = os.path.join(training_vector_dir, f"{subject}_X_vectors.npy")
    if os.path.exists(x_path):
        return np.load(x_path)[::block_steps, :lag_depth].astype(np.float32)
    return None


def load_simulators(subjects, simulator_dir, kernel_type, training_vector_dir,
                    block_steps, lag_depth, warn_missing=False):
    import joblib

    simulators = {}
    for subject in subjects:
        path = os.path.join(simulator_dir, f"gp_simulator_{subject}_{kernel_type}.joblib")
        if not os.path.exists(path):
            if warn_missing:
                print(f"  WARNING: Missing simulator for {subject}, skipping.")
            continue

        sim_data = joblib.load(path)
        if sim_data.get('rest_seed_windows') is None:
            sim_data['rest_seed_windows'] = load_seed_windows(
                subject, training_vector_dir, block_steps, lag_depth
            )
        simulators[subject] = sim_data
        if warn_missing:
            print(f"  Loaded {subject}")
    return simulators


def initial_lag_window(sim_data, lag_depth):
    seed_windows = sim_data.get('rest_seed_windows')
    if seed_windows is not None:
        seed_windows = np.asarray(seed_windows, dtype=np.float32)
        if seed_windows.ndim == 2:
            seed_windows = seed_windows[np.isfinite(seed_windows).all(axis=1)]
        if seed_windows.ndim == 2 and seed_windows.shape[1] == lag_depth and len(seed_windows):
            return seed_windows[np.random.randint(len(seed_windows))].tolist()
    return [0.0] * lag_depth


def simulator_step(sim_data, lag_window, nf_action, return_details=False):
    gp = sim_data['gp']
    X_scaler = sim_data['X_scaler']
    y_scaler = sim_data['y_scaler']

    features = np.array(list(lag_window) + [nf_action], dtype=np.float32).reshape(1, -1)
    if X_scaler is not None:
        features = X_scaler.transform(features)

    pred, std = gp.predict(features, return_std=True)
    if y_scaler is not None:
        pred = y_scaler.inverse_transform(pred.reshape(-1, 1)).ravel()[0]
    else:
        pred = float(pred[0])

    raw_pred = float(pred)
    pred = float(np.clip(raw_pred, -1.0, 1.0))
    noise = np.random.normal(0, 0.02)
    noisy_pred = pred + noise
    final_pred = float(np.clip(noisy_pred, -1.0, 1.0))
    if return_details:
        details = {
            "raw_pred_before_clip": raw_pred,
            "pred_after_first_clip": pred,
            "noise": float(noise),
            "final_pred": final_pred,
            "clipped_before_noise": bool(raw_pred != pred),
            "clipped_after_noise": bool(noisy_pred != final_pred),
            "gp_std": float(std[0]),
        }
        return final_pred, float(std[0]), details
    return final_pred, float(std[0])


def compute_reward(lat_prev, lat_next, volatility_weight=2.0):
    delta = lat_next - lat_prev
    if delta > 0:
        return delta
    if delta < 0:
        return volatility_weight * delta
    return 0.0


def compute_laterality_slope(block_avgs):
    x = np.arange(len(block_avgs), dtype=float)
    slope, _ = np.polyfit(x, block_avgs, 1)
    return float(slope)


def compute_downward_volatility(trajectory):
    diffs = np.diff(trajectory)
    return float(np.sum(diffs[diffs < 0]))


def run_episode(sim_data, bandit=None, use_mirror=False, n_blocks=10,
                block_steps=79, lag_depth=5, volatility_weight=2.0,
                return_actions=False, support_stats=None, support_config=None,
                return_diagnostics=False):
    support_config = support_config or SupportConfig(mode="off")
    should_collect_diagnostics = (
        return_diagnostics or (support_config.log_diagnostics and support_config.enabled)
    )
    trajectory = []
    block_avgs = []
    actions_taken = []
    step_diagnostics = []
    previous_action = None

    for block_index in range(n_blocks):
        lag_window = deque(initial_lag_window(sim_data, lag_depth), maxlen=lag_depth)
        current_lat = lag_window[0]
        block_lats = []

        for step_index in range(block_steps):
            context = np.array(list(lag_window), dtype=np.float32)
            support_diag = {}
            if use_mirror:
                nf_action = float(np.clip(current_lat, -1.0, 1.0))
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

            if should_collect_diagnostics:
                next_lat, gp_std, step_details = simulator_step(
                    sim_data, lag_window, nf_action, return_details=True
                )
            else:
                next_lat, gp_std = simulator_step(sim_data, lag_window, nf_action)
                step_details = {}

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
            current_lat = next_lat
            trajectory.append(next_lat)
            block_lats.append(next_lat)
            actions_taken.append(nf_action)

        block_avgs.append(np.mean(block_lats))

    result = (np.array(trajectory), np.array(block_avgs))
    if return_actions:
        result = result + (np.array(actions_taken),)
    if return_diagnostics:
        diagnostics = {
            "summary": summarize_diagnostics(step_diagnostics),
            "steps": step_diagnostics,
        }
        result = result + (diagnostics,)
    return result
