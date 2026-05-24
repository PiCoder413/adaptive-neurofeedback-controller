import os
from collections import deque

import numpy as np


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


def simulator_step(sim_data, lag_window, nf_action):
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

    pred = float(np.clip(pred, -1.0, 1.0))
    noise = np.random.normal(0, 0.02)
    pred = float(np.clip(pred + noise, -1.0, 1.0))
    return pred, float(std[0])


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
                return_actions=False):
    trajectory = []
    block_avgs = []
    actions_taken = []

    for _ in range(n_blocks):
        lag_window = deque(initial_lag_window(sim_data, lag_depth), maxlen=lag_depth)
        current_lat = lag_window[0]
        block_lats = []

        for _ in range(block_steps):
            context = np.array(list(lag_window), dtype=np.float32)
            if use_mirror:
                nf_action = float(np.clip(current_lat, -1.0, 1.0))
            else:
                nf_action = bandit.select_action(context)

            next_lat, _ = simulator_step(sim_data, lag_window, nf_action)

            if not use_mirror and bandit is not None:
                reward = compute_reward(current_lat, next_lat, volatility_weight)
                bandit.update(context, nf_action, reward)

            lag_window.appendleft(next_lat)
            current_lat = next_lat
            trajectory.append(next_lat)
            block_lats.append(next_lat)
            actions_taken.append(nf_action)

        block_avgs.append(np.mean(block_lats))

    result = (np.array(trajectory), np.array(block_avgs))
    if return_actions:
        result = result + (np.array(actions_taken),)
    return result
