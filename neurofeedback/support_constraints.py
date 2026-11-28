"""Training-support diagnostics, action filtering, and reward penalties."""

from dataclasses import dataclass

import numpy as np


VALID_MODES = {"off", "diagnostic", "soft", "hard"}


class _NumpyNearestNeighbors:
    def fit(self, X):
        self.X = np.asarray(X, dtype=np.float32)
        return self

    def kneighbors(self, X, n_neighbors=1):
        X = np.asarray(X, dtype=np.float32)
        distances = np.sqrt(((X[:, None, :] - self.X[None, :, :]) ** 2).sum(axis=2))
        order = np.argsort(distances, axis=1)[:, :n_neighbors]
        sorted_distances = np.take_along_axis(distances, order, axis=1)
        return sorted_distances, order


@dataclass
class SupportConfig:
    mode: str = "off"
    k_neighbors: int = 50
    action_percentiles: tuple = (5, 95)
    min_valid_actions: int = 3
    fallback_to_global: bool = True

    lambda_ood: float = 0.05
    lambda_jump: float = 0.1
    lambda_saturation: float = 0.1
    lambda_action_change: float = 0.0

    saturation_percentiles: tuple = (5, 95)
    jump_percentile: float = 95

    hard_action_filter: bool = True
    log_diagnostics: bool = True
    eps: float = 1e-8

    def __post_init__(self):
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unsupported support mode '{self.mode}'. Expected one of {sorted(VALID_MODES)}.")

    @property
    def enabled(self):
        return self.mode in {"diagnostic", "soft", "hard"}

    @property
    def use_safe_reward(self):
        return self.mode in {"soft", "hard"}

    @property
    def use_hard_filter(self):
        return self.mode == "hard"


def _as_config(config):
    return config if config is not None else SupportConfig(mode="off")


def _finite_rows(X, y=None):
    X = np.asarray(X, dtype=np.float32)
    mask = np.isfinite(X).all(axis=1)
    if y is not None:
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        mask &= np.isfinite(y)
        return X[mask], y[mask]
    return X[mask], None


def _empty_support_diag(action_grid):
    return {
        "local_action_low": np.nan,
        "local_action_high": np.nan,
        "local_action_median": np.nan,
        "nn_distance_min": np.nan,
        "nn_distance_mean": np.nan,
        "nn_distance_max": np.nan,
        "num_valid_actions": int(len(action_grid)),
        "used_global_fallback": False,
        "local_support_width": np.nan,
    }


def _neighbor_info(context, support_stats, config):
    nn_model = support_stats["nn_model"]
    n_samples = support_stats["n_samples"]
    k = max(1, min(config.k_neighbors, n_samples))
    distances, indices = nn_model.kneighbors(np.asarray(context, dtype=np.float32).reshape(1, -1), n_neighbors=k)
    distances = distances[0]
    indices = indices[0]
    neighbor_actions = support_stats["actions"][indices]
    low, high = np.percentile(neighbor_actions, config.action_percentiles)
    median = float(np.median(neighbor_actions))
    return distances, neighbor_actions, float(low), float(high), median


def build_support_stats(X_train, y_train=None, action_col=-1, lag_depth=5, config=None):
    config = _as_config(config)
    X_valid, y_valid = _finite_rows(X_train, y_train)
    if X_valid.shape[0] < 2:
        raise ValueError("Need at least 2 finite training rows to build support statistics.")

    contexts = X_valid[:, :lag_depth]
    actions = X_valid[:, action_col]
    full_inputs = X_valid

    lat_values = contexts.reshape(-1)
    if y_valid is not None:
        lat_values = np.concatenate([lat_values, y_valid])

    if y_valid is not None:
        jumps = np.abs(y_valid - X_valid[:, 0])
    else:
        jumps = np.abs(np.diff(X_valid[:, 0]))
    if len(jumps) == 0:
        jumps = np.array([0.0], dtype=np.float32)

    try:
        from sklearn.neighbors import NearestNeighbors
        nn_model = NearestNeighbors(n_neighbors=min(2, len(contexts)))
    except ModuleNotFoundError:
        nn_model = _NumpyNearestNeighbors()

    nn_model.fit(contexts)
    train_distances, _ = nn_model.kneighbors(contexts, n_neighbors=min(2, len(contexts)))
    second_distances = train_distances[:, 1] if train_distances.shape[1] > 1 else train_distances[:, 0]

    action_p_low, action_p_high = np.percentile(actions, config.action_percentiles)
    lat_p_low, lat_p_high = np.percentile(lat_values, config.saturation_percentiles)

    return {
        "contexts": contexts,
        "actions": actions,
        "full_inputs": full_inputs,
        "nn_model": nn_model,
        "global_action_p5": float(action_p_low),
        "global_action_p95": float(action_p_high),
        "lat_p5": float(lat_p_low),
        "lat_p95": float(lat_p_high),
        "jump_p95": float(np.percentile(jumps, config.jump_percentile)),
        "train_nn_dist_p50": float(np.percentile(second_distances, 50)),
        "train_nn_dist_p95": float(np.percentile(second_distances, 95)),
        "train_nn_dist_mean": float(np.mean(second_distances)),
        "lag_depth": lag_depth,
        "action_col": action_col,
        "n_samples": int(len(contexts)),
    }


def get_local_valid_actions(context, action_grid, support_stats, config):
    config = _as_config(config)
    action_grid = np.asarray(action_grid, dtype=float)
    if len(action_grid) == 0:
        action_grid = np.array([0.0], dtype=float)
        return action_grid, _empty_support_diag(action_grid)
    if not config.enabled or support_stats is None:
        return action_grid, _empty_support_diag(action_grid)

    distances, _, local_low, local_high, local_median = _neighbor_info(context, support_stats, config)
    valid_actions = action_grid
    used_global_fallback = False

    if config.use_hard_filter:
        valid_actions = action_grid[(action_grid >= local_low) & (action_grid <= local_high)]
        if len(valid_actions) < config.min_valid_actions:
            if config.fallback_to_global:
                global_low = support_stats["global_action_p5"]
                global_high = support_stats["global_action_p95"]
                valid_actions = action_grid[(action_grid >= global_low) & (action_grid <= global_high)]
                used_global_fallback = True
            if len(valid_actions) < config.min_valid_actions:
                order = np.argsort(np.abs(action_grid - local_median))
                valid_actions = action_grid[order[:max(1, min(config.min_valid_actions, len(action_grid)))]]

    if len(valid_actions) == 0:
        valid_actions = np.array([action_grid[np.argmin(np.abs(action_grid - local_median))]])

    diagnostics = {
        "local_action_low": local_low,
        "local_action_high": local_high,
        "local_action_median": local_median,
        "nn_distance_min": float(np.min(distances)),
        "nn_distance_mean": float(np.mean(distances)),
        "nn_distance_max": float(np.max(distances)),
        "num_valid_actions": int(len(valid_actions)),
        "used_global_fallback": bool(used_global_fallback),
        "local_support_width": float(local_high - local_low),
    }
    return valid_actions, diagnostics


def compute_ood_score(context, action, support_stats, config):
    config = _as_config(config)
    if support_stats is None:
        return 0.0, {}

    distances, _, local_low, local_high, _ = _neighbor_info(context, support_stats, config)
    nn_distance_min = float(np.min(distances))
    normalized_context_ood = nn_distance_min / (support_stats["train_nn_dist_p95"] + config.eps)

    if action < local_low:
        action_support_violation = float((local_low - action) ** 2)
    elif action > local_high:
        action_support_violation = float((action - local_high) ** 2)
    else:
        action_support_violation = 0.0

    ood_score = float(normalized_context_ood + action_support_violation)
    details = {
        "normalized_context_ood": float(normalized_context_ood),
        "action_support_violation": action_support_violation,
        "local_action_low": local_low,
        "local_action_high": local_high,
        "nn_distance_min": nn_distance_min,
        "nn_distance_mean": float(np.mean(distances)),
        "ood_score": ood_score,
    }
    return ood_score, details


def compute_reward_safe(lat_prev, lat_next, context, action, support_stats=None,
                        config=None, previous_action=None, volatility_weight=2.0,
                        return_details=False):
    config = _as_config(config)
    delta = float(lat_next - lat_prev)
    base_reward = delta if delta > 0 else volatility_weight * delta
    reward = float(base_reward)

    jump = abs(delta)
    jump_p95 = support_stats["jump_p95"] if support_stats is not None else np.inf
    jump_violation = float(max(0.0, jump - jump_p95))

    lat_p5 = support_stats["lat_p5"] if support_stats is not None else -np.inf
    lat_p95 = support_stats["lat_p95"] if support_stats is not None else np.inf
    saturation_low = float(max(0.0, lat_p5 - lat_next))
    saturation_high = float(max(0.0, lat_next - lat_p95))
    saturation_violation = float(saturation_low + saturation_high)

    ood_score, ood_details = compute_ood_score(context, action, support_stats, config)
    action_change_penalty = 0.0
    if previous_action is not None:
        action_change_penalty = float(config.lambda_action_change * (action - previous_action) ** 2)

    if config.use_safe_reward:
        reward -= config.lambda_jump * jump_violation ** 2
        reward -= config.lambda_saturation * (saturation_low ** 2 + saturation_high ** 2)
        reward -= config.lambda_ood * ood_score
        reward -= action_change_penalty

    details = {
        "base_reward": float(base_reward),
        "final_reward": float(reward),
        "delta": delta,
        "jump": float(jump),
        "jump_violation": jump_violation,
        "saturation_violation": saturation_violation,
        "saturation_low": saturation_low,
        "saturation_high": saturation_high,
        "ood_score": float(ood_score),
        "action_change_penalty": action_change_penalty,
    }
    details.update(ood_details)
    if return_details:
        return float(reward), details
    return float(reward)


def _values(step_diagnostics, key):
    vals = []
    for row in step_diagnostics:
        value = row.get(key, np.nan)
        if value is None:
            value = np.nan
        vals.append(value)
    return np.asarray(vals, dtype=float) if vals else np.asarray([], dtype=float)


def _nan_stat(step_diagnostics, key, fn):
    vals = _values(step_diagnostics, key)
    if len(vals) == 0 or np.isnan(vals).all():
        return np.nan
    return float(fn(vals))


def _nan_pct_positive(step_diagnostics, key):
    vals = _values(step_diagnostics, key)
    if len(vals) == 0 or np.isnan(vals).all():
        return np.nan
    return float(np.mean(vals > 0))


def summarize_diagnostics(step_diagnostics):
    return {
        "mean_ood_score": _nan_stat(step_diagnostics, "ood_score", np.nanmean),
        "max_ood_score": _nan_stat(step_diagnostics, "ood_score", np.nanmax),
        "mean_nn_distance": _nan_stat(step_diagnostics, "nn_distance_min", np.nanmean),
        "max_nn_distance": _nan_stat(step_diagnostics, "nn_distance_min", np.nanmax),
        "pct_saturated": _nan_pct_positive(step_diagnostics, "saturation_violation"),
        "pct_action_support_violation": _nan_pct_positive(step_diagnostics, "action_support_violation"),
        "pct_global_fallback": _nan_stat(step_diagnostics, "used_global_fallback", np.nanmean),
        "pct_clipped_before_noise": _nan_stat(step_diagnostics, "clipped_before_noise", np.nanmean),
        "pct_clipped_after_noise": _nan_stat(step_diagnostics, "clipped_after_noise", np.nanmean),
        "max_jump": _nan_stat(step_diagnostics, "jump", np.nanmax),
        "mean_jump": _nan_stat(step_diagnostics, "jump", np.nanmean),
        "mean_num_valid_actions": _nan_stat(step_diagnostics, "num_valid_actions", np.nanmean),
        "min_num_valid_actions": _nan_stat(step_diagnostics, "num_valid_actions", np.nanmin),
        "mean_local_support_width": _nan_stat(step_diagnostics, "local_support_width", np.nanmean),
        "mean_reward": _nan_stat(step_diagnostics, "reward", np.nanmean),
        "mean_final_laterality": _nan_stat(step_diagnostics, "lat_next", np.nanmean),
    }
