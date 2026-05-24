# optuna_optimize.py
# Hyperparameter optimization for RFF-TS Bandit controller using Optuna
# Objective: maximize mean slope improvement (bandit - mirror) across multiple seeds

import numpy as np
import joblib
import os
from collections import deque
import optuna
import warnings
from scipy.stats import trim_mean
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ═══════════════════════════ CONFIG ═══════════════════════════

SIMULATOR_DIR = r"C:\Users\bhara\OneDrive\Desktop\gp_patient_simulators_full"
SUBJECTS      = [f"xp10{i}" for i in range(1, 10)] + ["xp110"]
SIM_KERNEL    = "rational_quadratic"

N_BLOCKS    = 10
BLOCK_STEPS = 79
LAG_DEPTH   = 5
ACTION_BINS = 50
ACTION_LOW  = -0.70
ACTION_HIGH =  0.50

# Optuna settings
N_TRIALS      = 50       # number of hyperparameter combinations to try
EVAL_SEEDS    = [42, 0, 1]  # run each trial across 3 seeds for stability
N_JOBS        = 1         # set to 1 to avoid multiprocessing issues on Windows

# ═══════════════════════════ RFF THOMPSON BANDIT ═══════════════════════════

class RFFThompsonBandit:
    def __init__(self, n_features=100, lengthscale=1.0, alpha_rq=1.0,
                 prior_var=1.0, noise_var=0.1, exploration_scale=1.0):
        self.n_features        = n_features
        self.lengthscale       = lengthscale
        self.alpha_rq          = alpha_rq
        self.prior_var         = prior_var
        self.noise_var         = noise_var
        self.exploration_scale = exploration_scale
        self.actions           = np.linspace(ACTION_LOW, ACTION_HIGH, ACTION_BINS)
        self.W = self.b = self.mu = self.Sigma = self.dim_x = None

    def _sample_weights(self, d):
        tau = np.random.gamma(
            shape=self.alpha_rq,
            scale=1 / (self.alpha_rq * self.lengthscale ** 2),
            size=self.n_features
        )
        self.W = np.random.normal(0, np.sqrt(tau[:, None]), size=(self.n_features, d))
        self.b = np.random.uniform(0, 2 * np.pi, size=self.n_features)

    def _initialize(self, dim_x):
        self.dim_x = dim_x
        self._sample_weights(dim_x + 1)
        self.mu    = np.zeros(self.n_features)
        self.Sigma = self.prior_var * np.eye(self.n_features)

    def _phi(self, z):
        return np.sqrt(2 / self.n_features) * np.cos(self.W @ z + self.b)

    def _phi_batch(self, Z):
        return np.sqrt(2 / self.n_features) * np.cos(Z @ self.W.T + self.b)

    def select_action(self, context):
        if self.W is None:
            self._initialize(len(context))
        Z   = np.column_stack([np.tile(context, (len(self.actions), 1)), self.actions])
        Phi = self._phi_batch(Z)
        L   = np.linalg.cholesky(self.exploration_scale * self.Sigma + 1e-9 * np.eye(self.n_features))
        w_tilde = self.mu + L @ np.random.randn(self.n_features)
        return self.actions[np.argmax(Phi @ w_tilde)]

    def update(self, context, action, reward):
        if self.W is None:
            self._initialize(len(context))
        z     = np.concatenate([context, [action]])
        phi   = self._phi(z)
        v     = self.Sigma @ phi
        denom = self.noise_var + phi @ v
        self.Sigma -= np.outer(v, v) / denom
        self.Sigma  = (self.Sigma + self.Sigma.T) / 2
        self.mu    += v * (reward - phi @ self.mu) / denom

# ═══════════════════════════ LOAD SIMULATORS ═══════════════════════════

def load_all_simulators():
    simulators = {}
    for subj in SUBJECTS:
        path = os.path.join(SIMULATOR_DIR, f"gp_simulator_{subj}_{SIM_KERNEL}.joblib")
        if os.path.exists(path):
            simulators[subj] = joblib.load(path)
    return simulators

# ═══════════════════════════ SIMULATOR STEP ═══════════════════════════

def simulator_step(sim_data, lag_window, nf_action):
    gp       = sim_data['gp']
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

    pred  = float(np.clip(pred, -1.0, 1.0))
    noise = np.random.normal(0, 0.02)
    pred  = float(np.clip(pred + noise, -1.0, 1.0))

    return pred, float(std[0])

# ═══════════════════════════ REWARD FUNCTION ═══════════════════════════

def compute_reward(lat_prev, lat_next, volatility_weight=2.0):
    delta = lat_next - lat_prev
    if delta > 0:
        return delta
    elif delta < 0:
        return volatility_weight * delta
    return 0.0

# ═══════════════════════════ METRICS ═══════════════════════════

def compute_laterality_slope(block_avgs):
    x = np.arange(len(block_avgs), dtype=float)
    slope, _ = np.polyfit(x, block_avgs, 1)
    return float(slope)

# ═══════════════════════════ SINGLE EPISODE ═══════════════════════════

def run_episode(sim_data, bandit=None, use_mirror=False, seed_lat=0.0,
                volatility_weight=2.0):
    lag_window  = deque([seed_lat] * LAG_DEPTH, maxlen=LAG_DEPTH)
    current_lat = seed_lat
    trajectory  = []
    block_avgs  = []
    prev_action = 0.0

    for block in range(N_BLOCKS):
        block_lats = []
        for step in range(BLOCK_STEPS):
            context = np.array(list(lag_window), dtype=np.float32)

            if use_mirror:
                nf_action = float(np.clip(current_lat, -1.0, 1.0))
            else:
                nf_action = bandit.select_action(context)

            next_lat, _ = simulator_step(sim_data, lag_window, nf_action)

            if not use_mirror and bandit is not None:
                reward = compute_reward(current_lat, next_lat, volatility_weight)
                bandit.update(context, nf_action, reward)
                prev_action = nf_action

            lag_window.appendleft(next_lat)
            current_lat = next_lat
            trajectory.append(next_lat)
            block_lats.append(next_lat)

        block_avgs.append(np.mean(block_lats))

    return np.array(trajectory), np.array(block_avgs)

# ═══════════════════════════ LOOCV WITH PARAMS ═══════════════════════════

def run_loocv_with_params(simulators, params):
    subject_list      = list(simulators.keys())
    slope_improvements = []

    for test_subject in subject_list:
        train_subjects = [s for s in subject_list if s != test_subject]
        test_sim       = simulators[test_subject]

        bandit = RFFThompsonBandit(
            n_features        = 100,
            lengthscale       = params['lengthscale'],
            prior_var         = 1.0,
            noise_var         = params['noise_var'],
            exploration_scale = params['train_exploration']
        )

        for train_subj in train_subjects:
            for _ in range(params['train_repeats']):
                run_episode(simulators[train_subj], bandit=bandit,
                            volatility_weight=params['volatility_weight'])

        bandit.exploration_scale = params['eval_exploration']

        traj_bandit, blocks_bandit = run_episode(test_sim, bandit=bandit,
                                                  volatility_weight=params['volatility_weight'])
        traj_mirror, blocks_mirror = run_episode(test_sim, use_mirror=True)


        slope_b = compute_laterality_slope(blocks_bandit)
        slope_m = compute_laterality_slope(blocks_mirror)

        diffs_b  = np.diff(traj_bandit)
        diffs_m  = np.diff(traj_mirror)
        vol_b    = float(np.sum(diffs_b[diffs_b < 0]))
        vol_m    = float(np.sum(diffs_m[diffs_m < 0]))


        combined = 0.7 * (slope_b - slope_m) + 0.3 * ((vol_b - vol_m) / 200)
        slope_improvements.append(combined)


    trimmed  = trim_mean(slope_improvements, proportiontocut=0.1)
    win_rate = np.mean([1.0 if x > 0 else 0.0 for x in slope_improvements])
    combined = trimmed * win_rate
    return combined, np.std(slope_improvements)


# ═══════════════════════════ OPTUNA OBJECTIVE ═══════════════════════════

def objective(trial, simulators):
    params = {
        'lengthscale'      : trial.suggest_float('lengthscale',       0.1,   5.0,  log=True),
        'noise_var'        : trial.suggest_float('noise_var',         0.001, 0.2,  log=True),
        'train_exploration': trial.suggest_float('train_exploration',  0.1,   3.0),
        'eval_exploration' : trial.suggest_float('eval_exploration',   0.01,  0.3),
        'volatility_weight': trial.suggest_float('volatility_weight',  1.0,   5.0),
        'train_repeats'    : trial.suggest_int(  'train_repeats',      1,     5),
    }

    # Run across multiple seeds and average — prevents lucky seed exploitation
    seed_scores = []
    for seed in EVAL_SEEDS:
        np.random.seed(seed)
        score, _ = run_loocv_with_params(simulators, params)
        seed_scores.append(score)

    return -np.median(seed_scores)


# ═══════════════════════════ MAIN ═══════════════════════════

def main():
    print("Loading simulators...")
    simulators = load_all_simulators()
    print(f"Loaded {len(simulators)} simulators")

    print(f"\nStarting Optuna optimization ({N_TRIALS} trials, {len(EVAL_SEEDS)} seeds each)...")
    print(f"Estimated runtime: ~{N_TRIALS * len(EVAL_SEEDS) * 0.5:.0f}–{N_TRIALS * len(EVAL_SEEDS) * 1.5:.0f} minutes\n")

    study = optuna.create_study(
        direction  = 'minimize',
        study_name = 'rff_ts_bandit_optimization',
        sampler    = optuna.samplers.TPESampler(seed=42)
    )

    def print_callback(study, trial):
        print(f"  Trial {trial.number:>3} | score: {-trial.value:+.6f} | "
            f"best so far: {-study.best_value:+.6f} | "
            f"params: lr={trial.params.get('lengthscale', 0):.3f} "
            f"nv={trial.params.get('noise_var', 0):.4f} "
            f"te={trial.params.get('train_exploration', 0):.2f} "
            f"ee={trial.params.get('eval_exploration', 0):.2f}")

    study.optimize(
        lambda trial: objective(trial, simulators),
        n_trials=N_TRIALS,
        n_jobs=N_JOBS,
        show_progress_bar=True,
        callbacks=[print_callback]
    )


    # ── Results ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("OPTIMIZATION COMPLETE")
    print(f"{'='*60}")
    print(f"\nBest trial: #{study.best_trial.number}")
    print(f"Best mean slope improvement: {-study.best_value:+.6f}")
    print(f"\nBest parameters:")
    for k, v in study.best_params.items():
        print(f"  {k:<22} : {v}")

    # Show top 5 trials
    print(f"\n{'='*60}")
    print("TOP 5 TRIALS")
    print(f"{'='*60}")
    sorted_trials = sorted(study.trials, key=lambda t: t.value)
    for i, t in enumerate(sorted_trials[:5]):
        print(f"\nRank {i+1} — Trial #{t.number}  |  score: {-t.value:+.6f}")
        for k, v in t.params.items():
            print(f"  {k:<22} : {v:.4f}" if isinstance(v, float) else f"  {k:<22} : {v}")

    # Save results
    import json
    out = {
        'best_params' : study.best_params,
        'best_score'  : -study.best_value,
        'top5'        : [
            {'trial': t.number, 'score': -t.value, 'params': t.params}
            for t in sorted_trials[:5]
        ]
    }
    out_path = r"C:\Users\bhara\OneDrive\Desktop\optuna_results.json"
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to: {out_path}")

    # ── Importance plot ───────────────────────────────────────────────────
    try:
        import matplotlib.pyplot as plt
        importances = optuna.importance.get_param_importances(study)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(list(importances.keys()), list(importances.values()), color='#2196F3')
        ax.set_xlabel('Importance')
        ax.set_title('Hyperparameter Importance')
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(r"C:\Users\bhara\OneDrive\Desktop\optuna_importance.png", dpi=150)
        plt.show()
        print("Importance plot saved.")
    except Exception as e:
        print(f"Could not generate importance plot: {e}")

if __name__ == "__main__":
    main()