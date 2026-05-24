# final_loocv_integration.py
# Full LOOCV integration: RFF-TS Bandit controller vs Mirror Feedback baseline
# Evaluated across 10 GP patient simulators

import numpy as np
import joblib
import os
from collections import deque
import matplotlib.pyplot as plt

# ═══════════════════════════ CONFIG ═══════════════════════════

SIMULATOR_DIR = r"C:\Users\bhara\OneDrive\Desktop\gp_patient_simulators_full"
SUBJECTS = [f"xp10{i}" for i in range(1, 10)] + ["xp110"]

SIM_KERNEL_TYPE = "rational_quadratic"

N_BLOCKS       = 10
BLOCK_STEPS    = 79
LAG_DEPTH      = 5
ACTION_LOW     = -0.70
ACTION_HIGH    =  0.50
ACTION_BINS    = 50

# Bandit config (Optuna optimized)
N_RFF_FEATURES      = 100
BANDIT_KERNEL       = "rational_quadratic"
PRIOR_VAR           = 1.0
NOISE_VAR           = 0.01
TRAIN_EXPLORATION   = 1.0337
EVAL_EXPLORATION    = 0.1023
VOLATILITY_WEIGHT   = 2.7084
N_TRAIN_EPISODES    = 2

EVAL_SEEDS = [42, 0, 1]

# ═══════════════════════════ RFF THOMPSON BANDIT ═══════════════════════════

class RFFThompsonBandit:
    def __init__(self, n_features=100, kernel_type='rbf', lengthscale=0.5426,
                 alpha_rq=1.0, nu_matern=1.5, prior_var=1.0, noise_var=0.1,
                 exploration_scale=1.0):
        self.n_features        = n_features
        self.kernel_type       = kernel_type.lower()
        self.lengthscale       = lengthscale
        self.alpha_rq          = alpha_rq
        self.nu_matern         = nu_matern
        self.prior_var         = prior_var
        self.noise_var         = noise_var
        self.exploration_scale = exploration_scale
        self.actions           = np.linspace(ACTION_LOW, ACTION_HIGH, ACTION_BINS)
        self.W = self.b = self.mu = self.Sigma = self.dim_x = None

    def _sample_weights(self, d):
        if self.kernel_type == 'rbf':
            W = np.random.normal(0, 1/self.lengthscale, size=(self.n_features, d))
        elif self.kernel_type == 'rational_quadratic':
            tau = np.random.gamma(shape=self.alpha_rq,
                                  scale=1/(self.alpha_rq * self.lengthscale**2),
                                  size=self.n_features)
            W = np.random.normal(0, np.sqrt(tau[:, None]), size=(self.n_features, d))
        elif self.kernel_type == 'matern':
            z = np.random.normal(0, 1, size=(self.n_features, d))
            v = np.random.gamma(shape=self.nu_matern, scale=2, size=self.n_features)
            u = z * np.sqrt(2 * self.nu_matern / v[:, None])
            W = (self.lengthscale / np.sqrt(2 * self.nu_matern)) * u
        else:
            raise ValueError(f"Unknown kernel: {self.kernel_type}")
        self.W = W
        self.b = np.random.uniform(0, 2*np.pi, size=self.n_features)

    def _initialize(self, dim_x):
        self.dim_x = dim_x
        self._sample_weights(dim_x + 1)
        self.mu    = np.zeros(self.n_features)
        self.Sigma = self.prior_var * np.eye(self.n_features)

    def _phi(self, z):
        return np.sqrt(2/self.n_features) * np.cos(self.W @ z + self.b)

    def _phi_batch(self, Z):
        return np.sqrt(2/self.n_features) * np.cos(Z @ self.W.T + self.b)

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
        path = os.path.join(SIMULATOR_DIR, f"gp_simulator_{subj}_{SIM_KERNEL_TYPE}.joblib")
        if not os.path.exists(path):
            print(f"  WARNING: Missing simulator for {subj}, skipping.")
            continue
        simulators[subj] = joblib.load(path)
        print(f"  Loaded {subj}")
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

def compute_reward(lat_prev, lat_next, action_prev, action_curr):
    delta = lat_next - lat_prev
    if delta > 0:
        return delta
    elif delta < 0:
        return VOLATILITY_WEIGHT * delta
    return 0.0

# ═══════════════════════════ METRICS ═══════════════════════════

def compute_laterality_slope(block_avgs):
    x = np.arange(len(block_avgs), dtype=float)
    slope, _ = np.polyfit(x, block_avgs, 1)
    return float(slope)

def compute_downward_volatility(trajectory):
    diffs = np.diff(trajectory)
    return float(np.sum(diffs[diffs < 0]))

# ═══════════════════════════ SINGLE EPISODE ═══════════════════════════

def run_episode(sim_data, bandit=None, use_mirror=False, seed_lat=0.0):
    lag_window    = deque([seed_lat] * LAG_DEPTH, maxlen=LAG_DEPTH)
    current_lat   = seed_lat
    trajectory    = []
    block_avgs    = []
    actions_taken = []

    for block in range(N_BLOCKS):
        block_lats  = []
        prev_action = 0.0
        for step in range(BLOCK_STEPS):
            context = np.array(list(lag_window), dtype=np.float32)

            if use_mirror:
                nf_action = float(np.clip(current_lat, -1.0, 1.0))
            else:
                nf_action = bandit.select_action(context)

            next_lat, _ = simulator_step(sim_data, lag_window, nf_action)

            if not use_mirror and bandit is not None:
                reward = compute_reward(current_lat, next_lat, prev_action, nf_action)
                prev_action = nf_action
                bandit.update(context, nf_action, reward)

            lag_window.appendleft(next_lat)
            current_lat = next_lat
            trajectory.append(next_lat)
            block_lats.append(next_lat)
            actions_taken.append(nf_action)

        block_avgs.append(np.mean(block_lats))

    return np.array(trajectory), np.array(block_avgs), np.array(actions_taken)

# ═══════════════════════════ LOOCV LOOP ═══════════════════════════

def run_loocv(simulators):
    all_results  = []
    subject_list = list(simulators.keys())

    for i, test_subject in enumerate(subject_list):
        print(f"\n{'='*60}")
        print(f"Fold {i+1}/{len(subject_list)}  —  held-out: {test_subject}")
        print(f"{'='*60}")

        train_subjects = [s for s in subject_list if s != test_subject]
        test_sim       = simulators[test_subject]

        bandit = RFFThompsonBandit(
            n_features=N_RFF_FEATURES, kernel_type=BANDIT_KERNEL,
            prior_var=PRIOR_VAR, noise_var=NOISE_VAR,
            exploration_scale=TRAIN_EXPLORATION
        )

        for train_subj in train_subjects:
            print(f"  Training on {train_subj}...")
            for _ in range(N_TRAIN_EPISODES):
                run_episode(simulators[train_subj], bandit=bandit, use_mirror=False)

        print(f"  Evaluating on {test_subject}...")
        bandit.exploration_scale = EVAL_EXPLORATION

        traj_bandit, blocks_bandit, actions_bandit = run_episode(test_sim, bandit=bandit, use_mirror=False)
        traj_mirror, blocks_mirror, actions_mirror = run_episode(test_sim, use_mirror=True)

        slope_b = compute_laterality_slope(blocks_bandit)
        slope_m = compute_laterality_slope(blocks_mirror)
        vol_b   = compute_downward_volatility(traj_bandit)
        vol_m   = compute_downward_volatility(traj_mirror)

        result = {
            'subject':           test_subject,
            'slope_bandit':      slope_b,
            'slope_mirror':      slope_m,
            'volatility_bandit': vol_b,
            'volatility_mirror': vol_m,
            'mean_lat_bandit':   float(np.mean(traj_bandit)),
            'mean_lat_mirror':   float(np.mean(traj_mirror)),
            'traj_bandit':       traj_bandit,
            'traj_mirror':       traj_mirror,
            'blocks_bandit':     blocks_bandit,
            'blocks_mirror':     blocks_mirror,
            'actions_bandit':    actions_bandit,
            'actions_mirror':    actions_mirror,
        }
        all_results.append(result)
        print(f"  Bandit  → slope: {slope_b:+.5f}   volatility: {vol_b:.5f}")
        print(f"  Mirror  → slope: {slope_m:+.5f}   volatility: {vol_m:.5f}")

    return all_results

# ═══════════════════════════ PER-SEED SUMMARY ═══════════════════════════

def get_seed_summary(results, seed):
    slopes_b = np.array([r['slope_bandit']      for r in results])
    slopes_m = np.array([r['slope_mirror']      for r in results])
    vols_b   = np.array([r['volatility_bandit'] for r in results])
    vols_m   = np.array([r['volatility_mirror'] for r in results])
    lats_b   = np.array([r['mean_lat_bandit']   for r in results])
    lats_m   = np.array([r['mean_lat_mirror']   for r in results])

    summary = {
        'seed':               seed,
        'slope_wins':         int(sum(slopes_b > slopes_m)),
        'vol_wins':           int(sum(vols_b > vols_m)),
        'both_wins':          int(sum((slopes_b > slopes_m) & (vols_b > vols_m))),
        'neither_wins':       int(sum((slopes_b <= slopes_m) & (vols_b <= vols_m))),
        'mean_delta_lat':     float(np.mean(lats_b - lats_m)),
        'mean_delta_slope':   float(np.mean(slopes_b - slopes_m)),
        'median_delta_slope': float(np.median(slopes_b - slopes_m)),
        'std_delta_slope':    float(np.std(slopes_b - slopes_m)),
        'bandit_positive_slope': int(np.sum(slopes_b > 0)),
        'mirror_positive_slope': int(np.sum(slopes_m > 0)),
        'results':            results,
    }

    print(f"\n  Seed {seed} results:")
    print(f"    Slope wins        : {summary['slope_wins']}/10")
    print(f"    Volatility wins   : {summary['vol_wins']}/10")
    print(f"    Both wins         : {summary['both_wins']}/10")
    print(f"    Mirror wins both  : {summary['neither_wins']}/10")
    print(f"    Δ mean laterality : {summary['mean_delta_lat']:+.4f}")
    print(f"    Mean Δ slope      : {summary['mean_delta_slope']:+.5f}")
    print(f"    Positive slope    : Bandit {summary['bandit_positive_slope']}/10 | Mirror {summary['mirror_positive_slope']}/10")

    return summary

# ═══════════════════════════ FINAL AGGREGATE SUMMARY ═══════════════════════

def print_final_summary(seed_summaries):
    print(f"\n{'='*70}")
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║        FINAL RESULTS — GP-TS BANDIT vs MIRROR FEEDBACK          ║")
    print(f"║        Seeds evaluated: {EVAL_SEEDS}                          ║")
    print("╚══════════════════════════════════════════════════════════════════╝")

    slope_wins   = [s['slope_wins']         for s in seed_summaries]
    vol_wins     = [s['vol_wins']           for s in seed_summaries]
    both_wins    = [s['both_wins']          for s in seed_summaries]
    neither_wins = [s['neither_wins']       for s in seed_summaries]
    delta_lats   = [s['mean_delta_lat']     for s in seed_summaries]
    delta_slopes = [s['mean_delta_slope']   for s in seed_summaries]
    pos_slopes_b = [s['bandit_positive_slope'] for s in seed_summaries]
    pos_slopes_m = [s['mirror_positive_slope'] for s in seed_summaries]

    print(f"\n  {'METRIC':<35} {'SEED 42':>8} {'SEED 0':>8} {'SEED 1':>8} {'MEAN±STD':>14}")
    print(f"  {'-'*78}")
    print(f"  {'Slope wins (bandit > mirror)':<35} "
          f"{slope_wins[0]:>7}/10 {slope_wins[1]:>7}/10 {slope_wins[2]:>7}/10 "
          f"  {np.mean(slope_wins):.1f}±{np.std(slope_wins):.1f}/10")
    print(f"  {'Volatility wins (bandit > mirror)':<35} "
          f"{vol_wins[0]:>7}/10 {vol_wins[1]:>7}/10 {vol_wins[2]:>7}/10 "
          f"  {np.mean(vol_wins):.1f}±{np.std(vol_wins):.1f}/10")
    print(f"  {'Both metrics wins':<35} "
          f"{both_wins[0]:>7}/10 {both_wins[1]:>7}/10 {both_wins[2]:>7}/10 "
          f"  {np.mean(both_wins):.1f}±{np.std(both_wins):.1f}/10")
    print(f"  {'Mirror wins both':<35} "
          f"{neither_wins[0]:>7}/10 {neither_wins[1]:>7}/10 {neither_wins[2]:>7}/10 "
          f"  {np.mean(neither_wins):.1f}±{np.std(neither_wins):.1f}/10")
    print(f"  {'Bandit positive slope':<35} "
          f"{pos_slopes_b[0]:>7}/10 {pos_slopes_b[1]:>7}/10 {pos_slopes_b[2]:>7}/10 "
          f"  {np.mean(pos_slopes_b):.1f}±{np.std(pos_slopes_b):.1f}/10")
    print(f"  {'Mirror positive slope':<35} "
          f"{pos_slopes_m[0]:>7}/10 {pos_slopes_m[1]:>7}/10 {pos_slopes_m[2]:>7}/10 "
          f"  {np.mean(pos_slopes_m):.1f}±{np.std(pos_slopes_m):.1f}/10")
    print(f"  {'Mean Δ laterality':<35} "
          f"{delta_lats[0]:>+8.3f} {delta_lats[1]:>+8.3f} {delta_lats[2]:>+8.3f} "
          f"  {np.mean(delta_lats):+.3f}±{np.std(delta_lats):.3f}")
    print(f"  {'Mean Δ slope':<35} "
          f"{delta_slopes[0]:>+8.4f} {delta_slopes[1]:>+8.4f} {delta_slopes[2]:>+8.4f} "
          f"  {np.mean(delta_slopes):+.4f}±{np.std(delta_slopes):.4f}")

    print(f"\n{'='*70}")
    print("  ONE-LINER SUMMARY FOR ABSTRACT:")
    print(f"{'='*70}")
    print(f"  The GP-TS bandit outperformed mirror feedback on laterality slope in")
    print(f"  {min(slope_wins)}-{max(slope_wins)}/10 patients and on both slope and stability in")
    print(f"  {min(both_wins)}-{max(both_wins)}/10 patients across 3 random seeds, maintaining a mean")
    print(f"  laterality of {np.mean(delta_lats):+.3f} above mirror feedback (±{np.std(delta_lats):.3f}).")
    print(f"{'='*70}")

# ═══════════════════════════ GRAPHS ═══════════════════════════

def plot_results(results, seed_label=""):
    subjects = [r['subject'] for r in results]
    slopes_b = [r['slope_bandit']      for r in results]
    slopes_m = [r['slope_mirror']      for r in results]
    vols_b   = [r['volatility_bandit'] for r in results]
    vols_m   = [r['volatility_mirror'] for r in results]

    x     = np.arange(len(subjects))
    width = 0.35
    C_B   = '#2196F3'
    C_M   = '#FF9800'

    # ── Figure 1: Slope comparison ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width/2, slopes_b, width, label='GP-TS Bandit',    color=C_B, alpha=0.85, edgecolor='white')
    ax.bar(x + width/2, slopes_m, width, label='Mirror Feedback', color=C_M, alpha=0.85, edgecolor='white')
    ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
    ax.axhline(np.mean(slopes_b), color=C_B, linewidth=1.2, linestyle=':', alpha=0.7,
               label=f'Bandit mean ({np.mean(slopes_b):+.5f})')
    ax.axhline(np.mean(slopes_m), color=C_M, linewidth=1.2, linestyle=':', alpha=0.7,
               label=f'Mirror mean ({np.mean(slopes_m):+.5f})')
    ax.set_xlabel('Patient', fontsize=12)
    ax.set_ylabel('Laterality Slope', fontsize=12)
    ax.set_title(f'Laterality Slope per Patient {seed_label}\n(Higher = better)', fontsize=13)
    ax.set_xticks(x); ax.set_xticklabels(subjects, rotation=45, ha='right')
    ax.legend(fontsize=10); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results_slope_comparison{seed_label}.png', dpi=150)
    plt.show()

    # ── Figure 2: Volatility comparison ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width/2, vols_b, width, label='GP-TS Bandit',    color=C_B, alpha=0.85, edgecolor='white')
    ax.bar(x + width/2, vols_m, width, label='Mirror Feedback', color=C_M, alpha=0.85, edgecolor='white')
    ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_xlabel('Patient', fontsize=12); ax.set_ylabel('Downward Volatility Score', fontsize=12)
    ax.set_title(f'Downward Volatility per Patient {seed_label}\n(Less negative = better)', fontsize=13)
    ax.set_xticks(x); ax.set_xticklabels(subjects, rotation=45, ha='right')
    ax.legend(fontsize=10); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results_volatility_comparison{seed_label}.png', dpi=150)
    plt.show()

    # ── Figure 3: Delta slope ──────────────────────────────────────────────
    slope_diffs = [b - m for b, m in zip(slopes_b, slopes_m)]
    colors_diff = [C_B if d > 0 else C_M for d in slope_diffs]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x, slope_diffs, color=colors_diff, alpha=0.85, edgecolor='white')
    ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
    ax.axhline(np.mean(slope_diffs), color='black', linewidth=1.2, linestyle=':', alpha=0.7,
               label=f'Mean Δ ({np.mean(slope_diffs):+.5f})')
    ax.set_xlabel('Patient', fontsize=12); ax.set_ylabel('Δ Slope (Bandit − Mirror)', fontsize=12)
    ax.set_title(f'Per-Patient Slope Improvement {seed_label}\n(Blue = bandit better)', fontsize=13)
    ax.set_xticks(x); ax.set_xticklabels(subjects, rotation=45, ha='right')
    ax.legend(fontsize=10); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results_slope_delta{seed_label}.png', dpi=150)
    plt.show()

    # ── Figure 4: Full trajectories + NF actions ──────────────────────────
    ncols = 2
    nrows = (len(results) + 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 3.5))
    axes = axes.flatten()
    for idx, r in enumerate(results):
        ax    = axes[idx]
        steps = np.arange(len(r['traj_bandit']))
        ax.plot(steps, r['traj_bandit'], color=C_B, linewidth=1.1, alpha=0.9, label='Laterality (Bandit)')
        ax.plot(steps, r['traj_mirror'], color=C_M, linewidth=1.1, alpha=0.9, label='Laterality (Mirror)')
        ax.axhline(0, color='black', linewidth=0.5, linestyle='--', alpha=0.4)
        for b in range(1, N_BLOCKS):
            ax.axvline(b * BLOCK_STEPS, color='grey', linewidth=0.5, linestyle=':', alpha=0.4)
        ax.set_ylabel('Laterality', fontsize=8); ax.tick_params(labelsize=7)
        ax2 = ax.twinx()
        ax2.plot(steps, r['actions_bandit'], color='green', linewidth=0.7, alpha=0.5, linestyle=':', label='NF Action')
        ax2.set_ylabel('NF Action', fontsize=8, color='green'); ax2.tick_params(labelsize=6, colors='green')
        ax2.set_ylim(-1.1, 1.1)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=6)
        ax.set_title(f"{r['subject']}  |  B:{r['slope_bandit']:+.4f}  M:{r['slope_mirror']:+.4f}", fontsize=9)
        ax.set_xlabel('Step', fontsize=8); ax.grid(alpha=0.2)
    for idx in range(len(results), len(axes)):
        axes[idx].set_visible(False)
    fig.suptitle(f'Full Trajectories + NF Actions {seed_label}', fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(f'results_trajectories{seed_label}.png', dpi=150, bbox_inches='tight')
    plt.show()

    # ── Figure 5: Block averages + trend lines ─────────────────────────────
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 3.5))
    axes    = axes.flatten()
    block_x = np.arange(N_BLOCKS, dtype=float)
    for idx, r in enumerate(results):
        ax = axes[idx]
        ax.plot(block_x, r['blocks_bandit'], 'o-', color=C_B, linewidth=1.5, markersize=4, label='GP-TS Bandit')
        ax.plot(block_x, r['blocks_mirror'], 's-', color=C_M, linewidth=1.5, markersize=4, label='Mirror Feedback')
        for vals, col in [(r['blocks_bandit'], C_B), (r['blocks_mirror'], C_M)]:
            m, b = np.polyfit(block_x, vals, 1)
            ax.plot(block_x, m * block_x + b, '--', color=col, linewidth=1.0, alpha=0.6)
        ax.axhline(0, color='black', linewidth=0.5, linestyle='--', alpha=0.4)
        ax.set_title(f"{r['subject']}  |  B:{r['slope_bandit']:+.4f}  M:{r['slope_mirror']:+.4f}", fontsize=9)
        ax.set_xlabel('Block', fontsize=8); ax.set_ylabel('Mean Laterality', fontsize=8)
        ax.tick_params(labelsize=7); ax.legend(fontsize=7); ax.grid(alpha=0.2)
    for idx in range(len(results), len(axes)):
        axes[idx].set_visible(False)
    fig.suptitle(f'Block-Average Laterality + Trend Lines {seed_label}', fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(f'results_block_slopes{seed_label}.png', dpi=150, bbox_inches='tight')
    plt.show()

# ═══════════════════════════ MAIN ═══════════════════════════

def main():
    print("Loading GP patient simulators...")
    simulators = load_all_simulators()

    if len(simulators) < 2:
        print("ERROR: Need at least 2 simulators for LOOCV.")
        return

    print(f"\nLoaded {len(simulators)}/{len(SUBJECTS)} simulators")
    print(f"Bandit kernel       : {BANDIT_KERNEL}")
    print(f"Train explore       : {TRAIN_EXPLORATION}   Eval explore: {EVAL_EXPLORATION}")
    print(f"Noise var           : {NOISE_VAR}   Volatility weight: {VOLATILITY_WEIGHT}")
    print(f"Train episodes/pat  : {N_TRAIN_EPISODES}")
    print(f"Seeds               : {EVAL_SEEDS}")

    seed_summaries = []

    print(f"\n{'='*70}")
    print("RUNNING LOOCV ACROSS ALL SEEDS")
    print(f"{'='*70}")

    for seed in EVAL_SEEDS:
        print(f"\n{'━'*70}")
        print(f"  SEED {seed}")
        print(f"{'━'*70}")
        np.random.seed(seed)
        results = run_loocv(simulators)
        summary = get_seed_summary(results, seed)
        seed_summaries.append(summary)
        print(f"\n  Generating graphs for seed {seed}...")
        plot_results(results, seed_label=f"_seed{seed}")

    print_final_summary(seed_summaries)

if __name__ == "__main__":
    main()