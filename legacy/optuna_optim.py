"""
================================================================================
OPTUNA HYPERPARAMETER OPTIMIZATION FOR RFF-TS BANDIT CONTROLLER
================================================================================

PURPOSE:
--------
This script performs automated hyperparameter tuning for the Random Fourier Features
Thompson Sampling (RFF-TS) bandit controller using Optuna. The goal is to find the
optimal hyperparameters that maximize the bandit's performance relative to a mirror
feedback baseline across multiple patient simulators.

KEY OBJECTIVE:
--------------
Maximize: mean(slope_improvement) where slope_improvement = (bandit_slope - mirror_slope)
- Evaluated across 10 patient GP simulators using Leave-One-Out Cross-Validation (LOOCV)
- Each trial is tested across 3 random seeds to ensure robustness against lucky seeds

HOW IT WORKS:
-------------
1. LOOCV Loop: For each patient, train on 9 patients, test on the held-out patient
2. Training Phase: Run episodes on training patients to build the bandit's knowledge
3. Evaluation Phase: Test the trained bandit on the held-out patient
4. Comparison: Compare bandit performance vs mirror feedback baseline
5. Optimization: Optuna suggests new hyperparameters based on previous results

ARCHITECTURE OVERVIEW:
----------------------
[GP Simulators] → [RFF-TS Bandit] → [LOOCV Evaluation] → [Optuna Optimizer]
      ↓                ↓                    ↓                  ↓
  Patient data    Learns optimal      Computes metrics    Suggests better
  (10 patients)   NF actions          (slope, volatility)  hyperparameters

================================================================================
"""

import numpy as np

from neurofeedback.rff_bandit import RFFThompsonBandit
from neurofeedback.simulation_core import (
    compute_downward_volatility,
    compute_laterality_slope,
    load_simulators,
    run_episode,
)
import warnings

# Suppress warnings for cleaner output during optimization
warnings.filterwarnings('ignore')

# ═══════════════════════════ CONFIGURATION SECTION ═══════════════════════════
# These parameters control the simulation environment and optimization process

# Path to directory containing pre-trained GP patient simulators
# Each simulator is a .joblib file containing: gp model, X_scaler, y_scaler
SIMULATOR_DIR = r"C:\Users\bhara\OneDrive\Desktop\gp_patient_simulators_full"
TRAINING_VECTOR_DIR = r"C:\Users\bhara\OneDrive\Desktop\ISEF data visuals\task_feature_vectors_lagged_FIXED"

# List of 10 patient identifiers (xp101-xp109, xp110)
# These correspond to the saved GP simulator files
SUBJECTS      = [f"xp10{i}" for i in range(1, 10)] + ["xp110"]

# Kernel type used in the GP simulators (must match what they were trained with)
SIM_KERNEL    = "rational_quadratic"

# Simulation structure:
# - N_BLOCKS: Number of blocks per episode (clinical sessions)
# - BLOCK_STEPS: Number of trials per block
# - LAG_DEPTH: Number of past laterality values used as context features
N_BLOCKS    = 10
BLOCK_STEPS = 79
LAG_DEPTH   = 5

# Action space for neurofeedback (NF) signal
# The bandit selects from these discrete action values
ACTION_BINS = 50  # Number of discrete action options
ACTION_LOW  = -0.70  # Minimum NF action value
ACTION_HIGH =  0.50  # Maximum NF action value

# Optuna optimization settings
N_TRIALS      = 50       # Total hyperparameter combinations to evaluate
EVAL_SEEDS    = [42, 0, 1]  # Random seeds for evaluation (prevents seed exploitation)
N_JOBS        = 1         # Parallel jobs (1 for Windows compatibility)


def load_all_simulators():
    return load_simulators(
        SUBJECTS, SIMULATOR_DIR, SIM_KERNEL, TRAINING_VECTOR_DIR,
        BLOCK_STEPS, LAG_DEPTH
    )


def trimmed_mean(values, proportion_to_cut=0.1):
    values = np.sort(np.asarray(values, dtype=float))
    cut = int(len(values) * proportion_to_cut)
    if cut == 0 or cut * 2 >= len(values):
        return float(np.mean(values))
    return float(np.mean(values[cut:-cut]))


def run_loocv_with_params(simulators, params):
    """Perform Leave-One-Out Cross-Validation (LOOCV) with given hyperparameters."""
    subject_list = list(simulators.keys())
    slope_improvements = []

    # LOOCV loop: iterate over each patient as test subject
    for test_subject in subject_list:
        # Create training set: all patients except test_subject
        train_subjects = [s for s in subject_list if s != test_subject]
        test_sim = simulators[test_subject]

        # Initialize fresh bandit with current hyperparameters
        # Each fold gets a new bandit (no cross-contamination)
        bandit = RFFThompsonBandit(
            n_features=100,
            kernel_type='rational_quadratic',
            lengthscale=params['lengthscale'],
            prior_var=1.0,
            noise_var=params['noise_var'],
            exploration_scale=params['train_exploration'],
            action_low=ACTION_LOW, action_high=ACTION_HIGH, action_bins=ACTION_BINS
        )

        # TRAINING PHASE: Run episodes on all training subjects
        for train_subj in train_subjects:
            for _ in range(params['train_repeats']):
                # Run full episode, updating bandit after each step
                # Bandit gradually learns policy from training data
                run_episode(
                    simulators[train_subj], bandit=bandit,
                    n_blocks=N_BLOCKS, block_steps=BLOCK_STEPS, lag_depth=LAG_DEPTH,
                    volatility_weight=params['volatility_weight']
                )

        # Switch to evaluation mode: reduce exploration to exploit learned policy
        bandit.exploration_scale = params['eval_exploration']

        # EVALUATION PHASE: Test on held-out subject
        # Run episode with trained bandit
        traj_bandit, blocks_bandit = run_episode(
            test_sim, bandit=bandit,
            n_blocks=N_BLOCKS, block_steps=BLOCK_STEPS, lag_depth=LAG_DEPTH,
            volatility_weight=params['volatility_weight']
        )
        # Run episode with mirror feedback baseline
        traj_mirror, blocks_mirror = run_episode(
            test_sim, use_mirror=True,
            n_blocks=N_BLOCKS, block_steps=BLOCK_STEPS, lag_depth=LAG_DEPTH,
            volatility_weight=params['volatility_weight']
        )

        # Compute primary metric: laterality slope
        slope_b = compute_laterality_slope(blocks_bandit)
        slope_m = compute_laterality_slope(blocks_mirror)

        vol_b = compute_downward_volatility(traj_bandit)
        vol_m = compute_downward_volatility(traj_mirror)

        # Combined metric: weighted sum of slope improvement and volatility improvement
        # 70% weight on slope (primary goal), 30% on volatility (stability)
        # Volatility is normalized by 200 to put it on similar scale as slope
        combined = 0.7 * (slope_b - slope_m) + 0.3 * ((vol_b - vol_m) / 200)
        slope_improvements.append(combined)

    # Robust aggregation: trimmed mean (remove top/bottom 10%) × win rate
    # Trimmed mean reduces influence of outliers
    # Win rate ensures bandit beats mirror in majority of cases
    trimmed = trimmed_mean(slope_improvements, proportion_to_cut=0.1)
    win_rate = np.mean([1.0 if x > 0 else 0.0 for x in slope_improvements])
    combined = trimmed * win_rate
    
    return combined, np.std(slope_improvements)


# ═══════════════════════════ OPTUNA OBJECTIVE FUNCTION ════════════════════

def objective(trial, simulators):
    """
    Optuna objective function: evaluates a single hyperparameter configuration.
    
    PURPOSE:
    --------
    Serves as the interface between Optuna's hyperparameter suggestion mechanism
    and our LOOCV evaluation. Optuna calls this function repeatedly with different
    hyperparameter values to find the optimal configuration.
    
    ANTI-EXPLOITATION MECHANISM:
    ----------------------------
    To prevent Optuna from finding hyperparameters that work well only for specific
    random seeds (overfitting to lucky seeds), we evaluate each configuration
    across multiple seeds (EVAL_SEEDS = [42, 0, 1]) and return the median score.
    
    This ensures robustness: good hyperparameters must work consistently across
    different random initializations, not just get lucky with one seed.
    
    HYPERPARAMETER SEARCH SPACES:
    -----------------------------
    - lengthscale: [0.1, 5.0] log-scale
      Controls smoothness of RQ kernel approximation
      Small values → wiggly functions, Large values → smooth functions
    
    - noise_var: [0.001, 0.2] log-scale
      Expected observation noise in Bayesian update
      Small values → trust observations more, Large values → trust prior more
    
    - train_exploration: [0.1, 3.0] linear
      Exploration scale during training phase
      High values → more diverse exploration, Low values → faster convergence
    
    - eval_exploration: [0.01, 0.3] linear
      Exploration scale during evaluation phase
      Should be lower than train_exploration to exploit learned policy
    
    - volatility_weight: [1.0, 5.0] linear
      Penalty multiplier for negative laterality changes
      High values → risk-averse policy, Low values → risk-neutral
    
    - train_repeats: [1, 5] integer
      Number of training episodes per patient
      More repeats → better learning but longer runtime
    
    PARAMETERS:
    -----------
    trial : optuna.Trial
        Optuna trial object that suggests hyperparameter values
    simulators : dict
        Pre-loaded GP patient simulators
    
    RETURNS:
    --------
    neg_median_score : float
        Negative median score across seeds (Optuna minimizes, so we negate)
        Optuna will try to minimize this value (i.e., maximize actual score)
    """
    # Suggest hyperparameters using Optuna's search space definitions
    params = {
        # Continuous parameters with log-scale sampling (better for scale parameters)
        'lengthscale': trial.suggest_float('lengthscale', 0.1, 5.0, log=True),
        'noise_var': trial.suggest_float('noise_var', 0.001, 0.2, log=True),
        
        # Continuous parameters with linear sampling
        'train_exploration': trial.suggest_float('train_exploration', 0.1, 3.0),
        'eval_exploration': trial.suggest_float('eval_exploration', 0.01, 0.3),
        'volatility_weight': trial.suggest_float('volatility_weight', 1.0, 5.0),
        
        # Integer parameter (discrete choices)
        'train_repeats': trial.suggest_int('train_repeats', 1, 5),
    }

    # Evaluate across multiple random seeds to ensure robustness
    # This prevents Optuna from exploiting lucky seed configurations
    seed_scores = []
    for seed in EVAL_SEEDS:
        np.random.seed(seed)  # Set seed for reproducibility
        score, _ = run_loocv_with_params(simulators, params)
        seed_scores.append(score)

    # Return median score (robust to outliers)
    # Negate because Optuna minimizes (we want to maximize score)
    return -np.median(seed_scores)


# ═══════════════════════════ MAIN ═══════════════════════════

def main():
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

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
