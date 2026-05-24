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

CRITICAL NOTE ABOUT BLOCK INITIALIZATION BUG:
----------------------------------------------
⚠️  IMPORTANT: This file uses simulator_step() from GPsimV1.py which contains
    a block initialization bug. When the simulation starts, if the lag_window
    has fewer than LAG_DEPTH (5) elements, it gets padded with seed_lat values.
    However, the simulator's GP model was trained on data that used REAL historical
    values, not artificial seeds. This creates a mismatch between training and
    simulation conditions, potentially causing unrealistic early predictions.
    
    See GPsimV1.py lines ~481-527 for detailed bug documentation.
    Impact: Early block predictions may be inaccurate, affecting slope calculations.

================================================================================
"""

import numpy as np
import joblib
import os
from collections import deque
import optuna
import warnings
from scipy.stats import trim_mean

# Suppress warnings for cleaner output during optimization
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ═══════════════════════════ CONFIGURATION SECTION ═══════════════════════════
# These parameters control the simulation environment and optimization process

# Path to directory containing pre-trained GP patient simulators
# Each simulator is a .joblib file containing: gp model, X_scaler, y_scaler
SIMULATOR_DIR = r"C:\Users\bhara\OneDrive\Desktop\gp_patient_simulators_full"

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

# ═══════════════════════════ RFF THOMPSON SAMPLING BANDIT CLASS ══════════════

class RFFThompsonBandit:
    """
    Random Fourier Features Thompson Sampling Bandit for Contextual Bandits.
    
    PURPOSE:
    --------
    Implements an efficient approximation to Gaussian Process Thompson Sampling
    using Random Fourier Features (RFF). This allows scalable online learning
    for selecting optimal neurofeedback actions based on patient state.
    
    HOW IT WORKS:
    -------------
    1. RFF Mapping: Transforms input features into a higher-dimensional space
       using random cosine features that approximate the RQ kernel
    2. Bayesian Linear Regression: Maintains a posterior distribution over weights
       in the RFF space (mu = mean, Sigma = covariance)
    3. Thompson Sampling: Samples weights from posterior, selects action that
       maximizes predicted reward under sampled weights
    
    KEY PARAMETERS:
    ---------------
    - n_features: Number of RFF dimensions (higher = more expressive, slower)
    - lengthscale: Controls smoothness of the kernel (smaller = more wiggly)
    - alpha_rq: Rational Quadratic kernel parameter (controls tail behavior)
    - prior_var: Prior variance over weights (initial uncertainty)
    - noise_var: Observation noise variance (measurement uncertainty)
    - exploration_scale: Multiplier on covariance for exploration control
    
    ATTRIBUTES:
    -----------
    - W, b: Random Fourier Feature weights and biases (fixed after initialization)
    - mu: Posterior mean over RFF weights (updated after each observation)
    - Sigma: Posterior covariance over RFF weights (shrinks with more data)
    - actions: Discrete set of NF action values to choose from
    """
    
    def __init__(self, n_features=100, lengthscale=1.0, alpha_rq=1.0,
                 prior_var=1.0, noise_var=0.1, exploration_scale=1.0):
        """
        Initialize the RFF-TS Bandit.
        
        PARAMETERS:
        -----------
        n_features : int
            Number of Random Fourier Features (dimensionality of feature mapping)
        lengthscale : float
            Kernel lengthscale parameter (controls function smoothness)
        alpha_rq : float
            Rational Quadratic kernel alpha parameter (mixes different lengthscales)
        prior_var : float
            Prior variance for weight distribution (initial uncertainty)
        noise_var : float
            Observation noise variance (expected measurement noise)
        exploration_scale : float
            Scaling factor for posterior covariance (controls exploration)
            Higher values → more exploration, Lower values → more exploitation
        """
        self.n_features        = n_features
        self.lengthscale       = lengthscale
        self.alpha_rq          = alpha_rq
        self.prior_var         = prior_var
        self.noise_var         = noise_var
        self.exploration_scale = exploration_scale
        
        # Create discrete action space: evenly spaced values from ACTION_LOW to ACTION_HIGH
        self.actions = np.linspace(ACTION_LOW, ACTION_HIGH, ACTION_BINS)
        
        # RFF parameters (initialized later when we know input dimensionality)
        # W: Weight matrix for random features (n_features × input_dim)
        # b: Bias terms for random features (n_features,)
        # mu: Posterior mean over weights (n_features,)
        # Sigma: Posterior covariance over weights (n_features × n_features)
        # dim_x: Dimensionality of input context vector
        self.W = self.b = self.mu = self.Sigma = self.dim_x = None

    def _sample_weights(self, d):
        """
        Sample Random Fourier Feature weights to approximate the RQ kernel.
        
        PURPOSE:
        --------
        Generates fixed random features that map inputs to a finite-dimensional
        space where the dot product approximates the Rational Quadratic kernel.
        
        MATHEMATICAL BACKGROUND:
        ------------------------
        For RQ kernel: k(x,y) = (1 + ||x-y||²/(2αℓ²))^(-α)
        The spectral density is a scale mixture of Gaussians.
        We sample τ ~ Gamma(α, 1/(αℓ²)) then w ~ N(0, τ·I)
        
        PARAMETERS:
        -----------
        d : int
            Input dimensionality (context features + 1 for action)
        
        NOTES:
        ------
        - Called once during initialization
        - W and b remain fixed throughout the bandit's lifetime
        - Different from mu/Sigma which are updated with observations
        """
        # Sample inverse squared lengthscales from Gamma distribution
        # This creates a mixture of different frequency components
        tau = np.random.gamma(
            shape=self.alpha_rq,
            scale=1 / (self.alpha_rq * self.lengthscale ** 2),
            size=self.n_features
        )
        # Sample weight matrix: each row is a random feature direction
        # Scale by sqrt(tau) to get the correct frequency distribution
        self.W = np.random.normal(0, np.sqrt(tau[:, None]), size=(self.n_features, d))
        # Sample uniform phase shifts for cosine features
        self.b = np.random.uniform(0, 2 * np.pi, size=self.n_features)

    def _initialize(self, dim_x):
        """
        Initialize the bandit's internal state when first given input dimensionality.
        
        PURPOSE:
        --------
        Sets up the RFF mapping and initializes the Bayesian linear regression
        posterior with uninformative priors.
        
        PARAMETERS:
        -----------
        dim_x : int
            Dimensionality of context vector (without action)
            Total input to RFF will be dim_x + 1 (context + action)
        
        INITIALIZATION:
        ---------------
        - Samples RFF weights W and biases b (fixed thereafter)
        - Initializes posterior mean mu = 0 (no preference initially)
        - Initializes posterior covariance Sigma = prior_var · I (uncorrelated uncertainty)
        """
        self.dim_x = dim_x
        # Sample RFF weights for dimension (context + action)
        self._sample_weights(dim_x + 1)
        # Initialize posterior mean to zero (uninformative)
        self.mu = np.zeros(self.n_features)
        # Initialize posterior covariance as diagonal (independent uncertainties)
        self.Sigma = self.prior_var * np.eye(self.n_features)

    def _phi(self, z):
        """
        Compute Random Fourier Feature mapping for a single input vector.
        
        PURPOSE:
        --------
        Maps input z to RFF space using cosine features:
        φ(z) = √(2/n_features) · cos(W @ z + b)
        
        PARAMETERS:
        -----------
        z : ndarray of shape (d,)
            Input feature vector (context + action concatenated)
        
        RETURNS:
        --------
        phi : ndarray of shape (n_features,)
            RFF feature vector
        
        MATHEMATICAL NOTE:
        ------------------
        The scaling factor √(2/n_features) ensures that E[φ(x)ᵀφ(y)] ≈ k(x,y)
        as n_features → ∞ (Bochner's theorem application)
        """
        return np.sqrt(2 / self.n_features) * np.cos(self.W @ z + self.b)

    def _phi_batch(self, Z):
        """
        Compute RFF mapping for a batch of input vectors efficiently.
        
        PURPOSE:
        --------
        Vectorized version of _phi() for computing features for multiple inputs
        simultaneously (used when evaluating all possible actions).
        
        PARAMETERS:
        -----------
        Z : ndarray of shape (batch_size, d)
            Matrix of input feature vectors
        
        RETURNS:
        --------
        Phi : ndarray of shape (batch_size, n_features)
            Matrix of RFF feature vectors (one per row)
        
        EFFICIENCY NOTE:
        ----------------
        Uses matrix multiplication Z @ W.T instead of looping, which is much
        faster for large batches (e.g., 50 actions to evaluate)
        """
        return np.sqrt(2 / self.n_features) * np.cos(Z @ self.W.T + self.b)

    def select_action(self, context):
        """
        Select an action using Thompson Sampling.
        
        PURPOSE:
        --------
        Implements Thompson Sampling for contextual bandits:
        1. Sample weights from current posterior distribution
        2. Evaluate expected reward for each possible action
        3. Select action with highest sampled expected reward
        
        THIS BALANCES EXPLORATION VS EXPLOITATION:
        ------------------------------------------
        - Early: High uncertainty → diverse exploration
        - Late: Low uncertainty → focused exploitation
        
        PARAMETERS:
        -----------
        context : ndarray of shape (dim_x,)
            Current context features (past laterality values from lag_window)
        
        RETURNS:
        --------
        action : float
            Selected NF action value from the discrete action space
        
        ALGORITHM:
        ----------
        1. Construct Z matrix: [context, action] for each possible action
        2. Compute Φ = RFF features for all Z
        3. Sample w̃ ~ N(mu, exploration_scale · Sigma)
        4. Compute expected rewards: Φ @ w̃
        5. Return action with maximum expected reward
        
        EXPLORATION CONTROL:
        --------------------
        The exploration_scale parameter inflates the covariance during sampling,
        encouraging more exploration. Typical values:
        - Training: 1.0-3.0 (more exploration to learn)
        - Evaluation: 0.01-0.3 (less exploration to exploit learned policy)
        """
        # Lazy initialization: set up RFF when we first see the input dimension
        if self.W is None:
            self._initialize(len(context))
        
        # Build input matrix: stack context with each possible action
        # Shape: (ACTION_BINS, dim_x + 1)
        Z = np.column_stack([np.tile(context, (len(self.actions), 1)), self.actions])
        
        # Compute RFF features for all action candidates at once
        # Shape: (ACTION_BINS, n_features)
        Phi = self._phi_batch(Z)
        
        # Sample weights from posterior: w̃ ~ N(mu, Σ_scaled)
        # Use Cholesky decomposition for numerical stability and efficiency
        L = np.linalg.cholesky(self.exploration_scale * self.Sigma + 1e-9 * np.eye(self.n_features))
        w_tilde = self.mu + L @ np.random.randn(self.n_features)
        
        # Select action with highest sampled expected reward
        # Expected reward for action a: φ(context, a)ᵀ · w̃
        return self.actions[np.argmax(Phi @ w_tilde)]

    def update(self, context, action, reward):
        """
        Update the bandit's posterior distribution after observing a reward.
        
        PURPOSE:
        --------
        Performs Bayesian update for linear regression in RFF space:
        - Updates posterior mean (mu) towards observed reward
        - Reduces posterior uncertainty (Sigma) in directions we've observed
        
        THIS IS A CONJUGATE BAYESIAN UPDATE:
        ------------------------------------
        Prior: w ~ N(mu, Sigma)
        Likelihood: r | w ~ N(φ(z)ᵀw, noise_var)
        Posterior: w | r ~ N(mu_new, Sigma_new)
        
        PARAMETERS:
        -----------
        context : ndarray of shape (dim_x,)
            Context features when action was taken
        action : float
            The action that was selected
        reward : float
            Observed reward (based on laterality change)
        
        UPDATE EQUATIONS:
        -----------------
        v = Sigma · φ(z)
        q = φ(z)ᵀ · v + noise_var
        Sigma_new = Sigma - (v · vᵀ) / q
        mu_new = mu + v · (r - φ(z)ᵀ · mu) / q
        
        INTUITION:
        ----------
        - If prediction was accurate (φ(z)ᵀ · mu ≈ r): small update to mu
        - If prediction was wrong: larger update to mu
        - Uncertainty decreases more in directions we've observed frequently
        """
        # Lazy initialization if needed
        if self.W is None:
            self._initialize(len(context))
        
        # Concatenate context and action into full feature vector
        z = np.concatenate([context, [action]])
        
        # Compute RFF features for this input
        phi = self._phi(z)
        
        # Compute the Kalman gain-like term
        # v points in the direction of greatest uncertainty reduction
        v = self.Sigma @ phi
        
        # Denominator: predictive variance (uncertainty + noise)
        denom = self.noise_var + phi @ v
        
        # Update covariance: reduce uncertainty in observed direction
        # This is the key Bayesian update equation
        self.Sigma -= np.outer(v, v) / denom
        
        # Ensure symmetry (numerical precision can break it)
        self.Sigma = (self.Sigma + self.Sigma.T) / 2
        
        # Update mean: move towards observed reward, scaled by prediction error
        # (reward - phi @ mu) is the prediction error
        self.mu += v * (reward - phi @ self.mu) / denom

# ═══════════════════════════ HELPER FUNCTIONS ═══════════════════════════

def load_all_simulators():
    """
    Load all pre-trained GP patient simulators from disk.
    
    PURPOSE:
    --------
    Loads serialized GP models that were trained on patient data.
    Each simulator can predict how a patient's laterality will change
    in response to different neurofeedback actions.
    
    RETURNS:
    --------
    simulators : dict
        Dictionary mapping subject IDs to simulator data dictionaries
        Each simulator contains:
        - 'gp': Trained Gaussian Process regressor
        - 'X_scaler': Feature scaler (StandardScaler or None)
        - 'y_scaler': Target scaler (StandardScaler or None)
    
    NOTE:
    -----
    Simulators are loaded from SIMULATOR_DIR with naming convention:
    gp_simulator_{subject}_{kernel_type}.joblib
    """
    simulators = {}
    for subj in SUBJECTS:
        path = os.path.join(SIMULATOR_DIR, f"gp_simulator_{subj}_{SIM_KERNEL}.joblib")
        if os.path.exists(path):
            simulators[subj] = joblib.load(path)
    return simulators


def simulator_step(sim_data, lag_window, nf_action):
    """
    Execute one step of the GP simulator: predict next laterality given current state and action.
    
    ⚠️  CRITICAL BUG WARNING:
    -------------------------
    This function is called with lag_window that may contain artificial seed values
    at the start of simulation (when history < LAG_DEPTH). The GP model was trained
    on REAL historical data, not artificial seeds, creating a train-test mismatch.
    
    For example: if LAG_DEPTH=5 and we're at step 0, lag_window = [0,0,0,0,0]
    But the GP never saw [0,0,0,0,0,action] during training - it saw realistic
    sequences like [-0.2, 0.1, -0.15, 0.05, -0.1, action].
    
    This causes unrealistic predictions in early steps, affecting slope calculations.
    
    FIX NEEDED: Initialize lag_window with real historical data from training set
    instead of zeros/seed values. See GPsimV1.py for detailed fix implementation.
    
    PARAMETERS:
    -----------
    sim_data : dict
        Simulator dictionary containing:
        - 'gp': GP regressor model
        - 'X_scaler': Feature scaler (or None)
        - 'y_scaler': Target scaler (or None)
    lag_window : deque
        Window of past LAG_DEPTH laterality values
        ⚠️ May contain artificial seed values at simulation start
    nf_action : float
        Neurofeedback action value to apply
    
    RETURNS:
    --------
    pred : float
        Predicted next laterality value (clipped to [-1, 1])
    std : float
        Predictive uncertainty from GP
    
    PROCESS:
    --------
    1. Construct feature vector: [lag_1, lag_2, ..., lag_N, nf_action]
    2. Apply feature scaling if available
    3. Query GP for prediction and uncertainty
    4. Inverse transform prediction to original scale
    5. Clip to valid range and add small observation noise
    """
    gp = sim_data['gp']
    X_scaler = sim_data['X_scaler']
    y_scaler = sim_data['y_scaler']

    # Build feature vector: concatenate lag window with current action
    # Shape: (1, LAG_DEPTH + 1)
    features = np.array(list(lag_window) + [nf_action], dtype=np.float32).reshape(1, -1)
    
    # Apply feature scaling if the GP was trained with scaled features
    if X_scaler is not None:
        features = X_scaler.transform(features)

    # Get GP prediction and uncertainty
    pred, std = gp.predict(features, return_std=True)

    # Inverse transform prediction to original scale if needed
    if y_scaler is not None:
        pred = y_scaler.inverse_transform(pred.reshape(-1, 1)).ravel()[0]
    else:
        pred = float(pred[0])

    # Clip prediction to valid laterality range [-1, 1]
    pred = float(np.clip(pred, -1.0, 1.0))
    
    # Add small observation noise to simulate measurement uncertainty
    # This makes the simulation more realistic
    noise = np.random.normal(0, 0.02)
    pred = float(np.clip(pred + noise, -1.0, 1.0))

    return pred, float(std[0])


def compute_reward(lat_prev, lat_next, volatility_weight=2.0):
    """
    Compute reward based on laterality change with asymmetric penalty for decreases.
    
    PURPOSE:
    --------
    Designs a reward function that encourages increasing laterality while
    penalizing downward volatility more heavily than upward gains.
    
    RATIONALE:
    ----------
    In neurofeedback training, we want to:
    1. Reward increases in laterality (positive change)
    2. Strongly discourage large drops (negative change) to maintain stability
    
    The volatility_weight parameter controls this asymmetry:
    - volatility_weight > 1: Drops are penalized more than gains are rewarded
    - This encourages conservative, stable improvement rather than risky strategies
    
    PARAMETERS:
    -----------
    lat_prev : float
        Previous laterality value
    lat_next : float
        Next laterality value (after action was applied)
    volatility_weight : float, default=2.0
        Multiplier for negative changes (higher = more risk-averse)
    
    RETURNS:
    --------
    reward : float
        Computed reward value
        - Positive if laterality increased
        - Negative (scaled) if laterality decreased
        - Zero if no change
    
    EXAMPLE:
    --------
    If lat_prev=0.3, lat_next=0.4: reward = +0.1 (good!)
    If lat_prev=0.3, lat_next=0.2: reward = 2.0 * (-0.1) = -0.2 (bad, weighted more)
    """
    delta = lat_next - lat_prev
    if delta > 0:
        # Positive change: reward the improvement directly
        return delta
    elif delta < 0:
        # Negative change: penalize more heavily (volatility_weight multiplier)
        return volatility_weight * delta
    # No change: neutral reward
    return 0.0


def compute_laterality_slope(block_avgs):
    """
    Compute the slope of laterality improvement over blocks using linear regression.
    
    PURPOSE:
    --------
    Measures the primary outcome metric: does laterality increase over the course
    of training? A positive slope indicates successful learning/improvement.
    
    METHOD:
    -------
    Fits a simple linear regression: laterality ~ block_number
    Returns the slope coefficient (rate of change per block)
    
    INTERPRETATION:
    ---------------
    - slope > 0: Laterality increases over time (desired outcome)
    - slope < 0: Laterality decreases over time (undesired)
    - slope ≈ 0: No systematic change
    
    PARAMETERS:
    -----------
    block_avgs : array-like
        Average laterality value for each block
        Length = N_BLOCKS (typically 10)
    
    RETURNS:
    --------
    slope : float
        Rate of laterality change per block
        Units: laterality_units / block
    
    NOTE:
    -----
    This is the PRIMARY METRIC for evaluating bandit performance.
    The optimization objective is to maximize (bandit_slope - mirror_slope).
    """
    x = np.arange(len(block_avgs), dtype=float)
    slope, _ = np.polyfit(x, block_avgs, 1)
    return float(slope)


def run_episode(sim_data, bandit=None, use_mirror=False, seed_lat=0.0,
                volatility_weight=2.0):
    """
    Run a complete simulation episode: N_BLOCKS × BLOCK_STEPS trials.
    
    ⚠️  BLOCK INITIALIZATION BUG LOCATION:
    --------------------------------------
    Line: lag_window = deque([seed_lat] * LAG_DEPTH, maxlen=LAG_DEPTH)
    
    PROBLEM: The lag_window is initialized with LAG_DEPTH copies of seed_lat (default 0).
    This means the first several steps use artificial [0,0,0,0,0] as context instead of
    realistic historical values. The GP simulator was trained on REAL sequences, so
    this creates a distributional shift that causes unrealistic early predictions.
    
    IMPACT ON TRAINING/TESTING/OUTPUT:
    ----------------------------------
    1. TRAINING PHASE: Bandit learns from potentially unrealistic early trajectories
       → May develop suboptimal policy if early steps dominate learning
    2. TESTING PHASE: Same bug affects both bandit and mirror equally, BUT
       the absolute performance metrics (slope values) will be inaccurate
    3. OUTPUT: Reported slopes may be lower than they would be with proper initialization
       → Underestimates true bandit performance potential
    
    WHY THIS MATTERS FOR THE BUG:
    ------------------------------
    The block should initialize with PRE-SAVED VALUES from the training data to keep
    the simulation realistic. For example, use the first LAG_DEPTH values from a
    representative baseline session instead of zeros.
    
    HOW TO FIX:
    -----------
    Option 1: Pass initial_history parameter with real values
    Option 2: Load from saved baseline data file
    Option 3: Use warm-up period with random actions to build realistic history
    
    See GPsimV1.py lines ~481-527 for full bug analysis and get_vectors_lagged.py
    lines ~99-126 for how the fix was implemented in data preprocessing.
    
    PARAMETERS:
    -----------
    sim_data : dict
        Patient simulator data (GP model + scalers)
    bandit : RFFThompsonBandit, optional
        Bandit controller for action selection
        If None, must use use_mirror=True
    use_mirror : bool, default=False
        If True, use mirror feedback baseline (action = current laterality)
        If False, use bandit for action selection
    seed_lat : float, default=0.0
        ⚠️ BUG: Used to artificially initialize lag_window
        Should be replaced with real historical data
    volatility_weight : float, default=2.0
        Weight for negative changes in reward computation
    
    RETURNS:
    --------
    trajectory : ndarray of shape (N_BLOCKS * BLOCK_STEPS,)
        Full laterality time series for the episode
    block_avgs : ndarray of shape (N_BLOCKS,)
        Average laterality per block (for slope calculation)
    
    EPISODE STRUCTURE:
    ------------------
    Block 0: Steps 0-78    (trials 1-79)
    Block 1: Steps 79-157  (trials 80-158)
    ...
    Block 9: Steps 711-789 (trials 712-790)
    """
    # ⚠️ BUG LOCATION: Artificial initialization with seed_lat
    # This creates unrealistic starting conditions
    lag_window = deque([seed_lat] * LAG_DEPTH, maxlen=LAG_DEPTH)
    current_lat = seed_lat
    
    # Storage for results
    trajectory = []   # Full time series
    block_avgs = []   # Block-level averages
    prev_action = 0.0 # Track previous action (for potential use in reward)

    for block in range(N_BLOCKS):
        block_lats = []  # Laterality values for current block
        
        for step in range(BLOCK_STEPS):
            # Context = recent history of laterality values
            # ⚠️ First few steps will have artificial values from initialization bug
            context = np.array(list(lag_window), dtype=np.float32)

            # Select action: either mirror feedback or bandit
            if use_mirror:
                # Mirror feedback: NF action = current laterality (clipped)
                # This is the baseline strategy
                nf_action = float(np.clip(current_lat, -1.0, 1.0))
            else:
                # Bandit selects action based on learned policy
                nf_action = bandit.select_action(context)

            # Query simulator for next laterality given current state and action
            # ⚠️ This is where the initialization bug manifests:
            # simulator_step receives lag_window with artificial values
            next_lat, _ = simulator_step(sim_data, lag_window, nf_action)

            # Update bandit if not using mirror feedback
            if not use_mirror and bandit is not None:
                # Compute reward based on laterality change
                reward = compute_reward(current_lat, next_lat, volatility_weight)
                # Update bandit's posterior with (context, action, reward) tuple
                bandit.update(context, nf_action, reward)
                prev_action = nf_action

            # Update state for next step
            lag_window.appendleft(next_lat)  # Add new laterality to history
            current_lat = next_lat           # Update current state
            trajectory.append(next_lat)      # Record in full trajectory
            block_lats.append(next_lat)      # Record for block average

        # Compute average laterality for this block
        block_avgs.append(np.mean(block_lats))

    return np.array(trajectory), np.array(block_avgs)

# ═══════════════════════════ LEAVE-ONE-OUT CROSS-VALIDATION ═══════════════

def run_loocv_with_params(simulators, params):
    """
    Perform Leave-One-Out Cross-Validation (LOOCV) with given hyperparameters.
    
    PURPOSE:
    --------
    Evaluates how well a specific set of hyperparameters generalizes across patients.
    For each patient (test subject), trains on all other patients and tests on the
    held-out patient. This provides an unbiased estimate of out-of-distribution
    performance (critical for clinical applications).
    
    ⚠️  BUG PROPAGATION IN LOOCV:
    -----------------------------
    The block initialization bug affects LOOCV in two ways:
    
    1. TRAINING PHASE: When training the bandit on "train_subjects", each episode
       starts with artificial [0,0,0,0,0] lag_window. The bandit learns a policy
       that may be suboptimal because early trajectories are unrealistic.
       
       Impact: Bandit may not learn optimal responses to realistic initial states.
    
    2. EVALUATION PHASE: When testing on "test_subject", the same bug causes
       unrealistic early predictions from the GP simulator. Both bandit and mirror
       baseline are affected equally, so relative comparison is valid BUT absolute
       performance metrics (slope values) are inaccurate.
       
       Impact: Reported slopes don't reflect true clinical potential.
    
    HOW THIS AFFECTS OPTIMIZATION:
    ------------------------------
    Optuna is optimizing hyperparameters based on buggy evaluations. While the
    RELATIVE ranking of hyperparameters may still be valid (since all trials
    have the same bug), the ABSOLUTE performance levels are underestimated.
    
    After fixing the initialization bug, you should re-run optimization because:
    - Different hyperparameters may become optimal with realistic initialization
    - Exploration parameters (train_exploration, eval_exploration) especially
      may need retuning since early exploration behavior will change
    
    LOOCV ALGORITHM:
    ----------------
    For each patient P in [xp101, ..., xp110]:
        1. Hold out P as test subject
        2. Initialize fresh bandit with given hyperparameters
        3. Train bandit on episodes from all other 9 patients
        4. Switch to evaluation mode (lower exploration)
        5. Run test episode on P with bandit → get slope_bandit
        6. Run test episode on P with mirror → get slope_mirror
        7. Compute improvement metric: 0.7*(slope_diff) + 0.3*(vol_diff)
        8. Store improvement score
    
    Finally: Return trimmed mean × win rate as final score
    
    PARAMETERS:
    -----------
    simulators : dict
        Dictionary of all patient GP simulators
    params : dict
        Hyperparameters to evaluate:
        - 'lengthscale': RQ kernel lengthscale
        - 'noise_var': Observation noise variance
        - 'train_exploration': Exploration scale during training
        - 'eval_exploration': Exploration scale during evaluation
        - 'volatility_weight': Weight for negative rewards
        - 'train_repeats': Number of training episodes per patient
    
    RETURNS:
    --------
    combined_score : float
        Final optimization score (trimmed_mean × win_rate)
        Higher is better (negated in objective for minimization)
    std_dev : float
        Standard deviation of improvement scores across folds
    """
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
            n_features=100,  # Fixed RFF dimensionality
            lengthscale=params['lengthscale'],
            prior_var=1.0,
            noise_var=params['noise_var'],
            exploration_scale=params['train_exploration']  # High exploration for training
        )

        # TRAINING PHASE: Run episodes on all training subjects
        # ⚠️ Bug note: Each episode starts with artificial lag_window
        for train_subj in train_subjects:
            for _ in range(params['train_repeats']):
                # Run full episode, updating bandit after each step
                # Bandit gradually learns policy from training data
                run_episode(simulators[train_subj], bandit=bandit,
                            volatility_weight=params['volatility_weight'])

        # Switch to evaluation mode: reduce exploration to exploit learned policy
        bandit.exploration_scale = params['eval_exploration']

        # EVALUATION PHASE: Test on held-out subject
        # Run episode with trained bandit
        traj_bandit, blocks_bandit = run_episode(
            test_sim, bandit=bandit,
            volatility_weight=params['volatility_weight']
        )
        # Run episode with mirror feedback baseline
        traj_mirror, blocks_mirror = run_episode(test_sim, use_mirror=True)

        # Compute primary metric: laterality slope
        slope_b = compute_laterality_slope(blocks_bandit)
        slope_m = compute_laterality_slope(blocks_mirror)

        # Compute secondary metric: downward volatility
        # Sum of all negative changes (penalizes instability)
        diffs_b = np.diff(traj_bandit)
        diffs_m = np.diff(traj_mirror)
        vol_b = float(np.sum(diffs_b[diffs_b < 0]))
        vol_m = float(np.sum(diffs_m[diffs_m < 0]))

        # Combined metric: weighted sum of slope improvement and volatility improvement
        # 70% weight on slope (primary goal), 30% on volatility (stability)
        # Volatility is normalized by 200 to put it on similar scale as slope
        combined = 0.7 * (slope_b - slope_m) + 0.3 * ((vol_b - vol_m) / 200)
        slope_improvements.append(combined)

    # Robust aggregation: trimmed mean (remove top/bottom 10%) × win rate
    # Trimmed mean reduces influence of outliers
    # Win rate ensures bandit beats mirror in majority of cases
    trimmed = trim_mean(slope_improvements, proportiontocut=0.1)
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