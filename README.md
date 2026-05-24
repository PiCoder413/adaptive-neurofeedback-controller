# Adaptive Neurofeedback Controller

A Gaussian Process-based patient simulator with Thompson Sampling bandit controller for personalized neurofeedback optimization.

## Overview

This project implements an adaptive neurofeedback control system that:
1. Trains Gaussian Process (GP) models on EEG-based neurofeedback data from multiple patients
2. Simulates patient responses to different neurofeedback strategies
3. Optimizes a Random Fourier Features Thompson Sampling (RFF-TS) bandit controller
4. Evaluates the controller against mirror feedback baseline using Leave-One-Out Cross-Validation (LOOCV)

---

## Codebase Explanation

### File Structure & Responsibilities

```
/workspace/
├── GPsimV1.py              # Core GP patient simulator
├── get_vectors_lagged.py   # Data preprocessing & feature engineering
├── optuna_optim.py         # Hyperparameter optimization
├── three_seed_test.py      # LOOCV evaluation & comparison
├── README.md               # This file
└── dataset_README.md       # Dataset documentation
```

### 1. `get_vectors_lagged.py` - Data Preprocessing

**Purpose:** Extracts and transforms raw EEG neurofeedback data into lagged feature vectors suitable for time-series prediction.

**Key Functionality:**
- Loads `.mat` files containing filtered power signals (left/right hemisphere) and NF laterality
- Computes laterality index: `(left - right) / (left + right + ε)`
- Creates temporally-causal feature vectors with proper lag structure
- Saves individual subject datasets and combined multi-subject dataset

**Feature Vector Structure:**
```
X[i] = [lat(t), lat(t-1), lat(t-2), lat(t-3), lat(t-4), NF(t)]
y[i] = lat(t+1)
```

Where:
- `lat(t)` through `lat(t-4)`: Current and 4 previous laterality values
- `NF(t)`: Neurofeedback action at time t
- `lat(t+1)`: Target - the next laterality value to predict

**Experimental Parameters:**
- Block duration: 40s (20s rest + 20s task)
- 10 blocks per session
- 4 Hz sampling rate → 80 samples per task period
- Lag depth: 5 time steps

**Output Files:**
- `{subject}_X_vectors.npy`: Feature matrices (~790 samples per subject)
- `{subject}_y_targets.npy`: Target vectors
- `all_subjects_X_vectors.npy`: Combined dataset for global training

---

### 2. `GPsimV1.py` - Gaussian Process Patient Simulator

**Purpose:** Trains GP regression models on patient data and simulates patient responses to neurofeedback sequences.

**Key Components:**

#### Data Loading & Cleaning
- `load_patient_data()`: Loads and cleans NaN values from patient data
- `load_multiple_patients()`: Aggregates data across subjects
- `create_time_series_split()`: Sequential train/test split (preserves temporal order)

#### GP Model Training
- `create_gp_kernel()`: Supports RBF, Matern, and Rational Quadratic kernels with WhiteKernel noise
- `train_gp_model()`: Fits GP with feature/target normalization via StandardScaler
- `evaluate_gp_model()`: Computes MSE, MAE, RMSE, R², and uncertainty metrics

#### Simulation Engine
- `simulate_patient_response()`: Rolls out patient trajectory given initial state and NF sequence

**Run Modes:**
| Mode | Description | Use Case |
|------|-------------|----------|
| `test` | Fast execution on single patient | Quick validation |
| `single_patient` | Train & evaluate on one patient | Personalized model development |
| `global_all_patients` | Single model trained on all patients | General population model |
| `compare_personalized` | Compare individual models across patients | Inter-subject variability analysis |
| `all_patients_individual` | Train separate model for each patient | Full personalized simulator suite |

**Configuration:**
```python
KERNEL_TYPE = "rational_quadratic"  # Best performing kernel
TRAIN_TEST_SPLIT = 0.8  # 80% train, 20% test
RANDOM_SEED = 42
```

---

### 3. `optuna_optim.py` - Hyperparameter Optimization

**Purpose:** Optimizes RFF-TS bandit hyperparameters using Bayesian optimization (Optuna) with multi-seed evaluation for robustness.

**Bandit Architecture:**
- **Random Fourier Features (RFF):** Approximates GP kernel for scalable inference
- **Thompson Sampling:** Balances exploration-exploitation via posterior sampling
- **Contextual Bandit:** Uses lag window as context for action selection

**Optimized Parameters:**
| Parameter | Search Range | Description |
|-----------|--------------|-------------|
| `lengthscale` | [0.1, 5.0] (log) | RFF kernel lengthscale |
| `noise_var` | [0.001, 0.2] (log) | Observation noise variance |
| `train_exploration` | [0.1, 3.0] | Exploration during training |
| `eval_exploration` | [0.01, 0.3] | Exploration during evaluation |
| `volatility_weight` | [1.0, 5.0] | Penalty for downward laterality changes |
| `train_repeats` | [1, 5] | Number of training episodes per subject |

**Objective Function:**
```
combined_score = 0.7 × (slope_bandit - slope_mirror) + 0.3 × ((vol_bandit - vol_mirror) / 200)
final_objective = trimmed_mean(combined_score) × win_rate
```

**Evaluation Strategy:**
- Leave-One-Out Cross-Validation (LOOCV): Train on N-1 patients, test on held-out
- Multi-seed averaging ([42, 0, 1]) prevents lucky seed exploitation
- Trimmed mean (10%) reduces outlier influence

---

### 4. `three_seed_test.py` - Final Evaluation

**Purpose:** Comprehensive LOOCV evaluation comparing optimized RFF-TS bandit against mirror feedback baseline across 3 random seeds.

**Baseline:** Mirror Feedback
- NF action = clipped current laterality value
- Represents standard neurofeedback paradigm

**Metrics:**
1. **Laterality Slope:** Linear trend of block-averaged laterality (learning indicator)
2. **Downward Volatility:** Sum of negative changes (stability indicator)
3. **Win Rate:** Proportion of patients where bandit outperforms baseline

**Output:**
- Per-patient comparison tables
- Aggregate statistics across seeds
- Visualization plots (slope comparison, volatility comparison)
- Abstract-ready summary statement

---

## Recommended Code Partitioning for Future Development

To improve modularity, maintainability, and ease of extension, consider restructuring as follows:

### Proposed Directory Structure

```
adaptive-neurofeedback-controller/
├── data/
│   ├── raw/                    # Original .mat files
│   ├── processed/              # Generated .npy feature vectors
│   └── data_loader.py          # Unified data loading utilities
│
├── models/
│   ├── gp_simulator.py         # GP model training & simulation
│   ├── rff_bandit.py           # RFF-TS bandit implementation
│   └── model_utils.py          # Kernel definitions, scalers, metrics
│
├── training/
│   ├── train_gp.py             # GP training scripts
│   ├── optimize_hyperparams.py # Optuna optimization
│   └── evaluate.py             # LOOCV evaluation pipeline
│
├── configs/
│   ├── gp_config.yaml          # GP simulator parameters
│   ├── bandit_config.yaml      # Bandit hyperparameters
│   └── experiment_config.yaml  # Experimental settings
│
├── utils/
│   ├── visualization.py        # Plotting functions
│   ├── preprocessing.py        # Feature engineering utilities
│   └── io_utils.py             # File I/O helpers
│
├── tests/
│   ├── test_data_loading.py
│   ├── test_gp_simulation.py
│   └── test_bandit.py
│
├── notebooks/                  # Exploratory analysis & demos
├── results/                    # Saved models, logs, plots
├── requirements.txt
├── setup.py
└── README.md
```

### Modularization Benefits

1. **Separation of Concerns:**
   - Data handling isolated from model logic
   - Training scripts decoupled from model definitions
   - Configuration externalized for easy experimentation

2. **Testability:**
   - Unit tests for each component
   - Mock data loaders for CI/CD pipelines

3. **Extensibility:**
   - Easy to add new kernel types or bandit variants
   - Plug-and-play evaluation strategies
   - Config-driven experiments

4. **Reproducibility:**
   - Version-controlled configurations
   - Clear dependency management
   - Structured result logging

---

## Identified Logic Bugs & Fixes

### 🐛 Bug #1: Unrealistic Block Initialization in Simulation

**Location:** `GPsimV1.py`, `simulate_patient_response()` function (lines 282-294)

**Issue:**
```python
# Current problematic code:
history = list(initial_state[-5:])  # Last 5 states
# ...
for i, nf in enumerate(nf_sequence):
    if len(history) >= 5:
        features = [history[-1], history[-2], history[-3], history[-4], history[-5], nf]
    else:
        features = history[::-1]
        features = features + [0] * (5 - len(history))  # ❌ PADS WITH ZEROS!
        features.append(nf)
```

**Problem:** When history has fewer than 5 elements, the code pads with zeros. This is unrealistic because:
1. Laterality values are typically in range [-1, 1] but rarely exactly 0
2. Zero-padding creates artificial discontinuities at simulation start
3. The GP model was never trained on zero-padded inputs, causing distribution shift
4. Early predictions become unreliable, corrupting the entire trajectory

**Fix:**
Initialize simulation with pre-saved values from training data instead of zeros:

```python
def simulate_patient_response(gp, initial_state, X_scaler=None, y_scaler=None, 
                               nf_sequence=None, training_data=None):
    """
    Args:
        training_data: dict with 'X_train' and 'y_train' for realistic initialization
    """
    # Initialize history with realistic values from training data
    if training_data is not None and len(training_data['y_train']) >= 5:
        # Use last 5 actual laterality values from training
        history = list(training_data['y_train'][-5:])
    elif len(initial_state) >= 5:
        history = list(initial_state[-5:])
    else:
        # Fallback: use mean laterality from training data
        mean_lat = np.mean(training_data['y_train']) if training_data else 0.0
        history = [mean_lat] * 5
    
    predictions = []
    uncertainties = []
    
    for i, nf in enumerate(nf_sequence):
        # Create feature vector without zero-padding
        while len(history) < 5:
            history.insert(0, history[0])  # Repeat first value instead of zeros
        
        features = [history[-1], history[-2], history[-3], history[-4], history[-5], nf]
        # ... rest of simulation logic
```

**Impact:** This fix ensures simulations start from realistic patient states, improving:
- Early prediction accuracy
- Overall trajectory realism
- Controller evaluation validity

---

### 🐛 Bug #2: Incorrect Variable Names in Dataset Documentation

**Location:** `dataset_README.md` (currently empty) and inline comments

**Issue:** The original dataset documentation used incorrect variable names that don't match the actual implementation:

| Documented Name | Actual Implementation | Correction |
|-----------------|----------------------|------------|
| `filtpower_left` | ✅ Correct | - |
| `filtpower_right` | ✅ Correct | - |
| `nf_laterality` | ✅ Correct | - |
| "Task indices" | Not explicitly defined | Defined by block structure (samples 80-160 of each 160-sample block) |
| "Rest indices" | Not explicitly defined | Defined by block structure (samples 0-80 of each 160-sample block) |

**Resolution:** The code already uses correct keys (`KEY_LEFT`, `KEY_RIGHT`, `KEY_NF`). Update documentation to clarify:

```markdown
## Data Keys (in NF_eeg group)
- `filtpower_left`: Filtered alpha power from left hemisphere electrodes
- `filtpower_right`: Filtered alpha power from right hemisphere electrodes  
- `nf_laterality`: Real-time laterality feedback signal provided to subject

## Derived Variables
- `laterality = (left - right) / (left + right + 1e-9)`
- Computed for entire session before block extraction
```

---

### 🐛 Bug #3: Potential Data Leakage in Time-Series Split

**Location:** `GPsimV1.py`, `create_time_series_split()` (lines 99-115)

**Observation:** While the split preserves temporal order, if data from multiple patients is concatenated before splitting, the test set may contain data from the same patient as training, violating the independence assumption for personalized models.

**Recommendation:** For personalized models, ensure split happens **before** concatenation:

```python
# In run_single_patient_mode():
X_all, y_all = load_patient_data(patient_id)  # Load ONE patient
X_train, X_test, y_train, y_test = create_time_series_split(X_all, y_all)
# ✅ Correct: Test data is temporally held-out from same patient

# In run_global_all_patients_mode():
X_all, y_all = load_multiple_patients(SUBJECTS)  # Load ALL patients
X_train, X_test, y_train, y_test = create_time_series_split(X_all, y_all)
# ⚠️ Caution: Test may include patients partially in train
# Consider patient-level split instead for true generalization testing
```

---

## Usage Guide

### Quick Start

```bash
# 1. Preprocess data (update BASE_PATH in script)
python get_vectors_lagged.py

# 2. Train GP simulators for all patients (update BASE_PATH in script)
# Set RUN_MODE = "all_patients_individual" in GPsimV1.py
python GPsimV1.py

# 3. Optimize bandit hyperparameters (update SIMULATOR_DIR)
python optuna_optim.py

# 4. Run final LOOCV evaluation (update SIMULATOR_DIR)
python three_seed_test.py
```

### Configuration

Update paths in each script:
- `BASE_PATH`: Location of preprocessed `.npy` files
- `SIMULATOR_DIR`: Location of saved `.joblib` GP models
- `SUBJECTS`: List of patient IDs to process

### Expected Runtime

| Script | Approximate Time | Notes |
|--------|------------------|-------|
| `get_vectors_lagged.py` | 1-2 min | Depends on number of subjects |
| `GPsimV1.py` (all patients) | 10-15 min | GP training is sequential |
| `optuna_optim.py` (50 trials) | 2-4 hours | Multi-seed evaluation |
| `three_seed_test.py` | 30-45 min | 3 seeds × 10 folds |

---

## Citation & Attribution

If using this codebase for research, please reference:
- Gaussian Process methodology: Rasmussen & Williams (2006)
- Random Fourier Features: Rahimi & Recht (2007)
- Thompson Sampling: Thompson (1933); Chapelle & Li (2011)
- Optuna: Akiba et al. (2019)

---

## License

[Specify license here]

---

## Contact

For questions or collaboration, please open an issue or contact the repository maintainer.

