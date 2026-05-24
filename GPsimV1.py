# gp_patient_simulator_refactored.py
# Gaussian Process Patient Simulator with proper test mode and personalized training

import numpy as np
import os
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, Matern, RationalQuadratic
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')

# ---------------- CONFIG ----------------
BASE_PATH = r"C:\Users\bhara\OneDrive\Desktop\ISEF data visuals\task_feature_vectors_lagged_FIXED"
SUBJECTS = [f"xp10{i}" for i in range(1, 10)] + ["xp110"]

# Training parameters
TRAIN_TEST_SPLIT = 0.8 # 90% train, 10% test
RANDOM_SEED = 42

# GP kernel configuration
KERNEL_TYPE = "rational_quadratic"  # Options: "rbf", "matern", "rational_quadratic"

# Run mode
RUN_MODE = "all_patients_individual"  # Options: "test" (fast), "single_patient", "global_all_patients"
TARGET_PATIENT = "xp101"  # Patient to use for single_patient mode

# ---------------- DATA LOADING & CLEANING ----------------
def load_patient_data(patient_id):
    """Load a single patient's data and clean NaNs"""
    print(f"Loading data for patient {patient_id}...")
    
    x_file = os.path.join(BASE_PATH, f"{patient_id}_X_vectors.npy")
    y_file = os.path.join(BASE_PATH, f"{patient_id}_y_targets.npy")
    
    if not os.path.exists(x_file) or not os.path.exists(y_file):
        raise FileNotFoundError(f"Missing files for patient {patient_id}")
    
    X = np.load(x_file)
    y = np.load(y_file)
    
    # Check for NaN values
    nan_mask_X = np.isnan(X).any(axis=1)
    nan_mask_y = np.isnan(y)
    nan_mask = np.logical_or(nan_mask_X, nan_mask_y)
    
    # Remove rows with NaNs
    X_clean = X[~nan_mask]
    y_clean = y[~nan_mask]
    
    print(f"  Original: {X.shape[0]} samples")
    print(f"  After NaN removal: {X_clean.shape[0]} samples")
    print(f"  Removed {np.sum(nan_mask)} NaN rows")
    
    if X_clean.shape[0] == 0:
        raise ValueError(f"No valid data for patient {patient_id}")
    
    if X_clean.shape[0] != y_clean.shape[0]:
        raise ValueError(f"Dimension mismatch for patient {patient_id}")
    
    print(f"  Feature vector shape: {X_clean.shape}")
    print(f"  Target shape: {y_clean.shape}")
    
    return X_clean, y_clean

def load_multiple_patients(patient_ids, max_patients=None):
    """Load data from multiple patients"""
    all_X = []
    all_y = []
    
    if max_patients:
        patient_ids = patient_ids[:max_patients]
    
    print(f"Loading data from {len(patient_ids)} patients...")
    
    for i, patient_id in enumerate(patient_ids):
        try:
            X, y = load_patient_data(patient_id)
            all_X.append(X)
            all_y.append(y)
            print(f"  [{i+1}/{len(patient_ids)}] {patient_id}: {X.shape[0]} samples")
        except Exception as e:
            print(f"  Error loading {patient_id}: {e}")
    
    if not all_X:
        raise ValueError("No valid patient data loaded!")
    
    # Combine all patients
    X_all = np.vstack(all_X)
    y_all = np.concatenate(all_y)
    
    print(f"\nCombined dataset:")
    print(f"  Total samples: {X_all.shape[0]}")
    print(f"  Features per sample: {X_all.shape[1]}")
    
    return X_all, y_all

def create_time_series_split(X, y, train_ratio=0.9):
    """
    Split data sequentially (preserving time order)
    First train_ratio% for training, remaining for testing
    """
    split_idx = int(len(X) * train_ratio)
    
    X_train = X[:split_idx]
    y_train = y[:split_idx]
    X_test = X[split_idx:]
    y_test = y[split_idx:]
    
    print(f"\nTime-series split:")
    print(f"  Training samples: {X_train.shape[0]} ({train_ratio*100:.0f}%)")
    print(f"  Testing samples: {X_test.shape[0]} ({100-train_ratio*100:.0f}%)")
    
    return X_train, X_test, y_train, y_test

# ---------------- GP MODEL ----------------
def create_gp_kernel(kernel_type="rbf"):
    """Create Gaussian Process kernel based on configuration"""
    if kernel_type == "rbf":
        kernel = 1.0 * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e3)) + \
                WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-10, 1e1))
    
    elif kernel_type == "matern":
        kernel = 1.0 * Matern(length_scale=1.0, nu=2.5, length_scale_bounds=(1e-2, 1e3)) + \
                WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-10, 1e1))
    
    elif kernel_type == "rational_quadratic":
        kernel = 1.0 * RationalQuadratic(length_scale=1.0, alpha=1.0) + \
                WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-10, 1e1))
    
    else:
        raise ValueError(f"Unknown kernel type: {kernel_type}")
    
    return kernel

def train_gp_model(X_train, y_train, kernel_type="rbf", normalize=True):
    """
    Train Gaussian Process model
    Returns trained model and scalers for denormalization
    """
    print(f"\nTraining Gaussian Process with {kernel_type} kernel...")
    print(f"  Training on {X_train.shape[0]} samples")
    
    # Normalize features
    if normalize:
        X_scaler = StandardScaler()
        X_train_scaled = X_scaler.fit_transform(X_train)
        
        y_scaler = StandardScaler()
        y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
    else:
        X_scaler = None
        y_scaler = None
        X_train_scaled = X_train
        y_train_scaled = y_train
    
    # Create and train GP
    kernel = create_gp_kernel(kernel_type)
    gp = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=10,
        random_state=RANDOM_SEED,
        normalize_y=False  # We already normalized
    )
    
    gp.fit(X_train_scaled, y_train_scaled)
    
    print(f"  Optimized kernel: {gp.kernel_}")
    print(f"  Log marginal likelihood: {gp.log_marginal_likelihood():.3f}")
    
    return gp, X_scaler, y_scaler

def evaluate_gp_model(gp, X_test, y_test, X_scaler=None, y_scaler=None):
    """
    Evaluate trained GP model on test data
    """
    print("\nEvaluating on test set...")
    
    # Scale test data if scalers were used
    if X_scaler is not None:
        X_test_scaled = X_scaler.transform(X_test)
    else:
        X_test_scaled = X_test
    
    # Make predictions
    y_pred, y_std = gp.predict(X_test_scaled, return_std=True)
    
    # Denormalize if needed
    if y_scaler is not None:
        y_pred = y_scaler.inverse_transform(y_pred.reshape(-1, 1)).ravel()
    
    # Calculate metrics
    mse = np.mean((y_pred - y_test) ** 2)
    mae = np.mean(np.abs(y_pred - y_test))
    rmse = np.sqrt(mse)
    
    # Calculate R² score
    ss_res = np.sum((y_test - y_pred) ** 2)
    ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    print(f"Test set performance:")
    print(f"  MSE:  {mse:.6f}")
    print(f"  MAE:  {mae:.6f}")
    print(f"  RMSE: {rmse:.6f}")
    print(f"  R²:   {r2:.6f}")
    print(f"  Mean prediction std: {np.mean(y_std):.6f}")
    
    # Additional useful metrics
    print(f"  Explained variance: {1 - np.var(y_test - y_pred) / np.var(y_test):.6f}")
    print(f"  Max Error: {np.max(np.abs(y_test - y_pred)):.6f}")
    
    return y_pred, y_std, mse, mae, rmse, r2

def plot_results(y_test, y_pred, y_std, title="GP Patient Simulator Predictions"):
    """
    Plot test results with uncertainty bands
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Predictions vs True values
    plot_samples = min(200, len(y_test))
    axes[0, 0].plot(y_test[:plot_samples], 'b-', label='True Laterality', alpha=0.7, linewidth=1)
    axes[0, 0].plot(y_pred[:plot_samples], 'r-', label='GP Prediction', alpha=0.7, linewidth=1)
    axes[0, 0].fill_between(
        range(plot_samples),
        y_pred[:plot_samples] - 2*y_std[:plot_samples],
        y_pred[:plot_samples] + 2*y_std[:plot_samples],
        alpha=0.2, color='r', label='±2σ uncertainty'
    )
    axes[0, 0].set_xlabel('Test Sample Index')
    axes[0, 0].set_ylabel('Laterality')
    axes[0, 0].set_title(f'{title} (First {plot_samples} samples)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Scatter plot
    axes[0, 1].scatter(y_test, y_pred, alpha=0.5, s=20)
    axes[0, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                   'r--', lw=2, label='Perfect Prediction')
    axes[0, 1].set_xlabel('True Laterality')
    axes[0, 1].set_ylabel('Predicted Laterality')
    axes[0, 1].set_title('Prediction Scatter Plot')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Error distribution
    errors = y_pred - y_test
    axes[1, 0].hist(errors, bins=50, density=True, alpha=0.7, color='blue')
    
    # Fit normal distribution
    mu, std = norm.fit(errors)
    xmin, xmax = axes[1, 0].get_xlim()
    x = np.linspace(xmin, xmax, 100)
    p = norm.pdf(x, mu, std)
    axes[1, 0].plot(x, p, 'r-', linewidth=2, label=f'N(μ={mu:.3f}, σ={std:.3f})')
    
    axes[1, 0].set_xlabel('Prediction Error')
    axes[1, 0].set_ylabel('Density')
    axes[1, 0].set_title('Error Distribution')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Uncertainty vs Error
    axes[1, 1].scatter(y_std, np.abs(errors), alpha=0.5, s=20)
    axes[1, 1].set_xlabel('Prediction Uncertainty (σ)')
    axes[1, 1].set_ylabel('Absolute Error')
    axes[1, 1].set_title('Uncertainty vs Error')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# ---------------- SIMULATION FUNCTIONS ----------------
def simulate_patient_response(gp, initial_state, nf_sequence, X_scaler=None, y_scaler=None):
    """
    Simulate patient response over time given initial state and NF sequence
    """
    print(f"\nSimulating patient response for {len(nf_sequence)} steps...")
    
    # Initialize history
    history = list(initial_state[-5:])  # Last 5 states
    predictions = []
    uncertainties = []
    
    for i, nf in enumerate(nf_sequence):
        # Create feature vector: [lat(t-1), lat(t-2), lat(t-3), lat(t-4), lat(t-5), NF(t)]
        if len(history) >= 5:
            features = [history[-1], history[-2], history[-3], history[-4], history[-5], nf]
        else:
            features = history[::-1]
            features = features + [0] * (5 - len(history))
            features.append(nf)
        
        # Scale features if scaler was used
        features = np.array(features).reshape(1, -1)
        if X_scaler is not None:
            features_scaled = X_scaler.transform(features)
        else:
            features_scaled = features
        
        # Predict next laterality
        pred, std = gp.predict(features_scaled, return_std=True)
        
        # Denormalize if needed
        if y_scaler is not None:
            pred = y_scaler.inverse_transform(pred.reshape(-1, 1)).ravel()[0]
        
        predictions.append(pred)
        uncertainties.append(std[0])
        
        # Update history
        history.append(pred)
    
    return np.array(predictions), np.array(uncertainties)

# ---------------- MAIN MODES ----------------
def run_test_mode():
    """Run in test mode - fast, minimal data"""
    print("\n" + "="*60)
    print("TEST MODE - Fast execution with minimal data")
    print("="*60)
    
    # Load only one patient for quick testing
    X_all, y_all = load_multiple_patients([TARGET_PATIENT])
    
    # Split data
    X_train, X_test, y_train, y_test = create_time_series_split(
        X_all, y_all, train_ratio=TRAIN_TEST_SPLIT
    )
    
    # Train GP model
    gp, X_scaler, y_scaler = train_gp_model(
        X_train, y_train, 
        kernel_type=KERNEL_TYPE,
        normalize=True
    )
    
    # Evaluate
    y_pred, y_std, mse, mae, rmse, r2 = evaluate_gp_model(
        gp, X_test, y_test, X_scaler, y_scaler
    )
    
    # Plot results
    plot_results(y_test, y_pred, y_std, 
                title=f"TEST MODE - GP on {TARGET_PATIENT} ({KERNEL_TYPE.upper()}, R²={r2:.3f})")
    
    return gp, X_scaler, y_scaler, mse, mae, r2

def run_single_patient_mode(patient_id):
    """Train and evaluate a GP on a single patient"""
    print("\n" + "="*60)
    print(f"PERSONALIZED MODE - Training on patient {patient_id}")
    print("="*60)
    
    # Load patient data
    X_all, y_all = load_patient_data(patient_id)
    
    # Split data
    X_train, X_test, y_train, y_test = create_time_series_split(
        X_all, y_all, train_ratio=TRAIN_TEST_SPLIT
    )
    
    # Train GP model
    gp, X_scaler, y_scaler = train_gp_model(
        X_train, y_train, 
        kernel_type=KERNEL_TYPE,
        normalize=True
    )
    
    # Evaluate
    y_pred, y_std, mse, mae, rmse, r2 = evaluate_gp_model(
        gp, X_test, y_test, X_scaler, y_scaler
    )
    
    # Plot results
    plot_results(y_test, y_pred, y_std, 
                title=f"Personalized GP for {patient_id} ({KERNEL_TYPE.upper()}, R²={r2:.3f})")
    
    # Example simulation
    print("\n" + "="*60)
    print("EXAMPLE SIMULATION")
    print("="*60)
    
    initial_states = X_train[-1, :5]
    initial_lat = y_train[-1]
    initial_state = list(initial_states) + [initial_lat]
    
    test_nf_sequence = X_test[:50, -1]
    predictions, uncertainties = simulate_patient_response(
        gp, initial_state, test_nf_sequence, X_scaler, y_scaler
    )
    
    # Plot simulation
    plt.figure(figsize=(12, 6))
    plt.plot(predictions, 'b-', label='Simulated Laterality', linewidth=2)
    plt.fill_between(range(len(predictions)),
                    predictions - 2*uncertainties,
                    predictions + 2*uncertainties,
                    alpha=0.2, color='b', label='±2σ Uncertainty')
    plt.plot(test_nf_sequence, 'r--', label='NF Actions (scaled)', alpha=0.7)
    plt.xlabel('Simulation Step')
    plt.ylabel('Laterality / NF Action')
    plt.title(f'Patient {patient_id} Simulation ({len(predictions)} steps)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    print(f"\nSimulation complete for {patient_id}!")
    print(f"Average simulated laterality: {np.mean(predictions):.4f}")
    print(f"Average uncertainty: {np.mean(uncertainties):.4f}")
    
    return gp, X_scaler, y_scaler, mse, mae, r2

def run_global_all_patients_mode():
    """Train a single GP on all patients"""
    print("\n" + "="*60)
    print("GLOBAL MODE - Training on ALL patients")
    print("="*60)
    
    # Load all patients
    X_all, y_all = load_multiple_patients(SUBJECTS)
    
    # Split data
    X_train, X_test, y_train, y_test = create_time_series_split(
        X_all, y_all, train_ratio=TRAIN_TEST_SPLIT
    )
    
    # Train GP model
    gp, X_scaler, y_scaler = train_gp_model(
        X_train, y_train, 
        kernel_type=KERNEL_TYPE,
        normalize=True
    )
    
    # Evaluate
    y_pred, y_std, mse, mae, rmse, r2 = evaluate_gp_model(
        gp, X_test, y_test, X_scaler, y_scaler
    )
    
    # Plot results
    plot_results(y_test, y_pred, y_std, 
                title=f"Global GP on ALL patients ({KERNEL_TYPE.upper()}, R²={r2:.3f})")
    
    return gp, X_scaler, y_scaler, mse, mae, r2

def compare_personalized_models():
    """Train and compare personalized models for multiple patients"""
    print("\n" + "="*60)
    print("PERSONALIZED MODELS COMPARISON")
    print("="*60)
    
    results = {}
    
    # Test on first 3 patients for comparison
    for patient_id in SUBJECTS[:3]:
        try:
            print(f"\n{'='*40}")
            print(f"Training personalized model for {patient_id}")
            print('='*40)
            
            # Load and split patient data
            X, y = load_patient_data(patient_id)
            X_train, X_test, y_train, y_test = create_time_series_split(
                X, y, train_ratio=TRAIN_TEST_SPLIT
            )
            
            # Train GP
            gp, X_scaler, y_scaler = train_gp_model(
                X_train, y_train, kernel_type=KERNEL_TYPE, normalize=True
            )
            
            # Evaluate
            _, _, mse, mae, _, r2 = evaluate_gp_model(
                gp, X_test, y_test, X_scaler, y_scaler
            )
            
            results[patient_id] = {
                'mse': mse,
                'mae': mae,
                'r2': r2,
                'n_samples': len(X)
            }
            
        except Exception as e:
            print(f"Error processing {patient_id}: {e}")
    
    # Display comparison
    print("\n" + "="*60)
    print("PERSONALIZED MODELS COMPARISON RESULTS")
    print("="*60)
    
    print(f"\n{'Patient':<10} {'Samples':<10} {'MSE':<12} {'MAE':<12} {'R²':<10}")
    print("-" * 55)
    
    for patient_id, metrics in results.items():
        print(f"{patient_id:<10} {metrics['n_samples']:<10} {metrics['mse']:<12.6f} "
              f"{metrics['mae']:<12.6f} {metrics['r2']:<10.3f}")
    
    # Calculate averages
    avg_mse = np.mean([m['mse'] for m in results.values()])
    avg_mae = np.mean([m['mae'] for m in results.values()])
    avg_r2 = np.mean([m['r2'] for m in results.values()])
    
    print("-" * 55)
    print(f"{'AVERAGE':<10} {'-':<10} {avg_mse:<12.6f} {avg_mae:<12.6f} {avg_r2:<10.3f}")

# ---------------- MAIN EXECUTION ----------------
def main():
    print("=" * 60)
    print("GAUSSIAN PROCESS PATIENT SIMULATOR")
    print(f"Mode: {RUN_MODE.upper()}")
    print("=" * 60)
    
    try:
        if RUN_MODE == "test":
            # Fast test mode - minimal data
            gp, X_scaler, y_scaler, mse, mae, r2 = run_test_mode()
            patient_count = 1
            
        elif RUN_MODE == "single_patient":
            # Train on a single patient
            gp, X_scaler, y_scaler, mse, mae, r2 = run_single_patient_mode(TARGET_PATIENT)
            patient_count = 1
            
        elif RUN_MODE == "global_all_patients":
            # Train on all patients
            gp, X_scaler, y_scaler, mse, mae, r2 = run_global_all_patients_mode()
            patient_count = len(SUBJECTS)
            
        elif RUN_MODE == "compare_personalized":
            # Compare personalized models
            compare_personalized_models()
            return
        elif RUN_MODE == "all_patients_individual":
            for patient_id in SUBJECTS:
                TARGET_PATIENT = patient_id
                gp, X_scaler, y_scaler, mse, mae, r2 = run_single_patient_mode(patient_id)
                patient_count = 1
                #import joblib
                #model_dir = r"C:\Users\bhara\OneDrive\Desktop\gp_patient_simulators_full"
                #os.makedirs(model_dir, exist_ok=True)
                model_data = {
                    'gp': gp, 'X_scaler': X_scaler, 'y_scaler': y_scaler,
                    'kernel_type': KERNEL_TYPE, 'run_mode': RUN_MODE,
                    'patient_count': patient_count,
                    'test_performance': {'mse': mse, 'mae': mae, 'r2': r2}
                }
                #model_file = os.path.join(model_dir, f"gp_simulator_{patient_id}_{KERNEL_TYPE}.joblib")
                #joblib.dump(model_data, model_file)
                #print(f"✅ Saved: {model_file}")
            return

            
        else:
            raise ValueError(f"Unknown run mode: {RUN_MODE}")
        
        # Save model for later use (except in comparison mode)
        if RUN_MODE != "compare_personalized":
            import joblib
            model_dir = r"C:\Users\bhara\OneDrive\Desktop\gp_patient_simulators"

            os.makedirs(model_dir, exist_ok=True)
            
            model_data = {
                'gp': gp,
                'X_scaler': X_scaler,
                'y_scaler': y_scaler,
                'kernel_type': KERNEL_TYPE,
                'run_mode': RUN_MODE,
                'patient_count': patient_count,
                'test_performance': {'mse': mse, 'mae': mae, 'r2': r2}
            }
            
            model_file = os.path.join(model_dir, f"gp_simulator_{TARGET_PATIENT}_{KERNEL_TYPE}.joblib")

            joblib.dump(model_data, model_file)
            print(f"\n✅ Model saved to: {model_file}")
        
        print("\n" + "="*60)
        print("SIMULATION COMPLETE!")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ Error during execution: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()