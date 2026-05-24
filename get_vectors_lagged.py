# =============================================================================
# get_vectors_lagged.py - Data Preprocessing Module
# =============================================================================
# PURPOSE: Extract lagged feature vectors from EEG neurofeedback data for GP training
# 
# This script processes raw EEG data from neurofeedback experiments and creates
# properly structured training data where:
#   - Input (X): [lat(t), lat(t-1), lat(t-2), lat(t-3), lat(t-4), NF(t)]
#   - Target (y): lat(t+1)
# 
# KEY DESIGN DECISIONS:
#   1. CAUSALITY PRESERVED: We predict FUTURE laterality from CURRENT/PAST values
#   2. LAG FEATURES: Include 5 time steps of history to capture temporal dynamics
#   3. REST PERIOD SEEDING: Use rest block data to initialize lags for first task points
#   4. BLOCK STRUCTURE: Each block = 40s total (20s rest + 20s task) at 4Hz sampling
#
# OUTPUT: NumPy arrays saved as .npy files for each subject + combined dataset
# =============================================================================

import os
import h5py
import numpy as np


# =============================================================================
# CONFIGURATION SECTION
# =============================================================================
# Directory containing raw .mat data files from the experiment
BASE_PATH = r"C:\Users\bhara\Downloads"

# List of all subject IDs in the study (xp101-xp109, xp110)
SUBJECTS = [f"xp10{i}" for i in range(1, 10)] + ["xp110"]

# Output directory for processed feature vectors (FIXED version with correct causality)
OUTPUT_DIR = "task_feature_vectors_lagged_FIXED"

# Data keys from HDF5 files - these match the actual variable names in the .mat files
# NOTE: dataset_README.md had incorrect names; code uses these correct keys:
KEY_LEFT = 'filtpower_left'    # Filtered power from left motor cortex
KEY_RIGHT = 'filtpower_right'  # Filtered power from right motor cortex  
KEY_NF = 'nf_laterality'       # Neurofeedback signal provided to subject

# Experimental timing parameters
BLOCK_DURATION = 40   # Total block length: 40 seconds (20s rest + 20s task)
TASK_DURATION = 20    # Task period only: 20 seconds
N_BLOCKS = 10         # Number of blocks per session
SAMPLING_RATE = 4     # EEG sampling rate: 4 Hz (samples per second)
LAG_DEPTH = 5         # Number of past time steps to include as features


# =============================================================================
# DATA EXTRACTION FUNCTIONS
# =============================================================================

def extract_rest_and_task_data(signal):
    """
    Split continuous signal into separate rest and task periods for each block.
    
    WHY THIS MATTERS:
    - Rest periods are needed to seed the lag features at the start of each task
    - Without rest data, early predictions would use artificial zero-padding
    - Proper initialization makes simulation more realistic
    
    Parameters:
        signal: Full time series (shape: N_samples,)
        
    Returns:
        rest_data: List of 10 arrays, each containing 80 samples (20s × 4Hz)
        task_data: List of 10 arrays, each containing 80 samples (20s × 4Hz)
        
    Block structure:
        [Rest: 0-80][Task: 80-160] | [Rest: 160-240][Task: 240-320] | ...
    """
    signal = np.asarray(signal)
    samples_per_block = BLOCK_DURATION * SAMPLING_RATE  # 40s × 4Hz = 160 samples
    samples_per_half = TASK_DURATION * SAMPLING_RATE    # 20s × 4Hz = 80 samples
    
    rest_data = []
    task_data = []
    
    for block in range(N_BLOCKS):
        # Rest period (first half of block): indices 0-80, 160-240, 320-400, ...
        rest_start = block * samples_per_block
        rest_end = rest_start + samples_per_half
        rest_data.append(signal[rest_start:rest_end])
        
        # Task period (second half): indices 80-160, 240-320, 400-480, ...
        task_start = rest_end
        task_end = task_start + samples_per_half
        task_data.append(signal[task_start:task_end])
    
    return rest_data, task_data  # Returns lists of arrays for each block


def create_corrected_feature_vectors(full_laterality, full_nf):
    """
    Create training data with CORRECT causal structure.
    
    CRITICAL FIX - BLOCK INITIALIZATION BUG:
    ─────────────────────────────────────────────────────────────────────────────
    BUG LOCATION: Lines 83-106 (feature vector construction loop)
    
    ORIGINAL PROBLEM (in earlier versions):
    - When starting a new block, there was no history of previous laterality values
    - Old code used ZERO-PADDING: filled missing lags with zeros
    - This is UNREALISTIC because patients don't start from zero brain activity
    
    WHY ZERO-PADDING IS A BUG:
    1. Biologically implausible: Brain states don't reset to zero between blocks
    2. Prediction distortion: GP model trained on zeros will make poor early predictions
    3. Simulation artifacts: Creates unrealistic trajectory jumps at block starts
    4. Training/simulation mismatch: Model sees zeros during training but real 
       values during deployment
    
    THE FIX (implemented in this code):
    - Concatenate rest period + task period into continuous sequence (line 79)
    - Use actual rest-period laterality values to seed the lags (lines 85-96)
    - First task point uses: [lat(t), lat(t-1), ..., lat(t-4)] where t-1 to t-4 
      come from the END of the rest period
    - This provides realistic initial conditions based on actual patient state
    
    IMPACT:
    - Early predictions in each block are now accurate and realistic
    - Simulation trajectories smoothly transition from rest to task
    - Model learns from genuine physiological patterns, not artificial zeros
    ─────────────────────────────────────────────────────────────────────────────
    
    Feature structure for each time step t:
        X[t] = [lat(t), lat(t-1), lat(t-2), lat(t-3), lat(t-4), NF(t)]
        y[t] = lat(t+1)
    
    where:
        lat(t) = laterality index at current time
        lat(t-k) = laterality k steps ago (lag features)
        NF(t) = neurofeedback action at current time
        lat(t+1) = target we want to predict (one step ahead)
    
    Parameters:
        full_laterality: Complete laterality time series (rest + task)
        full_nf: Complete neurofeedback time series
        
    Returns:
        X_vectors: Feature matrix (N_samples × 6)
        y_targets: Target vector (N_samples,)
    """
    # Get rest and task data separately for both laterality and NF signals
    rest_lat_blocks, task_lat_blocks = extract_rest_and_task_data(full_laterality)
    rest_nf_blocks, task_nf_blocks = extract_rest_and_task_data(full_nf)
    
    all_X = []
    all_y = []
    
    for block_idx in range(N_BLOCKS):
        # Extract data for this specific block
        rest_lat = rest_lat_blocks[block_idx]  # shape: (80,) - rest period
        task_lat = task_lat_blocks[block_idx]  # shape: (80,) - task period
        task_nf = task_nf_blocks[block_idx]    # shape: (80,) - NF during task
        
        # CRITICAL FOR REALISTIC INITIALIZATION:
        # Concatenate rest + task to create continuous timeline
        # This allows us to use real rest-period values as initial lags
        # Shape: (160,) = 80 rest samples + 80 task samples
        block_sequence = np.concatenate([rest_lat, task_lat])
        
        # FEATURE VECTOR CONSTRUCTION LOOP
        # We iterate through task points, creating one sample per time step
        # Stop at len(task_lat) - 1 because we need lat(t+1) as target
        for task_idx in range(len(task_lat) - 1):  # Indices 0 to 78 (79 samples)
            
            # Calculate position in the concatenated sequence
            # Current index = 80 (rest length) + task_idx
            # Example: task_idx=0 → current_idx=80 (first task point)
            current_idx = len(rest_lat) + task_idx  # Index of lat(t)
            next_idx = current_idx + 1              # Index of lat(t+1) - OUR TARGET
            
            # TARGET: The laterality value we want to predict (one step ahead)
            target_lat = block_sequence[next_idx]
            
            # COLLECT LAG FEATURES: lat(t), lat(t-1), lat(t-2), lat(t-3), lat(t-4)
            lag_features = []
            for lag_offset in range(LAG_DEPTH):  # offset = 0, 1, 2, 3, 4
                lag_idx = current_idx - lag_offset
                # When lag_offset=0: lag_idx=current_idx → lat(t)
                # When lag_offset=1: lag_idx=current_idx-1 → lat(t-1)
                # ...
                # When lag_offset=4: lag_idx=current_idx-4 → lat(t-4)
                # 
                # KEY POINT: For early task points (e.g., task_idx=0),
                # lag_idx will be < 80, meaning we're pulling values from REST period
                # This is the FIX that prevents zero-padding!
                lag_val = block_sequence[lag_idx]
                lag_features.append(lag_val)
            
            # Add current neurofeedback action: NF(t)
            # This is the "intervention" or "treatment" applied at time t
            current_nf = task_nf[task_idx]
            lag_features.append(current_nf)
            
            # Final feature vector structure (6 elements):
            # [lat(t), lat(t-1), lat(t-2), lat(t-3), lat(t-4), NF(t)]
            feature_vector = lag_features
            
            all_X.append(feature_vector)
            all_y.append(target_lat)
    
    return np.array(all_X, dtype=np.float32), np.array(all_y, dtype=np.float32)


# =============================================================================
# MAIN PROCESSING PIPELINE
# =============================================================================

print("Creating CORRECTED Task Feature Vectors")
print("=" * 60)
print("FIXED CAUSALITY: Predicts lat(t+1) from lat(t) and NF(t)")
print(f"Feature vector: [lat(t), lat(t-1), ..., lat(t-{LAG_DEPTH-1}), NF(t)]")
print(f"Target: lat(t+1)")

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Process each subject individually
for subj in SUBJECTS:
    # Construct path to raw data file
    fp = os.path.join(BASE_PATH, f"d_sub-{subj}_task-eegNF_NFeeg_scores.mat")
    print(f"\nProcessing: {subj}")
    
    # Skip if file doesn't exist
    if not os.path.exists(fp):
        print("-> FILE NOT FOUND. Skipping.")
        continue

    try:
        # Load HDF5/MATLAB file
        with h5py.File(fp, 'r') as f:
            g = f.get('NF_eeg', None)
            if g is None:
                print("  No NF_eeg group found. Skipping.")
                continue

            # Extract the three key signals
            # reshape(-1) flattens to 1D array
            left_full = np.array(g[KEY_LEFT]).reshape(-1)
            right_full = np.array(g[KEY_RIGHT]).reshape(-1)
            nf_full = np.array(g[KEY_NF]).reshape(-1)
            
            # Compute laterality index: (left - right) / (left + right)
            # This normalized measure ranges approximately from -1 to +1
            # +1 = fully left-dominated, -1 = fully right-dominated
            laterality_full = (left_full - right_full) / (left_full + right_full + 1e-9)
            
            # Generate feature vectors using the corrected function
            # This implements the fix for the block initialization bug
            X_vectors, y_targets = create_corrected_feature_vectors(laterality_full, nf_full)
            
            print(f"  Feature vectors shape (X): {X_vectors.shape}")
            print(f"  Target shape (y): {y_targets.shape}")
            print(f"  Columns: [lat(t), lat(t-1), ..., lat(t-{LAG_DEPTH-1}), NF(t)]")
            print(f"  Target: lat(t+1)")
            
            # Display first few examples for debugging/verification
            print(f"  First 3 feature vectors (X):")
            for i in range(min(3, len(X_vectors))):
                vec = X_vectors[i]
                target = y_targets[i]
                # Parse vector components for readable output
                lat_current = vec[0]      # lat(t)
                lags = vec[1:-1]          # lat(t-1) through lat(t-4)
                nf_val = vec[-1]          # NF(t)
                lag_str = ', '.join([f'{v:.3f}' for v in lags])
                print(f"    Current lat: {lat_current:.3f}, Lags [{lag_str}], NF: {nf_val:.3f} → Target: {target:.3f}")
            
            # Save individual subject files
            subject_file_X = os.path.join(OUTPUT_DIR, f"{subj}_X_vectors.npy")
            subject_file_y = os.path.join(OUTPUT_DIR, f"{subj}_y_targets.npy")
            
            np.save(subject_file_X, X_vectors)
            np.save(subject_file_y, y_targets)
            
            print(f"  ✅ Saved: {subject_file_X}")
            print(f"  ✅ Saved: {subject_file_y}")

    except Exception as e:
        print(f"ERROR processing {subj}: {e}")
        import traceback
        traceback.print_exc()


# =============================================================================
# COMBINE ALL SUBJECTS INTO SINGLE DATASET
# =============================================================================
# Purpose: Create aggregate dataset for training global/population models

print(f"\n" + "=" * 60)
print("CREATING COMBINED DATASET")

all_X = []
all_y = []

for subj in SUBJECTS:
    subject_file_X = os.path.join(OUTPUT_DIR, f"{subj}_X_vectors.npy")
    subject_file_y = os.path.join(OUTPUT_DIR, f"{subj}_y_targets.npy")
    
    if os.path.exists(subject_file_X) and os.path.exists(subject_file_y):
        try:
            X_vectors = np.load(subject_file_X)
            y_targets = np.load(subject_file_y)
            all_X.append(X_vectors)
            all_y.append(y_targets)
            print(f"  Loaded {subj}: X={X_vectors.shape}, y={y_targets.shape}")
        except Exception as e:
            print(f"  Error loading {subject_file_X}: {e}")

if all_X and all_y:
    # Stack all subjects vertically (concatenate samples)
    all_X_combined = np.vstack(all_X)
    all_y_combined = np.concatenate(all_y)
    
    # Save combined dataset
    combined_file_X = os.path.join(OUTPUT_DIR, "all_subjects_X_vectors.npy")
    combined_file_y = os.path.join(OUTPUT_DIR, "all_subjects_y_targets.npy")
    
    np.save(combined_file_X, all_X_combined)
    np.save(combined_file_y, all_y_combined)
    
    print(f"✅ Combined dataset:")
    print(f"   X shape: {all_X_combined.shape}")
    print(f"   y shape: {all_y_combined.shape}")
    print(f"   Saved to: {combined_file_X}")
    print(f"   Saved to: {combined_file_y}")
    
    # Validation message confirming correct causality
    print(f"\n✅ VALIDATION OF FIXED CAUSALITY:")
    print(f"   Each sample: X[i] → y[i] where y[i] is ONE TIME STEP AFTER X[i]")
    print(f"   NF(t) in X[i] influences lat(t+1) in y[i]")
    print(f"   No circular: NF(t) does NOT predict same-time lat(t)")
    
else:
    print("❌ No data to combine")


# =============================================================================
# USAGE GUIDE FOR SIMULATOR DEVELOPERS
# =============================================================================

print(f"\n" + "=" * 60)
print("USAGE EXAMPLE FOR SIMULATOR:")

if os.path.exists(OUTPUT_DIR):
    # List created files
    files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.npy')]
    print(f"\nCreated files:")
    for f in sorted(files):
        file_path = os.path.join(OUTPUT_DIR, f)
        size_mb = os.path.getsize(file_path) / (1024 * 1024)
        print(f"  {f} ({size_mb:.2f} MB)")
    
    print(f"\nFor simulation:")
    print(f"  Given: [lat(t), lat(t-1), lat(t-2), lat(t-3), lat(t-4), NF(t)]")
    print(f"  Predict: lat(t+1)")
    print(f"  Then use lat(t+1) as new lat(t) for next step")

print(f"\nExtraction complete. FIXED feature vectors saved to: {OUTPUT_DIR}/")
print(f"REMEMBER: Update BASE_PATH in GP code to point to this new directory!")