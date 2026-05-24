# save_task_feature_vectors_lagged_FIXED.py
# Save task data with lag-based features for Gaussian Process simulator
# FIXED VERSION: Predicts lat(t+1) from [lat(t), lat(t-1), ..., lat(t-4), NF(t)]

import os
import h5py
import numpy as np


# ---------------- CONFIG ----------------
BASE_PATH = r"C:\Users\bhara\Downloads"
SUBJECTS = [f"xp10{i}" for i in range(1, 10)] + ["xp110"]
OUTPUT_DIR = "task_feature_vectors_lagged_FIXED"  # NEW DIRECTORY!

# Keys from your working code
KEY_LEFT = 'filtpower_left'
KEY_RIGHT = 'filtpower_right'
KEY_NF = 'nf_laterality'


# Experimental parameters
BLOCK_DURATION = 40   # 20s rest + 20s task  
TASK_DURATION = 20    # seconds per task block
N_BLOCKS = 10         # 10 blocks total
SAMPLING_RATE = 4     # Hz
LAG_DEPTH = 5         # Number of previous points to include


# ---------------- CORRECTED EXTRACTION FUNCTION ----------------
def extract_rest_and_task_data(signal):
    """Extract both rest and task periods from the signal"""
    signal = np.asarray(signal)
    samples_per_block = BLOCK_DURATION * SAMPLING_RATE  # 40s * 4Hz = 160 samples
    samples_per_half = TASK_DURATION * SAMPLING_RATE    # 20s * 4Hz = 80 samples
    
    rest_data = []
    task_data = []
    
    for block in range(N_BLOCKS):
        # Rest period (first half of block)
        rest_start = block * samples_per_block
        rest_end = rest_start + samples_per_half
        rest_data.append(signal[rest_start:rest_end])
        
        # Task period (second half of block)
        task_start = rest_end
        task_end = task_start + samples_per_half
        task_data.append(signal[task_start:task_end])
    
    return rest_data, task_data  # Returns lists of arrays for each block


def create_corrected_feature_vectors(full_laterality, full_nf):
    """
    Create feature vectors with CORRECT causality:
    
    For each task point t:
        X = [lat(t), lat(t-1), lat(t-2), lat(t-3), lat(t-4), NF(t)]
        y = lat(t+1)
    
    Uses rest block data to seed lags for early task points
    Skips last task point in each block (no t+1 available)
    """
    # Get rest and task data for laterality and NF
    rest_lat_blocks, task_lat_blocks = extract_rest_and_task_data(full_laterality)
    rest_nf_blocks, task_nf_blocks = extract_rest_and_task_data(full_nf)
    
    all_X = []
    all_y = []
    
    for block_idx in range(N_BLOCKS):
        # Get data for this specific block
        rest_lat = rest_lat_blocks[block_idx]  # shape: (80,)
        task_lat = task_lat_blocks[block_idx]  # shape: (80,)
        task_nf = task_nf_blocks[block_idx]    # shape: (80,)
        
        # Combine rest and task for continuous indexing
        # Last part of rest (for seeding) + entire task
        block_sequence = np.concatenate([rest_lat, task_lat])  # shape: (160,)
        
        # We can only create vectors up to the second-to-last task point
        # because we need lat(t+1) as target
        for task_idx in range(len(task_lat) - 1):  # Stop at 78 instead of 79
            # Global index in block_sequence (80 from rest + task_idx)
            current_idx = len(rest_lat) + task_idx  # Index of lat(t)
            next_idx = current_idx + 1              # Index of lat(t+1) - OUR TARGET
            
            # Target: lat(t+1)
            target_lat = block_sequence[next_idx]
            
            # Collect lags: lat(t), lat(t-1), lat(t-2), lat(t-3), lat(t-4)
            lag_features = []
            for lag_offset in range(LAG_DEPTH):  # 0, 1, 2, 3, 4
                lag_idx = current_idx - lag_offset  # When offset=0 → lat(t), offset=1 → lat(t-1), etc.
                lag_val = block_sequence[lag_idx]
                lag_features.append(lag_val)
            
            # Add current NF action: NF(t)
            current_nf = task_nf[task_idx]
            lag_features.append(current_nf)
            
            # Create feature vector: [lat(t), lat(t-1), lat(t-2), lat(t-3), lat(t-4), NF(t)]
            feature_vector = lag_features
            
            all_X.append(feature_vector)
            all_y.append(target_lat)
    
    return np.array(all_X, dtype=np.float32), np.array(all_y, dtype=np.float32)


# ---------------- MAIN PROCESSING ----------------
print("Creating CORRECTED Task Feature Vectors")
print("=" * 60)
print("FIXED CAUSALITY: Predicts lat(t+1) from lat(t) and NF(t)")
print(f"Feature vector: [lat(t), lat(t-1), ..., lat(t-{LAG_DEPTH-1}), NF(t)]")
print(f"Target: lat(t+1)")

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

for subj in SUBJECTS:
    fp = os.path.join(BASE_PATH, f"d_sub-{subj}_task-eegNF_NFeeg_scores.mat")
    print(f"\nProcessing: {subj}")
    
    if not os.path.exists(fp):
        print("-> FILE NOT FOUND. Skipping.")
        continue

    try:
        with h5py.File(fp, 'r') as f:
            g = f.get('NF_eeg', None)
            if g is None:
                print("  No NF_eeg group found. Skipping.")
                continue

            # Load full data
            left_full = np.array(g[KEY_LEFT]).reshape(-1)
            right_full = np.array(g[KEY_RIGHT]).reshape(-1)
            nf_full = np.array(g[KEY_NF]).reshape(-1)
            
            # Calculate laterality for entire session
            laterality_full = (left_full - right_full) / (left_full + right_full + 1e-9)
            
            # Create CORRECTED feature vectors
            X_vectors, y_targets = create_corrected_feature_vectors(laterality_full, nf_full)
            
            print(f"  Feature vectors shape (X): {X_vectors.shape}")
            print(f"  Target shape (y): {y_targets.shape}")
            print(f"  Columns: [lat(t), lat(t-1), ..., lat(t-{LAG_DEPTH-1}), NF(t)]")
            print(f"  Target: lat(t+1)")
            
            # Show example of first few vectors
            print(f"  First 3 feature vectors (X):")
            for i in range(min(3, len(X_vectors))):
                vec = X_vectors[i]
                target = y_targets[i]
                # First 5 values are lat(t) through lat(t-4)
                lat_current = vec[0]
                lags = vec[1:-1]
                nf_val = vec[-1]
                lag_str = ', '.join([f'{v:.3f}' for v in lags])
                print(f"    Current lat: {lat_current:.3f}, Lags [{lag_str}], NF: {nf_val:.3f} → Target: {target:.3f}")
            
            # Save individual subject vectors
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


# ---------------- CREATE COMBINED DATASET ----------------
print(f"\n" + "=" * 60)
print("CREATING COMBINED DATASET")

# Load all subject files and combine them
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
    # Stack all subjects' data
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
    
    # Quick validation of fixed causality
    print(f"\n✅ VALIDATION OF FIXED CAUSALITY:")
    print(f"   Each sample: X[i] → y[i] where y[i] is ONE TIME STEP AFTER X[i]")
    print(f"   NF(t) in X[i] influences lat(t+1) in y[i]")
    print(f"   No circular: NF(t) does NOT predict same-time lat(t)")
    
else:
    print("❌ No data to combine")


# ---------------- USAGE EXAMPLE ----------------
print(f"\n" + "=" * 60)
print("USAGE EXAMPLE FOR SIMULATOR:")

if os.path.exists(OUTPUT_DIR):
    # Show what files were created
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