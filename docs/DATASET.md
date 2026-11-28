# Dataset And Feature Pipeline

## Source

This project uses the XP1 simultaneous EEG-fMRI motor-imagery neurofeedback
dataset, OpenNeuro accession `ds002336`, snapshot `2.0.2`:

- Dataset DOI: https://doi.org/10.18112/openneuro.ds002336.v2.0.2
- OpenNeuro: https://openneuro.org/datasets/ds002336/versions/2.0.2
- License: CC0 1.0 Universal

Lioi, G., Cury, C., Perronnet, L., Mano, M., Bannier, E., Lecuyer, A., and
Barillot, C. (2019). *Simultaneous MRI-EEG during a motor imagery neurofeedback
task: an open access brain imaging dataset for multi-modal data integration*.
bioRxiv. https://doi.org/10.1101/862375

The related XP2 dataset is OpenNeuro `ds002338`; it is not used here.

## Condition And Subjects

The implemented pipeline uses the unimodal EEG neurofeedback condition
`task-eegNF`. Included subject identifiers are:

```text
xp101, xp102, xp103, xp104, xp105,
xp106, xp107, xp108, xp109, xp110
```

The expected source filename for each subject is:

```text
d_sub-<subject>_task-eegNF_NFeeg_scores.mat
```

The ten required files are included under `data/xp1_scores/`. They are exact
copies of:

```text
ds002336/derivatives/sub-<subject>/NF_eeg/
    d_sub-<subject>_task-eegNF_NFeeg_scores.mat
```

`data/xp1_scores/SOURCE_MANIFEST.csv` records the snapshot paths, byte sizes,
and OpenNeuro Git-annex MD5 identities.

## Variables Used

`scripts/get_vectors_lagged.py` reads the `NF_eeg` group and these keys:

| Key | Use in this project |
| --- | --- |
| `filtpower_left` | Filtered left motor-cortex EEG power |
| `filtpower_right` | Filtered right motor-cortex EEG power |
| `nf_laterality` | Recorded neurofeedback value used as the action variable |

No fMRI feature is used by the implemented controller pipeline.

## Laterality

For time index `t`, the feature builder computes:

```text
laterality(t) = (left_power(t) - right_power(t))
                / (left_power(t) + right_power(t) + 1e-9)
```

Positive values indicate left-dominant filtered power; negative values indicate
right-dominant filtered power. The small denominator constant is implemented in
`scripts/get_vectors_lagged.py`.

## Ordered Transitions

The session is split into 10 blocks. Each block contains 20 seconds of rest
followed by 20 seconds of task at 4 Hz. The rest segment supplies the real
history at the first task sample. Each task block contains 80 samples and yields
79 one-step transitions.

The five-dimensional controller state is:

```text
s(t) = [laterality(t), laterality(t-1), laterality(t-2),
        laterality(t-3), laterality(t-4)]
```

The recorded feedback/action is:

```text
a(t) = nf_laterality(t)
```

The simulator input and target are:

```text
X(t) = [s(t), a(t)]
y(t) = laterality(t+1)
```

This is a temporally ordered, observationally learned action-response mapping;
it does not by itself identify a causal treatment effect.

## Finite-Row Filtering And Split

Vector construction yields 790 candidate transitions per subject. Simulator
validation removes a row when any input element or its target is nonfinite.
The reviewed corrected validation artifact records exactly seven removed rows
and 783 finite transitions for every included subject.

After finite-row filtering, the saved simulator's chronological split is:

```text
training rows: 704 (indices 0 through 703)
held-out rows: 79 (indices 704 through 782)
```

The reset-aware recursive validator starts at index `704`, evaluates all 79
held-out transitions, and restores the recorded lag context at the task-block
boundary at filtered index `711`. These counts and reset indices are recorded
for every subject in the final V3 simulator-validation package.

## Local Vector Files

The exact V3 vectors are included under
`artifacts/task_feature_vectors_lagged_FIXED/`. Active runners expect:

```text
<subject>_X_vectors.npy
<subject>_y_targets.npy
<subject>_rest_seed_windows.npy   # optional but preferred
```

`X_vectors` has six columns in the order shown above. `y_targets` contains the
one-step target. `rest_seed_windows` stores the five laterality values used to
initialize a simulated task block from observed rest history.

The committed V3 package predates separate `rest_seed_windows` files, so the
runner deterministically derives block-start windows from each subject's
committed `X_vectors`. The vector builder now emits explicit seed files when
regenerating vectors.

To regenerate vectors into a new ignored directory:

```powershell
python -m scripts.get_vectors_lagged `
  --input-dir .\data\xp1_scores `
  --output-dir .\generated\task_feature_vectors_lagged_FIXED
```

The final V3 results use the committed vectors under `artifacts/`, not a later
regeneration.

## Local Simulator Files

The exact saved V3 simulator packages are included under
`artifacts/gp_patient_simulators_full/`. The directory contains:

```text
gp_simulator_<subject>_rational_quadratic.joblib
```

Each package is expected to contain the fitted GP, input scaler, target scaler,
and rest seed windows or enough metadata for the loader to attach local seed
windows. The corrected validator checks the fitted GP training-row count against
the chronologically ordered local vectors.

No GP training is required to reproduce the final V3 controller runs. The
historical fitting implementation is preserved in `legacy/GPsimV1.py`, but it
is not presented as an exact rebuild command: the final study accepted the
saved GP packages as fixed simulator artifacts, and retraining would create a
new set of models requiring fresh validation.

## Supplying Paths

Raw paths are machine-specific. Set local variables and pass them explicitly:

```powershell
$simulators = (Resolve-Path ".\artifacts\gp_patient_simulators_full").Path
$vectors = (Resolve-Path ".\artifacts\task_feature_vectors_lagged_FIXED").Path

python -m neurofeedback.final_rerun_v3 `
  --config configs\final_rerun_v3.json `
  --quick `
  --simulator-dir $simulators `
  --training-vector-dir $vectors `
  --results-dir results\final_rerun_v3_path_check
```

`neurofeedback/validate_simulators.py`, `neurofeedback/adaptation_rerun_v3.py`, and
`scripts/linear_trace_audit.py` accept the same two path overrides. Historical defaults
remain in compatibility modules so the original local pipeline is not broken.

## Distribution Boundary

The repository includes the ten CC0 MATLAB score derivatives used by the
implemented pipeline, the exact generated NumPy vectors, and the exact saved GP
simulators. It does not duplicate the full OpenNeuro EEG/fMRI BIDS archive,
full environment schedules, or posterior traces.

## Limitations

- Only 10 subjects and one implemented EEG neurofeedback condition are used.
- The learned transition can reflect confounding, measurement noise, and the
  behavioral policy that generated the observations.
- Lagged laterality and one recorded feedback value do not represent the full
  neurophysiological state.
- Seven nonfinite transitions per subject are excluded from validation.
- Strong one-step prediction does not guarantee faithful long recursive
  trajectories; the corrected rollout audit documents this gap.
- Simulation results are not clinical validation or evidence of treatment
  efficacy.
