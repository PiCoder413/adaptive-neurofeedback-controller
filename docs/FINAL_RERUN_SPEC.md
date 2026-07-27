# Final Rerun V3 Specification

Status: frozen prospectively before viewing final-rerun-v3 outcomes.

Configuration source: `configs/final_rerun_v3.json`

Final-rerun-v3 outputs are written to new versioned directories. Existing V2
outputs are preserved unchanged for provenance and comparison.

## Scope

Final-rerun-v3 is a controlled correction and reproducibility upgrade. It does
not redesign the controllers, retune support controls, retrain saved GP
simulators, restore MLP-TS to the comparison, replace manuscript values, or
modify historical result packages.

The previous final experiment remains historical evidence. It used the legacy
flattened downward-volatility metric and preliminary tuned hyperparameters.
Final-rerun-v3 corrects block-boundary handling, freezes rounded
human-readable parameters, and exports reusable evaluation traces.

## Frozen Configuration

```text
experiment_version = final-rerun-v3
metric_schema_version = block-aware-downward-variation-v1
n_rff_features = 100
kernel = rational_quadratic
lengthscale = 0.5
prior_variance = 1.0
observation_noise_variance = 0.01
train_exploration_scale = 1.0
evaluation_exploration_scale = 0.1
negative_change_reward_weight = 2.5
training_episodes_per_nonheldout_subject = 2
action_low = -0.70
action_high = 0.50
action_bins = 50
seeds = [42, 0, 1]
subjects = [xp101, xp102, xp103, xp104, xp105,
            xp106, xp107, xp108, xp109, xp110]
methods = [rff_ts, linear_ts]
baseline = bounded_mirror
support_modes = [off, soft, hard]
evaluation_update_mode = online
adaptation_support_mode = soft
adaptation_modes = [online, frozen]
rest_seed_mode = balanced_permutation
simulator_noise_enabled = true
bootstrap_resamples = 10000
bootstrap_seed = 20260731
percentile_method = linear
bootstrap_unit = subject
seed_aggregation = average_within_subject_before_bootstrap
```

No final-rerun-v3 tuning is allowed after outcomes are viewed. Preliminary
Optuna work informed the parameter scale; the rounded values above were frozen
for this rerun. This is not claimed as preregistration independent of the
preliminary work.

## Learning Reward

For transition change

```text
delta = next_laterality - previous_laterality
```

the base learning reward is

```text
reward = delta        if delta > 0
reward = 2.5 * delta  if delta <= 0
```

Because `delta` is negative in the second case, the reward is more negative.
This weight affects controller learning only. It is not applied to the reported
downward-variation evaluation metric.

## Outcome Hierarchy

Primary:

- `mean_laterality_improvement`

Secondary:

- `downward_variation_improvement`

Exploratory:

- `slope_improvement`
- `final_laterality_improvement`
- positive-subject counts
- support/OOD diagnostics
- subject-influence results

## Stability Metrics

Historical V2 behavior is explicitly named
`legacy_flattened_downward_volatility`. It flattens independently reset blocks,
applies `np.diff`, and sums negative differences. Its signed, nonpositive values
and historical column names remain unchanged.

For final-rerun-v3, let block `b` have actual initial laterality `l[b,0]` and 79
generated values `l[b,1]` through `l[b,79]`. The block-aware nonnegative cost is

```text
downward_variation =
    sum over b=1..10 and t=1..79 of max(l[b,t-1] - l[b,t], 0)
```

This includes each block's first real transition and excludes all independent
block-reset gaps. It is not multiplied by the learning-reward weight.

```text
downward_variation_improvement =
    mirror_downward_variation - controller_downward_variation
```

Lower cost is better, so positive improvement favors the controller. V3 uses
only these new columns:

- `downward_variation`
- `mirror_downward_variation`
- `downward_variation_improvement`
- `downward_variation_win`

## Support Configuration

```text
k_neighbors = 50
action_percentiles = [5, 95]
min_valid_actions = 3
fallback_to_global = true
lambda_ood = 0.05
lambda_jump = 0.1
lambda_saturation = 0.1
lambda_action_change = 0.0
saturation_percentiles = [5, 95]
jump_percentile = 95
hard_action_filter = true
diagnostic_logging = true
```

`lambda_action_change` is explicitly inactive. Action smoothness is not
penalized. Soft and Hard support are not retuned. These controls are empirical
training-support constraints, not clinical or physiological safety controls.

## Randomness And Pairing

- Environment seeds depend on base seed, subject, phase, and repeat index.
- Environment schedules are independent of method and support mode.
- RFF representation seeds depend on base seed, held-out subject, and method,
  but not support mode.
- Policy seeds may depend on support mode and phase.
- Controller and bounded-mirror trajectories use the intended paired schedule.
- Separate RFF and Linear packages use identical environment schedules.
- Simulator Gaussian noise remains enabled and unchanged.

## Evaluation Traces

Each held-out row records experiment and metric versions, run/config/Git
identity, seed, subject, method, support mode, update mode, mirror mode, block
and step indices, actual initial block laterality, previous and next laterality,
NF action, base and final rewards, simulator noise, environment/policy/
representation seeds, and available support/OOD diagnostics.

The traces contain 790 rows per completed evaluation combination and are
sufficient to recompute mean laterality, slope, final laterality, block-aware
downward variation, mirror differences, and support diagnostics. Pretraining
steps are not exported. Adaptation packages additionally store compact
before/after posterior means and covariance diagonals with change norms for
frozen-versus-online verification.

## Aggregation

Seeds are averaged within subject and condition. The 10 resulting subject means
are the bootstrap units. Confidence intervals use 10,000 resamples, seed
`20260731`, and NumPy's linear 2.5/97.5 percentile method.

Outputs additionally contain the median, positive-subject count and proportion,
every leave-one-subject-out mean, minimum and maximum leave-one-subject-out
means, the most influential subject, the mean after removing the largest
positive responder, and whether that reduced mean remains positive.

## Output And Resume Policy

All generated artifacts live below `results/final_rerun_v3/`. The controller,
adaptation, validation, aggregation, audit, and quick packages use separate
subdirectories.

The v3 runners refuse historical locations, nonempty new runs, mismatched
config/source/Git hashes, duplicate completed combinations, and attempts to
resume completed packages. An interrupted run may resume only when its manifest
matches the experiment version, metric schema, frozen config hash, Git commit,
and every source hash. Verified combinations are skipped; incomplete
combinations are rebuilt without appending duplicates. There is no generic
overwrite option.

Each major package has a manifest, checkpoint state, and `RUN_COMPLETE.json`.
Manifests record source branch and commit, dirty status, exact command and
timestamps, package versions, complete controller and support parameters,
outcome and aggregation definitions, source file hashes, resume events,
completed combinations, and failed combinations.
