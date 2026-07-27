# Experiment Spec V2

This document specifies the previous final configuration. Final-rerun-v3
outputs are written to new versioned directories. Existing V2 outputs are
preserved unchanged for provenance and comparison. See
`docs/FINAL_RERUN_SPEC.md` for the rounded v3 configuration and block-aware
metric.

This project is a rigorous, reproducible proof-of-concept study of a myopic
contextual-bandit controller embedded in an action-dependent dynamical
simulation. It is not a state-of-the-art clinical neurofeedback system.

## Code Sources

- `get_vectors_lagged.py:8-9` defines the feature vector
  `[lat(t), lat(t-1), lat(t-2), lat(t-3), lat(t-4), NF(t)] -> lat(t+1)`.
- `get_vectors_lagged.py:43-49` sets 10 blocks, 20-second task periods, 4 Hz
  sampling, and five lagged laterality context values.
- `get_vectors_lagged.py:95-132` creates temporally ordered transitions and
  caches rest seed windows from real block starts.
- `legacy/GPsimV1.py` records the historical chronological train/test split; the
  researcher-confirmed final saved simulators use a chronological 90/10 split.
- `legacy/GPsimV1.py` defines the historical GP kernel choices, including Rational
  Quadratic.
- `legacy/GPsimV1.py` standardizes GP inputs and targets before fitting.
- `simulation_core.py:59-90` defines the legacy GP simulator step, including
  clipping and Gaussian rollout noise.
- `simulation_core.py:113-211` defines the legacy episode rollout, mirror action,
  and online controller update behavior.
- `rff_bandit.py:4-79` defines the RFF Thompson sampler.
- `baseline_bandits.py:24-109` defines the Linear Thompson sampler.
- `baseline_bandits.py:112-264` defines the Bootstrapped MLP Thompson sampler.
- `support_constraints.py:100-150` builds support/OOD statistics.
- `support_constraints.py:153-192` defines hard local action filtering.
- `support_constraints.py:224-268` defines the support-aware reward penalty.
- `legacy/final_experiment.py:37-60` records the legacy final-run paths and controller
  constants preserved by V2.

## Data And Simulator

Each subject has temporally ordered transitions:

```text
[lat(t), lat(t-1), lat(t-2), lat(t-3), lat(t-4), NF(t)] -> lat(t+1)
```

There are 10 blocks per episode. Each task block has 80 task samples, giving 79
one-step transitions per block. The controller context contains five laterality
values. The externally supplied saved GP models are treated as subject-specific
Rational Quadratic simulators trained with the confirmed chronological 90/10
split. `validate_simulators.py` verifies `gp.X_train_.shape`
against the full subject-vector row count and reconstructs the final 10 percent
test set from the ordered feature vectors.

The GP uses standardized inputs and, when `y_scaler` is present, standardized
targets. Predictive means are inverse-transformed to laterality units. Predictive
standard deviations are converted by multiplication with `y_scaler.scale_[0]`,
not by inverse transforming a standard deviation.

Legacy rollout adds Gaussian simulator noise with standard deviation 0.02 after
the GP mean is clipped to `[-1, 1]`; V2 can disable this for validation and logs
the exact noise sequence for experiments.

## Controller Constants

V2 preserves:

```text
N_RFF_FEATURES = 100
BANDIT_KERNEL = "rational_quadratic"
LENGTHSCALE = 0.5426
PRIOR_VAR = 1.0
NOISE_VAR = 0.01
TRAIN_EXPLORATION = 1.0337
EVAL_EXPLORATION = 0.1023
VOLATILITY_WEIGHT = 2.7084
N_TRAIN_EPISODES = 2
ACTION_LOW = -0.70
ACTION_HIGH = 0.50
ACTION_BINS = 50
EVAL_SEEDS = [42, 0, 1]
```

Actions are selected from 50 equally spaced bins in `[-0.70, 0.50]`.

## Episode Initialization And Randomness

V2 primary behavior uses balanced randomized rest initialization. For 10 blocks
and 10 valid rest seed windows, one random permutation of indices 0 through 9 is
generated and each rest seed window is used exactly once. If there are more
blocks than windows, shuffled permutations are concatenated. If no valid rest
windows exist, the episode falls back to zero windows and emits a warning.

V2 separates randomness into:

- `environment_rng`: rest-window permutation and simulator Gaussian noise.
- `policy_rng`: Thompson samples, MLP ensemble-member sampling, and
  controller-specific randomness.

For a fixed `base_seed + subject + phase + repeat_index`, all methods and
support modes receive the same environment schedule. The RFF representation
seed depends on the base seed, held-out subject, and method, but not support
mode. The policy seed may depend on support mode and episode phase. V2 logs
`rest_seed_indices`,
`initial_laterality_per_block`, `environment_seed`, `policy_seed`, and
`simulator_noise_enabled`.

## Mirror Baselines

Bounded mirror is the primary paper baseline:

```text
action = clip(current_laterality, -0.70, 0.50)
```

Native mirror is an appendix sensitivity analysis:

```text
action = clip(current_laterality, -1.0, 1.0)
```

Mirror feedback does not learn and is independent of Off, Soft, and Hard support
modes. V2 simulates mirror once per base seed, held-out subject, and mirror mode,
then reuses the same trajectory and metrics for all support-mode comparisons.

## Reward And Support

Base reward is:

```text
delta = lat(t+1) - lat(t)
reward = delta if delta > 0 else VOLATILITY_WEIGHT * delta
```

Off support uses the base reward and the full action grid. Soft support uses the
full action grid but subtracts OOD, jump, saturation, and optional action-change
penalties. Hard support uses local nearest-neighbor action percentiles to filter
candidate actions before selection; if too few local actions are available, it
falls back to global support or nearest local actions as implemented in
`support_constraints.py:153-192`.

Support statistics are built fold-specifically from the nine non-held-out
subjects only. They include local laterality contexts, NF actions, nearest
neighbor distances, global action percentiles, laterality saturation
percentiles, and jump percentiles.

## Evaluation

Primary experiment:

- Subjects: `xp101` through `xp109` and `xp110`.
- Reported methods: `rff_ts` and `linear_ts`.
- Support modes: Off, Soft, Hard.
- Seeds: 42, 0, 1.
- Training: two pretraining episodes per non-held-out simulator.
- Evaluation: online held-out updates by default, with frozen evaluation as an
  ablation.
- Rest initialization: balanced randomized permutation.
- Environment randomness: common across methods and support modes.
- Mirror: bounded primary baseline.

Held-out online update behavior means the controller updates from simulated
held-out transitions during the evaluation episode. Held-out real feature
vectors are not used for pre-fitting or support statistics.

## Metrics

Higher is better for laterality slope improvement, mean laterality improvement,
final laterality improvement, and positive-subject percentage. Downward
volatility is the sum of negative trajectory differences; less negative raw
volatility is better, so the paired improvement is
`controller_downward_volatility - mirror_downward_volatility`.

This V2 definition is retained under the explicit historical name
`legacy_flattened_downward_volatility`; it is not reinterpreted as the v3
block-aware downward-variation cost.

Core metrics:

- Mean laterality over all evaluation steps.
- Final laterality at the last evaluation step.
- Slope of the 10 block means.
- Downward volatility.
- Paired controller-minus-mirror effects.
- OOD/support diagnostics: mean/max OOD, nearest-neighbor distance, support
  violation rate, saturation rate, fallback rate, action jump metrics, and valid
  action counts.

Aggregation first averages across seeds within each subject/method/support
mode/evaluation mode/mirror mode, then summarizes across the 10 subjects.
Bootstrap confidence intervals use 10,000 subject resamples, seed `20260731`,
and the linear 2.5/97.5 percentile method. Nonfinite metric values are removed
before seed and subject summaries.

## Validation And Audits

`validate_simulators.py` reports one-step MAE, RMSE, R2, and mean signed error
for persistence, linear autoregression, matched validation-only Rational
Quadratic GPs without and with NF, and the saved full GP with NF. The matched GPs
use identical rows and fit settings and differ only in five versus six input
dimensions. For the full GP it also reports 95 percent predictive
interval coverage, mean predictive standard deviation, and Pearson/Spearman
correlations between predictive std and absolute error. Free-rollout validation
uses real block-start lag windows and replays real NF action sequences without
artificial simulator noise.

`mlp_baseline_audit.py` checks whether the MLP baseline functions as intended. A
low-entropy or boundary-seeking action distribution is not automatically treated
as broken. MLP-TS passed the historical functional-adequacy gate but was
excluded from the final reported controller comparison. Its audit is retained
as provenance and is not a missing final baseline.

`adaptation_ablation.py` distinguishes cross-subject transfer, test-time
personalization, and representation-specific adaptation by comparing frozen and
online copies of the same trained controller. The available full local output
reproduces the manuscript-reported mean-laterality, slope, and
downward-volatility outcomes. It predates final-laterality fields, but final
laterality was not reported in the manuscript adaptation table.

## Limitations And Unresolved Issues

- The saved GP simulators are accepted as final artifacts; V2 validates but does
  not retrain them.
- The GP simulator is a proof-of-concept model of action-dependent dynamics, not
  a clinical digital twin.
- Simulated held-out online updates are useful for adaptation analysis but are
  not equivalent to a prospective human study.
- MLP-TS was audited but is outside the final reported comparison.
- Existing local defaults are intentionally preserved, while active commands
  accept CLI path overrides.

## Code-To-Paper Consistency Checklist

- Use "subject," not "patient," in new prose, comments, and outputs unless
  directly quoting old file names.
- Describe transitions as "temporally ordered transitions," not "causal
  transitions."
- Describe the controller as a myopic contextual-bandit controller embedded in
  an action-dependent dynamical simulation.
- State that GP simulators use the researcher-confirmed chronological 90/10
  split.
- State that fold support statistics exclude the held-out subject.
- State whether evaluation uses online or frozen updates.
- State whether mirror is bounded or native.
- State whether simulator noise is enabled.
- Report subject-level aggregation over 10 subjects after averaging seeds within
  subject.
