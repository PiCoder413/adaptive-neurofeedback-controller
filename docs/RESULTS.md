# Result Status

All numerical tables in this document are previous V2 or supporting-audit
evidence. Final-rerun-v3 outputs are written to new versioned directories.
Existing V2 outputs are preserved unchanged for provenance and comparison. No
final-rerun-v3 empirical result exists yet.

## Reported Controller Comparison

The final reported comparison contains RFF-TS, Linear-TS, bounded mirror
feedback, and Off/Soft/Hard support. Each learned-controller package covers 10
held-out subjects and seeds `42`, `0`, and `1`.

The repository's curated tables report subject-level mean-laterality
improvements relative to matched mirror trajectories:

| Method | Off | Soft | Hard |
| --- | ---: | ---: | ---: |
| RFF-TS | 0.16198 | 0.13757 | 0.01727 |
| Linear-TS | 0.13080 | 0.13080 | 0.10786 |

These values are simulation-based algorithmic comparisons. Confidence intervals
and the unresolved manuscript mismatch are documented in
`RESULTS_PROVENANCE.md`.

## Simulator Validation

`reproducibility/simulator_validation/` is authoritative. Each subject has 704
chronological training rows and 79 held-out rows. The corrected recursive
rollout starts at row 704 and uses all 79 held-out transitions.

Aggregate recursive-rollout metrics are:

| Metric | Value |
| --- | ---: |
| MAE | 0.27126 |
| RMSE | 0.32349 |
| Trajectory correlation | 0.09153 |
| Absolute bias | 0.15698 |
| Predicted trajectory SD | 0.07964 |
| True trajectory SD | 0.25846 |

The saved GP's aggregate one-step MAE is 0.06414, substantially below recursive
rollout MAE. One-step fit therefore should not be described as equivalent to
long-horizon trajectory fidelity.

## Linear-TS Mechanism Audit

For fixed context `c`, the implemented Linear-TS score is:

```text
q(c, a) = constant(c) + beta_a * a
```

Over a fixed ordered action grid, positive `beta_a` selects the upper endpoint
and negative `beta_a` selects the lower endpoint. An exact tie is resolved by
`numpy.argmax` at the first grid value. Posterior updates can therefore change
the coefficient without changing the selected endpoint.

The targeted `xp101`, seed `42` trace verified:

- Off and Soft update rewards first diverged at step 0.
- Their posterior states first diverged at step 0.
- Frozen and online posterior states first diverged at step 0.
- Soft penalties and online updates reached Linear-TS.
- Selected actions and trajectories remained identical for all 790 steps.

This is an implementation and mechanism audit for one representative fold and
seed. It supports the observed group-level behavior but does not prove that
every possible Linear-TS trajectory must be identical.

## Adaptation

The adaptation package contains 10 subjects, both methods, seeds `42/0/1`, Soft
support, and frozen/online comparisons. Direct recomputation from detailed
frozen and online columns exactly reproduces the subject and summary results for
all manuscript-reported outcomes:

| Method | Outcome | Online-minus-frozen mean | 95% bootstrap CI |
| --- | --- | ---: | ---: |
| RFF-TS | Mean laterality | 0.00613649 | [0.00031469, 0.01328353] |
| RFF-TS | Slope | -0.00137978 | [-0.00603502, 0.00193574] |
| RFF-TS | Downward volatility | -0.44992823 | [-1.43714214, 0.08075560] |
| Linear-TS | All three outcomes | 0 | [0, 0] |

`reproducibility/adaptation/` is complete with caveat for those reported
outcomes. Final laterality is absent, but it was not reported in the manuscript
adaptation table. The original local source remains preserved under
`results/requires_rerun/` because it is incomplete for that unreported terminal
metric.

## MLP Status

MLP-TS completed a functional-adequacy audit. The historical audit output uses
the decision label `PASS_MAIN`, meaning its predefined implementation checks
passed at that time. The method was subsequently excluded from the final
reported controller comparison. Its audit is retained for provenance and
should not be interpreted as a missing final baseline.

## Local Folder Classes

- `results/main/`: completed primary local evidence.
- `results/requires_rerun/`: historical source packages with known omissions.
- `results/smoke/`: wiring and runtime checks only.
- `results/deprecated/`: superseded historical outputs.
- `results/provenance_checks/`: regenerated diagnostics that do not overwrite
  source packages.

The deprecated `simulator_validation_v2_final` used only 72 rollout steps. The
deprecated `final_experiment_20260528_135138` includes an earlier MLP-inclusive
comparison and is not the V2 result source.

Future v3 packages are reserved below `results/final_rerun_v3/`. Their rounded
frozen configuration and corrected block-aware metric do not alter the
historical values above.
