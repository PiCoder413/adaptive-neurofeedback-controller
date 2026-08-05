# Historical Results Map

Baseline recorded before final-rerun-v3 implementation:

- Source branch: `codex/mentor-release-cleanup`
- Source commit: `05b790d18e2630570ffa173bc3198dd78648c6a3`
- Source worktree: clean
- Recorded date: 2026-07-26

Final-rerun-v3 outputs are written to new versioned directories. Existing V2
outputs are preserved unchanged for provenance and comparison.

## Package Map

| Package | Path | Role | Status | Source commit | Important configuration | Superseded for final reporting | Valid for unaffected metrics |
|---|---|---|---|---|---|---|---|
| Previous RFF-TS | `results/main/final_rff_v2/` and `reproducibility/controllers/rff_ts/` | Previous final controller package and compact evidence | current-before-v3 | Run commit not recorded; curated at `05b790d` | RFF-TS, Off/Soft/Hard, online, bounded mirror, seeds 42/0/1, precise V2 parameters below | Yes, after v3 completes | Yes: mean laterality, slope, final laterality, support/OOD diagnostics, and historical comparisons |
| Previous Linear-TS | `results/main/final_linear_v2/` and `reproducibility/controllers/linear_ts/` | Previous final linear ablation and compact evidence | current-before-v3 | Run commit not recorded; curated at `05b790d` | Linear-TS, Off/Soft/Hard, online, bounded mirror, seeds 42/0/1, precise V2 parameters below | Yes, after v3 completes | Yes: mean laterality, slope, final laterality, support/OOD diagnostics, and historical comparisons |
| Previous adaptation | `results/requires_rerun/adaptation_ablation_v2/` and `reproducibility/adaptation/` | Frozen/online Soft adaptation evidence | historical | Run commit not recorded; curated at `05b790d` | RFF-TS and Linear-TS, 10 subjects, seeds 42/0/1; final laterality absent | Yes, after v3 adaptation completes | Yes for manuscript-reported mean laterality, slope, and legacy downward volatility |
| Previous simulator validation | `results/main/simulator_validation_v2_2/` and `reproducibility/simulator_validation/` | Corrected 704/79 simulator validation | supporting audit | Run commit not recorded; curated at `693adc5` or earlier | Persistence, Linear AR, matched GP without/with action, saved GP; 79-step rollout | No | Yes; controller LOOCV changes do not alter this validation |
| Previous Linear trace audit | `results/main/linear_trace_audit_v1/` and `reproducibility/audits/linear_trace/` | Off/Soft and frozen/online behavior audit | supporting audit | Run commit not recorded; curated at `693adc5` or earlier | Subject xp101, seed 42, Linear-TS | No | Yes |
| Previous MLP audit | `results/main/mlp_baseline_audit_full/` and `reproducibility/audits/mlp/` | Functional audit for the excluded MLP baseline | supporting audit | Run commit not recorded; curated at `693adc5` or earlier | Audited MLP-TS; not part of the final controller comparison | No | Yes as an audit only |
| Manuscript-era tables | `reproducibility/historical_results/pre_v2_tables/` | Preserved manuscript-era tables | historical | Unknown | Manuscript-era confidence intervals; generation configuration is incomplete | No | Yes as historical manuscript evidence |

No directory in this table is moved, rewritten, or deleted by final-rerun-v3.

## Baseline Directory Inventory

The following directories existed at source commit `05b790d` before v3 code
changes:

```text
results/deprecated/
results/deprecated/final_experiment_20260528_135138/
results/deprecated/final_experiment_20260528_135138/pre_mirror_diagnostic_patch_20260627_234805/
results/deprecated/simulator_validation_v2_final/
results/deprecated/simulator_validation_v2_final/.matplotlib/
results/main/
results/main/final_linear_v2/
results/main/final_rff_v2/
results/main/linear_trace_audit_v1/
results/main/mlp_baseline_audit_full/
results/main/simulator_validation_v2_2/
results/main/simulator_validation_v2_2/.matplotlib/
results/main/simulator_validation_v2_2/figures/
results/main/simulator_validation_v2_2/figures/per_subject/
results/provenance_checks/
results/provenance_checks/linear_current_default/
results/provenance_checks/rff_current_default/
results/requires_rerun/
results/requires_rerun/adaptation_ablation_v2/
results/smoke/
results/smoke/adaptation_ablation_quick_20260711_01/
results/smoke/final_experiment_v2_quick_20260711_01/
results/smoke/mlp_baseline_audit_quick_20260711_01/
results/smoke/quick_validation/
results/smoke/quick_with_mlp/
results/smoke/quick_with_mlp_sklearn170/
results/smoke/simulator_validation_quick_v2/
results/smoke/simulator_validation_quick_v2/figures/
results/smoke/simulator_validation_quick_v2_20260711_01/
results/smoke/simulator_validation_quick_v2_20260711_01/.matplotlib/
results/smoke/simulator_validation_quick_v2_20260711_01/figures/
results/smoke/simulator_validation_quick_v2_20260711_01/figures/per_subject/
results/smoke/simulator_validation_quick_v2_20260711_patch2/
results/smoke/simulator_validation_quick_v2_20260711_patch2/.matplotlib/
results/smoke/simulator_validation_quick_v2_20260711_patch2/figures/
results/smoke/simulator_validation_quick_v2_20260711_patch2/figures/per_subject/
reproducibility/adaptation/
reproducibility/audits/
reproducibility/audits/linear_trace/
reproducibility/audits/mlp/
reproducibility/controllers/
reproducibility/controllers/linear_ts/
reproducibility/controllers/rff_ts/
reproducibility/historical_results/
reproducibility/historical_results/pre_v2_tables/
reproducibility/simulator_validation/
```

## Baseline Hashes

SHA-256 hashes at source commit `05b790d`:

| Artifact | SHA-256 |
|---|---|
| `reproducibility/controllers/rff_ts/detailed_results.csv` | `D1BC961056023E8BDE3609B0F8EA8F7885308F302EABC5E64DF0896E512C59C3` |
| `reproducibility/controllers/linear_ts/detailed_results.csv` | `489E206A1D2629A048D7A23199BFD4957042ED8829F6AF91827B9B506431285F` |
| `reproducibility/controllers/rff_ts/manifest.json` | `B2ADB9E9DC64174F2B477490A2C57AADD41107295760833B9B1DC40DEB321374` |
| `reproducibility/controllers/linear_ts/manifest.json` | `A03026EFE2724A36632E2B37994199E1C23E9D9167B3B96FF6EC9EC0D4E8AF1E` |
| `reproducibility/controllers/rff_ts/aggregation_manifest.json` | `957DDA38D493356F0EA90C85191C0FC7AADCF82060561BC04FB8B3E2055262D0` |
| `reproducibility/controllers/linear_ts/aggregation_manifest.json` | `B65DF19F14ADC66FC90C687EC278D28D3D6E9F268D560FCCC9C4080A3CCAC70D` |
| `reproducibility/adaptation/manifest.json` | `C2E2C98DCCDB066A3453835251476023D8F6260963758BC148A25E2A91883161` |
| `reproducibility/simulator_validation/manifest.json` | `378C94AA74D49548F4F3E703F7E6DBD1F50B3484951ED8E3F82B3157B734EC25` |
| `reproducibility/audits/linear_trace/manifest.json` | `0852F6C30784DFD9D2023C416BBB4B6C85778CB970911E11C9DC4784FCB7FBB8` |
| `reproducibility/controllers/rff_ts/paper_tables.csv` | `FEEC2CC6895D42A7B80D7D607FEF2F8F57D68CAF41C5C6F6F76EB7AEA8030393` |
| `reproducibility/controllers/linear_ts/paper_tables.csv` | `3774264371C8052AEBFAF63A3474466FE8DEC738958CA95B4A5876667A82F906` |

The local raw controller CSV hashes remain recorded in the corresponding
`reproducibility/controllers/*/README.md` files. Their content is semantically
identical to the curated CSVs after line-ending normalization.

## Manuscript-Era Confidence Intervals

These approximate manuscript intervals are historical evidence and are not
changed during implementation:

| Condition | Manuscript approximate CI | Reproducible V2 repository CI |
|---|---:|---:|
| RFF Off mean laterality | `[0.027, 0.314]` | `[0.025816, 0.315052]` |
| RFF Soft mean laterality | `[0.022, 0.270]` | `[0.020160, 0.272755]` |
| Linear Off mean laterality | `[-0.010, 0.293]` | `[-0.010640, 0.285348]` |
| Linear Soft mean laterality | `[-0.010, 0.293]` | `[-0.010640, 0.285348]` |

The manuscript-side generation configuration is unresolved. Final-rerun-v3
does not silently select either interval set as a replacement.

## Previous Configuration

The previous final experiment used preliminary tuned hyperparameters:

```text
N_RFF_FEATURES = 100
BANDIT_KERNEL = rational_quadratic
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

Aggregation averaged seeds within subject and condition, used subject means as
the bootstrap unit, drew 10,000 bootstrap samples with seed `20260731`, and used
NumPy's linear 2.5/97.5 percentile method. The manuscript-era confidence
intervals and the reproducible repository intervals differ as documented in
`docs/historical/RESULTS_PROVENANCE_LEDGER.md`; neither set is replaced during
implementation.

## Historical Stability Definition

The previous configuration flattened the ten independently initialized
79-value blocks into one trajectory, applied `np.diff`, and summed negative
differences:

```text
legacy_flattened_downward_volatility =
    sum(diff(flattened_trajectory)[diff(flattened_trajectory) < 0])
```

This is a signed, nonpositive quantity. It includes nine artificial differences
between the last generated value of one block and the first generated value of
the next independently reset block, and it omits the first real transition from
each initial block state. Historical columns and values retain that definition.
