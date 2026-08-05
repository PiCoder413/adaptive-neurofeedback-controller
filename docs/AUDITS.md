# Audit Index

Audits support the release but are separate from the final controller comparison.

| Audit | Scope | Evidence |
| --- | --- | --- |
| V3 consistency | Expected combinations, trace recomputation, paired schedules, mirror equality, and metric schemas | `reproducibility/final_rerun_v3/audits/consistency/` |
| Simulator validation | Matched GP action ablation and reset-aware 79-transition recursive rollout | `reproducibility/final_rerun_v3/simulator_validation_reset_aware_v2/` |
| Linear trace | Off versus Soft rewards and frozen versus online posterior behavior for `xp101`, seed `42` | `reproducibility/audits/linear_trace/` |
| MLP functional audit | Functional-adequacy checks for the excluded MLP baseline | `reproducibility/audits/mlp/` |

The MLP audit is retained because MLP was evaluated during development. MLP is
not included in the final V3 controller comparison. The Linear trace is a
targeted mechanism audit, not an all-subject result.
