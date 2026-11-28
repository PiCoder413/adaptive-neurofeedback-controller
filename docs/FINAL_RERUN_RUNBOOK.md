# Final Rerun V3 Runbook

Run from PowerShell in the repository. Set `$Repo` to the clone location, then
run the numbered stages sequentially. Do not use an existing output package for
a new run. The simulator and vector inputs are included in the repository.

Final-rerun-v3 outputs are written to new versioned directories. Existing V2
outputs are preserved unchanged for provenance and comparison.

## 1. Variables And Git State

```powershell
$Repo = "C:\PATH\TO\adaptive-neurofeedback-controller"
Set-Location $Repo
$Python = ".\.venv\Scripts\python.exe"
$SimulatorDir = (Resolve-Path ".\artifacts\gp_patient_simulators_full").Path
$VectorDir = (Resolve-Path ".\artifacts\task_feature_vectors_lagged_FIXED").Path
$Config = ".\configs\final_rerun_v3.json"
$OutputRoot = ".\results\final_rerun_v3"
New-Item -ItemType Directory -Force "$OutputRoot\logs" | Out-Null

git branch --show-current
git rev-parse HEAD
git status --short
```

Expected: branch `main`, the reviewed release commit, and
an empty status. Full commands fail on a dirty worktree unless `--allow-dirty`
is explicitly supplied.

## 2. Environment And Dependencies

```powershell
py -3.12 -m venv .venv
& $Python -m pip install --upgrade pip
& $Python -m pip install -r requirements.txt
```

Expected: an active repository-local Python environment with pinned
scikit-learn and the listed runtime dependencies.

## 3. Compile And Tests

```powershell
& $Python -m scripts.verify_bundled_inputs 2>&1 |
  Tee-Object "$OutputRoot\logs\00_verify_bundled_inputs.log"
& $Python -m compileall . 2>&1 |
  Tee-Object "$OutputRoot\logs\01_compileall.log"
& $Python -m tests.test_experiment_v2 2>&1 |
  Tee-Object "$OutputRoot\logs\02_test_experiment_v2.log"
& $Python -m tests.test_baselines 2>&1 |
  Tee-Object "$OutputRoot\logs\03_test_baselines.log"
& $Python -m tests.test_final_rerun_v3 2>&1 |
  Tee-Object "$OutputRoot\logs\04_test_final_rerun_v3.log"
```

Expected: compile success, existing V2/baseline tests passing, and all targeted
v3 metric/config/provenance tests passing.

## 4. Full Preflight

```powershell
& $Python -m scripts.preflight_final_rerun `
  --config $Config `
  --simulator-dir $SimulatorDir `
  --training-vector-dir $VectorDir `
  --output "$OutputRoot\logs\preflight_full.json" 2>&1 |
  Tee-Object "$OutputRoot\logs\05_preflight.log"
```

Expected: all 10 exact subject IDs, all input files, 783 audited finite
transitions per subject, simulator fields/dimensions, frozen config hash,
package versions, source hashes, Git commit, and clean status recorded.
Preflight is not resumable; choose a new report path if it must be repeated.

## 5. Quick Reproducibility A And B

Run sequentially:

```powershell
& $Python -m neurofeedback.final_rerun_v3 `
  --config $Config `
  --quick `
  --methods rff_ts linear_ts `
  --support-modes off soft hard `
  --simulator-dir $SimulatorDir `
  --training-vector-dir $VectorDir `
  --results-dir "$OutputRoot\quick_repro_a" 2>&1 |
  Tee-Object "$OutputRoot\logs\06_quick_a.log"

& $Python -m neurofeedback.final_rerun_v3 `
  --config $Config `
  --quick `
  --methods rff_ts linear_ts `
  --support-modes off soft hard `
  --simulator-dir $SimulatorDir `
  --training-vector-dir $VectorDir `
  --results-dir "$OutputRoot\quick_repro_b" 2>&1 |
  Tee-Object "$OutputRoot\logs\07_quick_b.log"

& $Python -m scripts.compare_quick_repro `
  --run-a "$OutputRoot\quick_repro_a" `
  --run-b "$OutputRoot\quick_repro_b" `
  --output "$OutputRoot\logs\quick_repro_comparison.json" 2>&1 |
  Tee-Object "$OutputRoot\logs\08_compare_quick.log"
```

Expected: two independent two-subject/one-seed packages, each with manifests,
detailed rows, traces, checkpoints, and completion markers; then a passing
normalized reproducibility comparison. Interrupted quick runs are resumable by
rerunning the same command with `--resume`.

## 6. Full Controller Runs

Run RFF-TS and Linear-TS sequentially. These are the longest commands.

```powershell
& $Python -m neurofeedback.final_rerun_v3 `
  --config $Config `
  --methods rff_ts `
  --support-modes off soft hard `
  --simulator-dir $SimulatorDir `
  --training-vector-dir $VectorDir `
  --results-dir "$OutputRoot\rff_ts" 2>&1 |
  Tee-Object "$OutputRoot\logs\09_rff_full.log"

& $Python -m neurofeedback.final_rerun_v3 `
  --config $Config `
  --methods linear_ts `
  --support-modes off soft hard `
  --simulator-dir $SimulatorDir `
  --training-vector-dir $VectorDir `
  --results-dir "$OutputRoot\linear_ts" 2>&1 |
  Tee-Object "$OutputRoot\logs\10_linear_full.log"
```

Expected per package: 10 subjects, three seeds, three support modes, bounded
mirror rows, 790-row traces per combination, manifests, environment schedules,
diagnostics, checkpoints, and `RUN_COMPLETE.json`. Both commands are safely
resumable with `--resume` only when all manifest/config/Git/source checks match.

## 7. Adaptation

```powershell
& $Python -m neurofeedback.adaptation_rerun_v3 `
  --config $Config `
  --simulator-dir $SimulatorDir `
  --training-vector-dir $VectorDir `
  --results-dir "$OutputRoot\adaptation" 2>&1 |
  Tee-Object "$OutputRoot\logs\11_adaptation.log"
```

Expected: paired Soft frozen/online evaluations for both methods, all subjects,
and all seeds, with traces, compact posterior snapshots, adaptation effects,
manifest, checkpoints, and completion marker. This may take a long time and is
safely resumable with `--resume` under the matching-manifest rules.

## 8. Simulator Validation

```powershell
& $Python -m neurofeedback.validate_simulators `
  --config $Config `
  --simulator-dir $SimulatorDir `
  --training-vector-dir $VectorDir `
  --output-dir "$OutputRoot\simulator_validation" 2>&1 |
  Tee-Object "$OutputRoot\logs\12_simulator_validation.log"
```

Expected: persistence, Linear AR, matched validation-only GP without/with
action, saved-GP one-step metrics, and 79-transition recursive rollout metrics,
plus figures and manifest. Saved GP models are not retrained. The validator is
subject-checkpointed and resumable with `--resume`.

## 9. Aggregation And Subject Influence

```powershell
& $Python -m neurofeedback.aggregate_results_v3 `
  --config $Config `
  --input-csv `
    "$OutputRoot\rff_ts\detailed_results.csv" `
    "$OutputRoot\linear_ts\detailed_results.csv" `
  --trace-csv `
    "$OutputRoot\rff_ts\evaluation_traces.csv" `
    "$OutputRoot\linear_ts\evaluation_traces.csv" `
  --output-dir "$OutputRoot\aggregation\controllers" 2>&1 |
  Tee-Object "$OutputRoot\logs\13_aggregate_controllers.log"

& $Python -m neurofeedback.aggregate_results_v3 `
  --config $Config `
  --input-csv "$OutputRoot\adaptation\adaptation_detailed_results.csv" `
  --trace-csv "$OutputRoot\adaptation\evaluation_traces.csv" `
  --output-dir "$OutputRoot\aggregation\adaptation" 2>&1 |
  Tee-Object "$OutputRoot\logs\14_aggregate_adaptation.log"

Import-Csv "$OutputRoot\aggregation\controllers\subject_influence_summary.csv" |
  Format-Table -AutoSize |
  Out-String |
  Tee-Object "$OutputRoot\logs\15_subject_influence.txt"
```

Expected: subject-level and group summaries, bootstrap intervals, medians,
positive proportions, complete leave-one-subject-out rows, influence summaries,
source CSV/trace hashes, and aggregation completion markers. Aggregation is not
append-resumable; use a new empty output subdirectory after an interrupted or
incompatible attempt.

## 10. Consistency And Provenance Audit

```powershell
& $Python -m scripts.audit_final_rerun_v3 `
  --config $Config `
  --rff-dir "$OutputRoot\rff_ts" `
  --linear-dir "$OutputRoot\linear_ts" `
  --output-dir "$OutputRoot\audits\consistency" 2>&1 |
  Tee-Object "$OutputRoot\logs\16_consistency_audit.log"
```

Expected: PASS for exact combinations and counts, no duplicates, matching
config/source hashes, paired environments, mirror equality across separately
run method packages, trace metric recomputation, block-reset exclusion, and
legacy/new metric separation. The audit requires a new empty output directory.

## 11. Final Manifest And Compact Package

```powershell
& $Python -m scripts.finalize_v3_manifest `
  --config $Config `
  --output-root $OutputRoot `
  --output "$OutputRoot\final_artifact_manifest.json" 2>&1 |
  Tee-Object "$OutputRoot\logs\17_artifact_manifest.log"

& $Python -m scripts.package_reproducibility_v3 `
  --config $Config `
  --output-root $OutputRoot `
  --package-dir "$OutputRoot\reproducibility_package" 2>&1 |
  Tee-Object "$OutputRoot\logs\18_package.log"
```

Expected: a SHA-256 inventory of every produced file and a compact package of
reviewed detailed/summary/manifest/audit evidence. Large evaluation traces stay
in their source packages and are identified by source manifests. Neither
command overwrites an existing artifact.

## 12. Final Status And File Locations

```powershell
git status --short
Get-ChildItem $OutputRoot -Recurse -File |
  Select-Object FullName, Length
```

Generated results are ignored by Git, so status should remain clean. The file
listing displays every produced path.

## Resume Form

For an interrupted controller, adaptation, or simulator-validation command,
rerun the identical command with `--resume`. Do not add `--resume` to a
completed run. If the runner reports a config, Git, source-hash, or completed
package mismatch, choose a new empty v3 output directory; never edit or delete
the prior package to force a resume.

The same ordered commands can be printed with:

```powershell
& $Python -m scripts.print_final_rerun_commands
```
