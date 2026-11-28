"""Print the ordered PowerShell command sequence for final-rerun-v3."""

from pathlib import Path


def commands(repo):
    return [
        f'$Repo = "{repo}"',
        'Set-Location $Repo',
        '$Python = ".\\.venv\\Scripts\\python.exe"',
        '$SimulatorDir = (Resolve-Path ".\\artifacts\\gp_patient_simulators_full").Path',
        '$VectorDir = (Resolve-Path ".\\artifacts\\task_feature_vectors_lagged_FIXED").Path',
        '$Config = ".\\configs\\final_rerun_v3.json"',
        '$OutputRoot = ".\\results\\final_rerun_v3"',
        'New-Item -ItemType Directory -Force "$OutputRoot\\logs" | Out-Null',
        'git branch --show-current',
        'git rev-parse HEAD',
        'git status --short',
        'py -3.12 -m venv .venv',
        '& $Python -m pip install --upgrade pip',
        '& $Python -m pip install -r requirements.txt',
        '& $Python -m scripts.verify_bundled_inputs 2>&1 | Tee-Object "$OutputRoot\\logs\\00_verify_bundled_inputs.log"',
        '& $Python -m compileall . 2>&1 | Tee-Object "$OutputRoot\\logs\\01_compileall.log"',
        '& $Python -m tests.test_experiment_v2 2>&1 | Tee-Object "$OutputRoot\\logs\\02_test_experiment_v2.log"',
        '& $Python -m tests.test_baselines 2>&1 | Tee-Object "$OutputRoot\\logs\\03_test_baselines.log"',
        '& $Python -m tests.test_final_rerun_v3 2>&1 | Tee-Object "$OutputRoot\\logs\\04_test_final_rerun_v3.log"',
        '& $Python -m scripts.preflight_final_rerun --config $Config --simulator-dir $SimulatorDir --training-vector-dir $VectorDir --output "$OutputRoot\\logs\\preflight_full.json" 2>&1 | Tee-Object "$OutputRoot\\logs\\05_preflight.log"',
        '& $Python -m neurofeedback.final_rerun_v3 --config $Config --quick --methods rff_ts linear_ts --support-modes off soft hard --simulator-dir $SimulatorDir --training-vector-dir $VectorDir --results-dir "$OutputRoot\\quick_repro_a" 2>&1 | Tee-Object "$OutputRoot\\logs\\06_quick_a.log"',
        '& $Python -m neurofeedback.final_rerun_v3 --config $Config --quick --methods rff_ts linear_ts --support-modes off soft hard --simulator-dir $SimulatorDir --training-vector-dir $VectorDir --results-dir "$OutputRoot\\quick_repro_b" 2>&1 | Tee-Object "$OutputRoot\\logs\\07_quick_b.log"',
        '& $Python -m scripts.compare_quick_repro --run-a "$OutputRoot\\quick_repro_a" --run-b "$OutputRoot\\quick_repro_b" --output "$OutputRoot\\logs\\quick_repro_comparison.json" 2>&1 | Tee-Object "$OutputRoot\\logs\\08_compare_quick.log"',
        '& $Python -m neurofeedback.final_rerun_v3 --config $Config --methods rff_ts --support-modes off soft hard --simulator-dir $SimulatorDir --training-vector-dir $VectorDir --results-dir "$OutputRoot\\rff_ts" 2>&1 | Tee-Object "$OutputRoot\\logs\\09_rff_full.log"',
        '& $Python -m neurofeedback.final_rerun_v3 --config $Config --methods linear_ts --support-modes off soft hard --simulator-dir $SimulatorDir --training-vector-dir $VectorDir --results-dir "$OutputRoot\\linear_ts" 2>&1 | Tee-Object "$OutputRoot\\logs\\10_linear_full.log"',
        '& $Python -m neurofeedback.adaptation_rerun_v3 --config $Config --simulator-dir $SimulatorDir --training-vector-dir $VectorDir --results-dir "$OutputRoot\\adaptation" 2>&1 | Tee-Object "$OutputRoot\\logs\\11_adaptation.log"',
        '& $Python -m neurofeedback.validate_simulators --config $Config --simulator-dir $SimulatorDir --training-vector-dir $VectorDir --output-dir "$OutputRoot\\simulator_validation" 2>&1 | Tee-Object "$OutputRoot\\logs\\12_simulator_validation.log"',
        '& $Python -m neurofeedback.aggregate_results_v3 --config $Config --input-csv "$OutputRoot\\rff_ts\\detailed_results.csv" "$OutputRoot\\linear_ts\\detailed_results.csv" --trace-csv "$OutputRoot\\rff_ts\\evaluation_traces.csv" "$OutputRoot\\linear_ts\\evaluation_traces.csv" --output-dir "$OutputRoot\\aggregation\\controllers" 2>&1 | Tee-Object "$OutputRoot\\logs\\13_aggregate_controllers.log"',
        '& $Python -m neurofeedback.aggregate_results_v3 --config $Config --input-csv "$OutputRoot\\adaptation\\adaptation_detailed_results.csv" --trace-csv "$OutputRoot\\adaptation\\evaluation_traces.csv" --output-dir "$OutputRoot\\aggregation\\adaptation" 2>&1 | Tee-Object "$OutputRoot\\logs\\14_aggregate_adaptation.log"',
        'Import-Csv "$OutputRoot\\aggregation\\controllers\\subject_influence_summary.csv" | Format-Table -AutoSize | Out-String | Tee-Object "$OutputRoot\\logs\\15_subject_influence.txt"',
        '& $Python -m scripts.audit_final_rerun_v3 --config $Config --rff-dir "$OutputRoot\\rff_ts" --linear-dir "$OutputRoot\\linear_ts" --output-dir "$OutputRoot\\audits\\consistency" 2>&1 | Tee-Object "$OutputRoot\\logs\\16_consistency_audit.log"',
        '& $Python -m scripts.finalize_v3_manifest --config $Config --output-root $OutputRoot --output "$OutputRoot\\final_artifact_manifest.json" 2>&1 | Tee-Object "$OutputRoot\\logs\\17_artifact_manifest.log"',
        '& $Python -m scripts.package_reproducibility_v3 --config $Config --output-root $OutputRoot --package-dir "$OutputRoot\\reproducibility_package" 2>&1 | Tee-Object "$OutputRoot\\logs\\18_package.log"',
        'git status --short',
        'Get-ChildItem $OutputRoot -Recurse -File | Select-Object FullName, Length',
    ]


def main():
    repo = Path(__file__).resolve().parents[1]
    print("\n".join(commands(repo)))


if __name__ == "__main__":
    main()
