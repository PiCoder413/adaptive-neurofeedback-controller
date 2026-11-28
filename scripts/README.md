# Utility Scripts

Run these modules from the repository root with `python -m scripts.<name>`.
The [V3 runbook](../docs/FINAL_RERUN_RUNBOOK.md) shows the full commands.

| Script | Role |
| --- | --- |
| `print_final_rerun_commands` | Print the PowerShell commands |
| `verify_bundled_inputs` | Verify the bundled score files, vectors, and models |
| `preflight_final_rerun` | Check run inputs, configuration, Git state, and dependencies |
| `compare_quick_repro` | Compare two quick runs |
| `audit_final_rerun_v3` | Check saved traces, paired schedules, and metrics |
| `finalize_v3_manifest` | List final output files and their SHA-256 hashes |
| `package_reproducibility_v3` | Build the compact results package |
| `get_vectors_lagged` | Regenerate features and targets from XP1 scores |
| `linear_trace_audit`, `mlp_baseline_audit` | Run the supporting controller audits |
| `results_explorer` | Browse local results in an optional web UI |
