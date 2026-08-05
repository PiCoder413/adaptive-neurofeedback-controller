# Utility Scripts

These scripts support the V3 workflow; they are not experiment methods.

| Script | Role |
| --- | --- |
| `preflight_final_rerun.py` | Validate external inputs, configuration, versions, Git state, and hashes before a run |
| `verify_bundled_inputs.py` | Verify the included OpenNeuro score files and frozen V3 artifacts against their manifests |
| `print_final_rerun_commands.py` | Print the ordered PowerShell runbook commands |
| `compare_quick_repro.py` | Compare two quick reproducibility attempts |
| `audit_final_rerun_v3.py` | Check combinations, traces, paired schedules, metrics, and provenance |
| `finalize_v3_manifest.py` | Create the final SHA-256 artifact inventory |
| `package_reproducibility_v3.py` | Build the compact V3 evidence package |

Unit and smoke checks remain in the root `test_*.py` files because they import
the root research modules directly.

The final runbook uses the checked-in inputs under `data/` and `artifacts/`;
machine-specific simulator and vector paths are no longer required.
