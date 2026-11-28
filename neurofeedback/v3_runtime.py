"""Configuration, provenance, preflight, and output guards for final-rerun-v3."""

import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


EXPERIMENT_VERSION = "final-rerun-v3"
METRIC_SCHEMA_VERSION = "block-aware-downward-variation-v1"
EXPECTED_CONFIG_SHA256 = "bfa42e43cb3553503b564a65bbc6e2e6c0b153f549b0c2bd358447c79908ba96"
DEFAULT_CONFIG_PATH = Path("configs/final_rerun_v3.json")
V3_RESULTS_ROOT = Path("results/final_rerun_v3")
HISTORICAL_RESULT_ROOTS = (
    Path("results/main"),
    Path("results/requires_rerun"),
    Path("results/deprecated"),
    Path("reproducibility/controllers"),
    Path("reproducibility/adaptation"),
    Path("reproducibility/simulator_validation"),
)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path=DEFAULT_CONFIG_PATH, require_frozen_hash=True):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"configuration not found: {path}")
    config_hash = sha256_file(path)
    if require_frozen_hash and config_hash != EXPECTED_CONFIG_SHA256:
        raise ValueError(
            "final-rerun-v3 configuration hash mismatch: "
            f"expected {EXPECTED_CONFIG_SHA256}, found {config_hash}"
        )
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("experiment_version") != EXPERIMENT_VERSION:
        raise ValueError(f"experiment_version must be {EXPERIMENT_VERSION}")
    if config.get("metric_schema_version") != METRIC_SCHEMA_VERSION:
        raise ValueError(f"metric_schema_version must be {METRIC_SCHEMA_VERSION}")
    if config.get("methods") != ["rff_ts", "linear_ts"]:
        raise ValueError("final-rerun-v3 methods must be rff_ts and linear_ts")
    if float(config["support"]["lambda_action_change"]) != 0.0:
        raise ValueError("lambda_action_change is frozen at 0.0")
    return config, config_hash


def _git(*args):
    result = subprocess.run(
        ["git", *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def git_state():
    try:
        branch = _git("rev-parse", "--abbrev-ref", "HEAD")
        commit = _git("rev-parse", "HEAD")
        status = _git("status", "--porcelain")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"unable to capture Git provenance: {exc}") from exc
    return {
        "source_branch": branch,
        "git_commit": commit,
        "dirty_worktree": bool(status),
        "git_status": status.splitlines(),
    }


def package_versions():
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "operating_system": platform.platform(),
    }
    for import_name, output_name in (
        ("scipy", "scipy"),
        ("sklearn", "scikit_learn"),
        ("joblib", "joblib"),
    ):
        try:
            module = __import__(import_name)
            versions[output_name] = module.__version__
        except (ImportError, AttributeError):
            versions[output_name] = None
    return versions


def source_paths(config, simulator_dir, vector_dir, subjects=None):
    subjects = subjects or config["subjects"]
    simulator_dir = Path(simulator_dir)
    vector_dir = Path(vector_dir)
    paths = {"simulators": {}, "vectors": {}, "targets": {}, "rest_seeds": {}}
    for subject in subjects:
        paths["simulators"][subject] = simulator_dir / (
            f"gp_simulator_{subject}_{config['simulator_kernel']}.joblib"
        )
        paths["vectors"][subject] = vector_dir / f"{subject}_X_vectors.npy"
        paths["targets"][subject] = vector_dir / f"{subject}_y_targets.npy"
        rest_path = vector_dir / f"{subject}_rest_seed_windows.npy"
        paths["rest_seeds"][subject] = (
            rest_path
            if rest_path.is_file()
            else vector_dir / f"{subject}_X_vectors.npy"
        )
    return paths


def hash_source_paths(paths):
    hashes = {}
    for category, category_paths in paths.items():
        hashes[category] = {
            subject: sha256_file(path)
            for subject, path in category_paths.items()
            if Path(path).is_file()
        }
    return hashes


def preflight_inputs(
    config,
    simulator_dir,
    vector_dir,
    subjects=None,
    require_clean=True,
    allow_dirty=False,
):
    import joblib

    subjects = list(subjects or config["subjects"])
    expected_subjects = list(config["subjects"])
    if subjects == expected_subjects:
        scope = "full"
    elif len(subjects) == 2 and subjects == expected_subjects[:2]:
        scope = "quick"
    else:
        raise ValueError("subjects must be the full frozen list or its first two quick subjects")

    git = git_state()
    if require_clean and git["dirty_worktree"] and not allow_dirty:
        raise ValueError("worktree is dirty; commit changes or pass --allow-dirty")

    paths = source_paths(config, simulator_dir, vector_dir, subjects)
    errors = []
    counts = {}
    simulator_fields = {}
    rest_seed_sources = {}
    for category, category_paths in paths.items():
        for subject, path in category_paths.items():
            if not path.is_file():
                errors.append(f"{subject}: missing {category} file {path}")

    for subject in subjects:
        x_path = paths["vectors"][subject]
        y_path = paths["targets"][subject]
        sim_path = paths["simulators"][subject]
        rest_path = paths["rest_seeds"][subject]
        if not all(path.is_file() for path in (x_path, y_path, sim_path, rest_path)):
            continue
        try:
            X = np.load(x_path)
            y = np.load(y_path)
            sim_data = joblib.load(sim_path)
        except Exception as exc:
            errors.append(f"{subject}: load failure: {exc}")
            continue
        if X.ndim != 2 or X.shape[1] != config["lag_depth"] + 1:
            errors.append(f"{subject}: expected X shape (*, 6), found {X.shape}")
        if y.ndim not in (1, 2) or y.reshape(-1).shape[0] != X.shape[0]:
            errors.append(f"{subject}: target rows do not match feature rows")
        finite_count = int(
            np.sum(np.isfinite(X).all(axis=1) & np.isfinite(y.reshape(-1)))
        )
        counts[subject] = finite_count
        if finite_count != int(config["expected_finite_transitions_per_subject"]):
            errors.append(
                f"{subject}: audited finite-transition count is {finite_count}, "
                f"expected {config['expected_finite_transitions_per_subject']}"
            )
        explicit_rest_path = (
            Path(vector_dir) / f"{subject}_rest_seed_windows.npy"
        )
        if explicit_rest_path.is_file():
            rest = np.load(explicit_rest_path)
            rest_seed_sources[subject] = "explicit_rest_seed_file"
        elif sim_data.get("rest_seed_windows") is not None:
            rest = np.asarray(sim_data["rest_seed_windows"])
            rest_seed_sources[subject] = "embedded_in_simulator"
        else:
            rest = X[:: int(config["block_steps"]), : int(config["lag_depth"])]
            rest_seed_sources[subject] = "derived_from_subject_X_vectors"
        if rest.ndim != 2 or rest.shape[1] != int(config["lag_depth"]):
            errors.append(f"{subject}: expected rest seeds with 5 columns, found {rest.shape}")
        elif len(rest) < int(config["n_blocks"]):
            errors.append(
                f"{subject}: only {len(rest)} valid-equivalent rest seeds are available"
            )
        required = ("gp", "X_scaler", "y_scaler")
        missing = [field for field in required if field not in sim_data]
        simulator_fields[subject] = sorted(sim_data.keys())
        if missing:
            errors.append(f"{subject}: simulator missing fields {missing}")
        elif hasattr(sim_data["gp"], "n_features_in_") and int(
            sim_data["gp"].n_features_in_
        ) != config["lag_depth"] + 1:
            errors.append(
                f"{subject}: simulator expects {sim_data['gp'].n_features_in_} features"
            )

    if errors:
        raise ValueError("preflight failed:\n  " + "\n  ".join(errors))

    return {
        "status": "passed",
        "scope": scope,
        "subjects": subjects,
        "finite_transition_counts": counts,
        "rest_seed_sources": rest_seed_sources,
        "simulator_fields": simulator_fields,
        "source_paths": {
            category: {subject: str(path) for subject, path in values.items()}
            for category, values in paths.items()
        },
        "source_hashes": hash_source_paths(paths),
        "git": git,
        "environment": package_versions(),
        "checked_at": utc_now(),
    }


def _is_relative_to(path, root):
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def validate_output_path(output_dir):
    repo = Path.cwd().resolve()
    output = Path(output_dir).resolve()
    allowed = (repo / V3_RESULTS_ROOT).resolve()
    if not _is_relative_to(output, allowed) or output == allowed:
        raise ValueError(f"v3 output must be a package below {V3_RESULTS_ROOT}")
    for historical in HISTORICAL_RESULT_ROOTS:
        if _is_relative_to(output, (repo / historical).resolve()):
            raise ValueError(f"refusing historical output location: {output}")
    return output


def prepare_output_dir(
    output_dir,
    config_path,
    config_hash,
    preflight,
    command,
    resume=False,
):
    output = validate_output_path(output_dir)
    manifest_path = output / "manifest.json"
    complete_path = output / "RUN_COMPLETE.json"
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise ValueError(
                f"output directory is nonempty: {output}; use --resume only for a matching run"
            )
        if complete_path.exists():
            raise ValueError("completed v3 packages cannot be resumed or overwritten")
        if not manifest_path.is_file():
            raise ValueError("nonempty resume directory has no manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checks = {
            "experiment_version": EXPERIMENT_VERSION,
            "metric_schema_version": METRIC_SCHEMA_VERSION,
            "config_sha256": config_hash,
            "git_commit": preflight["git"]["git_commit"],
            "source_hashes": preflight["source_hashes"],
        }
        for field, expected in checks.items():
            if manifest.get(field) != expected:
                raise ValueError(f"resume refused: manifest {field} does not match")
        previous_failures = manifest.get("failed_combinations", [])
        if previous_failures:
            manifest.setdefault("failure_events", []).extend(previous_failures)
        manifest["failed_combinations"] = []
        manifest.setdefault("resume_events", []).append(
            {"timestamp": utc_now(), "command": command}
        )
        manifest["status"] = "running"
        return output, manifest

    output.mkdir(parents=True, exist_ok=True)
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + config_hash[:12]
        + "-"
        + uuid.uuid4().hex[:8]
    )
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    manifest = {
        "experiment_version": EXPERIMENT_VERSION,
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "config_path": str(Path(config_path)),
        "config_sha256": config_hash,
        "run_id": run_id,
        "created_timestamp": utc_now(),
        "started_timestamp": utc_now(),
        "finished_timestamp": None,
        "status": "running",
        "source_branch": preflight["git"]["source_branch"],
        "git_commit": preflight["git"]["git_commit"],
        "dirty_worktree": preflight["git"]["dirty_worktree"],
        "environment": preflight["environment"],
        "source_hashes": preflight["source_hashes"],
        "source_paths": preflight["source_paths"],
        "rest_seed_sources": preflight["rest_seed_sources"],
        "finite_transition_counts": preflight["finite_transition_counts"],
        "controller_parameters": {
            key: config[key]
            for key in (
                "n_rff_features",
                "kernel",
                "lengthscale",
                "prior_variance",
                "observation_noise_variance",
                "train_exploration_scale",
                "evaluation_exploration_scale",
                "negative_change_reward_weight",
                "training_episodes_per_nonheldout_subject",
                "action_low",
                "action_high",
                "action_bins",
            )
        },
        "support_parameters": config["support"],
        "outcome_hierarchy": config["outcomes"],
        "outcome_definitions": {
            "mean_laterality": "arithmetic mean of all 790 generated held-out laterality values",
            "slope": "ordinary least-squares slope of the 10 generated block means against block indices 0 through 9",
            "final_laterality": "last generated laterality value of the tenth block",
            "downward_variation": (
                "sum over each real within-block transition of "
                "max(previous_laterality - next_laterality, 0), including "
                "each block's initial-state transition and excluding reset gaps"
            ),
            "mean_laterality_improvement": "controller mean laterality minus paired bounded-mirror mean laterality",
            "slope_improvement": "controller slope minus paired bounded-mirror slope",
            "final_laterality_improvement": "controller final laterality minus paired bounded-mirror final laterality",
            "downward_variation_improvement": "paired bounded-mirror downward variation minus controller downward variation",
        },
        "aggregation_configuration": {
            key: config[key]
            for key in (
                "bootstrap_resamples",
                "bootstrap_seed",
                "percentile_method",
                "bootstrap_unit",
                "seed_aggregation",
            )
        },
        "exact_command": command,
        "resume_events": [],
        "completed_combinations": [],
        "failed_combinations": [],
        "failure_events": [],
    }
    return output, manifest


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def finish_manifest(output_dir, manifest, completed, failed):
    manifest["completed_combinations"] = sorted(completed)
    manifest["failed_combinations"] = list(failed)
    manifest["finished_timestamp"] = utc_now()
    manifest["status"] = "complete" if not failed else "completed_with_failures"
    write_json(Path(output_dir) / "manifest.json", manifest)
    if not failed:
        write_json(
            Path(output_dir) / "RUN_COMPLETE.json",
            {
                "experiment_version": EXPERIMENT_VERSION,
                "metric_schema_version": METRIC_SCHEMA_VERSION,
                "config_sha256": manifest["config_sha256"],
                "git_commit": manifest["git_commit"],
                "run_id": manifest["run_id"],
                "completed_timestamp": manifest["finished_timestamp"],
            },
        )


def configure_experiment_module(exp, config):
    exp.SUBJECTS = list(config["subjects"])
    exp.SIM_KERNEL = config["simulator_kernel"]
    exp.N_BLOCKS = int(config["n_blocks"])
    exp.BLOCK_STEPS = int(config["block_steps"])
    exp.LAG_DEPTH = int(config["lag_depth"])
    exp.ACTION_LOW = float(config["action_low"])
    exp.ACTION_HIGH = float(config["action_high"])
    exp.ACTION_BINS = int(config["action_bins"])
    exp.N_RFF_FEATURES = int(config["n_rff_features"])
    exp.BANDIT_KERNEL = config["kernel"]
    exp.LENGTHSCALE = float(config["lengthscale"])
    exp.PRIOR_VAR = float(config["prior_variance"])
    exp.NOISE_VAR = float(config["observation_noise_variance"])
    exp.TRAIN_EXPLORATION = float(config["train_exploration_scale"])
    exp.EVAL_EXPLORATION = float(config["evaluation_exploration_scale"])
    exp.VOLATILITY_WEIGHT = float(config["negative_change_reward_weight"])
    exp.N_TRAIN_EPISODES = int(config["training_episodes_per_nonheldout_subject"])
    exp.EVAL_SEEDS = list(config["seeds"])


def support_config(config, mode):
    from neurofeedback.support_constraints import SupportConfig

    values = config["support"]
    return SupportConfig(
        mode=mode,
        k_neighbors=int(values["k_neighbors"]),
        action_percentiles=tuple(values["action_percentiles"]),
        min_valid_actions=int(values["min_valid_actions"]),
        fallback_to_global=bool(values["fallback_to_global"]),
        lambda_ood=float(values["lambda_ood"]),
        lambda_jump=float(values["lambda_jump"]),
        lambda_saturation=float(values["lambda_saturation"]),
        lambda_action_change=float(values["lambda_action_change"]),
        saturation_percentiles=tuple(values["saturation_percentiles"]),
        jump_percentile=float(values["jump_percentile"]),
        hard_action_filter=bool(values["hard_action_filter"]),
        log_diagnostics=bool(values["diagnostic_logging"]),
    )


def invoked_command():
    command = [sys.executable, *sys.orig_argv[1:]]
    return subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "EXPERIMENT_VERSION",
    "EXPECTED_CONFIG_SHA256",
    "METRIC_SCHEMA_VERSION",
    "V3_RESULTS_ROOT",
    "configure_experiment_module",
    "finish_manifest",
    "git_state",
    "invoked_command",
    "load_config",
    "package_versions",
    "preflight_inputs",
    "prepare_output_dir",
    "sha256_file",
    "support_config",
    "utc_now",
    "validate_output_path",
    "write_json",
]
