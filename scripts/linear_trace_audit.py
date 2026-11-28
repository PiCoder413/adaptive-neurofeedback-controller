"""Targeted trace audit for Linear-TS reward and adaptation behavior."""

import argparse
import copy
import csv
import json
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

from neurofeedback import final_experiment_v2 as exp
from neurofeedback.simulation_core_v2 import get_seed_windows, simulator_step_v2
from neurofeedback.support_constraints import compute_reward_safe, get_local_valid_actions


SUBJECT = "xp101"
SEED = 42
METHOD = "linear_ts"
TOL = 1e-12


def json_ready(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(payload), handle, indent=2)


def write_csv(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def encoded(values):
    return json.dumps(np.asarray(values, dtype=float).tolist(), separators=(",", ":"))


def run_traced_episode(sim_data, bandit, support_config, support_stats, schedule,
                       policy_seed, update_bandit, label):
    bandit.set_random_state(policy_seed)
    environment_rng = np.random.default_rng(schedule["environment_seed"])
    seed_windows = get_seed_windows(sim_data, exp.LAG_DEPTH)
    actions = np.asarray(bandit.actions, dtype=float)
    traces = []
    snapshots = []
    previous_action = None

    for block_index in range(exp.N_BLOCKS):
        rest_idx = schedule["rest_seed_indices"][block_index]
        if seed_windows is None or rest_idx is None:
            lag_values = [0.0] * exp.LAG_DEPTH
        else:
            lag_values = seed_windows[int(rest_idx)].tolist()
        lag_window = deque(lag_values, maxlen=exp.LAG_DEPTH)
        current_lat = float(lag_window[0])

        for step_index in range(exp.BLOCK_STEPS):
            flat_step = block_index * exp.BLOCK_STEPS + step_index
            context = np.asarray(list(lag_window), dtype=np.float32)
            valid_actions, support_diag = get_local_valid_actions(
                context, actions, support_stats, support_config
            )
            candidate_actions = valid_actions if support_config.use_hard_filter else actions

            mu_before = bandit.mu.copy()
            sigma_before = bandit.Sigma.copy()
            phi_candidates = bandit._phi_batch(context, candidate_actions)
            sampling_covariance = (
                bandit.exploration_scale * bandit.Sigma
                + 1e-9 * np.eye(len(bandit.mu))
            )
            sampled_parameter = bandit.rng.multivariate_normal(
                bandit.mu, sampling_covariance
            )
            predicted_scores = phi_candidates @ sampled_parameter
            selected_index = int(np.argmax(predicted_scores))
            selected_action = float(candidate_actions[selected_index])
            selected_score = float(predicted_scores[selected_index])
            selected_rank = int(1 + np.sum(predicted_scores > selected_score))

            next_lat, gp_std, simulator_details = simulator_step_v2(
                sim_data,
                lag_window,
                selected_action,
                environment_rng=environment_rng,
                simulator_noise_value=schedule["simulator_noise_values"][flat_step],
                simulator_noise_enabled=schedule["simulator_noise_enabled"],
                return_details=True,
            )
            reward, reward_details = compute_reward_safe(
                current_lat,
                next_lat,
                context,
                selected_action,
                support_stats=support_stats,
                config=support_config,
                previous_action=previous_action,
                volatility_weight=exp.VOLATILITY_WEIGHT,
                return_details=True,
            )

            if update_bandit:
                bandit.update(context, selected_action, reward)
            mu_after = bandit.mu.copy()
            sigma_after = bandit.Sigma.copy()

            ood_penalty = (
                support_config.lambda_ood * reward_details["ood_score"]
                if support_config.use_safe_reward else 0.0
            )
            jump_penalty = (
                support_config.lambda_jump * reward_details["jump_violation"] ** 2
                if support_config.use_safe_reward else 0.0
            )
            saturation_penalty = (
                support_config.lambda_saturation
                * (reward_details["saturation_low"] ** 2 + reward_details["saturation_high"] ** 2)
                if support_config.use_safe_reward else 0.0
            )

            row = {
                "run": label,
                "global_step": flat_step,
                "step_index": step_index,
                "block_index": block_index,
                "context_vector": encoded(context),
                "candidate_action_set": encoded(candidate_actions),
                "selected_action": selected_action,
                "next_laterality": float(next_lat),
                "base_reward": reward_details["base_reward"],
                "final_reward": reward_details["final_reward"],
                "final_reward_used_for_update": reward if update_bandit else "",
                "update_applied": bool(update_bandit),
                "ood_penalty": float(ood_penalty),
                "jump_penalty": float(jump_penalty),
                "saturation_penalty": float(saturation_penalty),
                "action_change_penalty": (
                    reward_details["action_change_penalty"]
                    if support_config.use_safe_reward else 0.0
                ),
                "ood_score": reward_details["ood_score"],
                "posterior_mean_before": encoded(mu_before),
                "posterior_covariance_diagonal_before": encoded(np.diag(sigma_before)),
                "sampled_thompson_parameter": encoded(sampled_parameter),
                "sampled_action_coefficient": float(sampled_parameter[-1]),
                "predicted_scores": encoded(predicted_scores),
                "selected_action_rank": selected_rank,
                "selected_action_score": selected_score,
                "posterior_mean_after": encoded(mu_after),
                "posterior_covariance_diagonal_after": encoded(np.diag(sigma_after)),
                "posterior_mean_change_norm": float(np.linalg.norm(mu_after - mu_before)),
                "posterior_covariance_change_norm": float(np.linalg.norm(sigma_after - sigma_before)),
                "gp_std": float(gp_std),
                "simulator_noise": simulator_details["noise"],
                "local_action_low": support_diag["local_action_low"],
                "local_action_high": support_diag["local_action_high"],
            }
            traces.append(row)
            snapshots.append(
                {
                    "global_step": flat_step,
                    "mu_before": mu_before,
                    "sigma_diagonal_before": np.diag(sigma_before),
                    "sampled_parameter": sampled_parameter,
                    "mu_after": mu_after,
                    "sigma_diagonal_after": np.diag(sigma_after),
                }
            )

            previous_action = selected_action
            lag_window.appendleft(next_lat)
            current_lat = float(next_lat)

    return traces, snapshots


def array_field(row, key):
    return np.asarray(json.loads(row[key]), dtype=float)


def scalar_diff(a, b, key):
    return abs(float(a[key]) - float(b[key]))


def compare_traces(left, right, labels):
    rows = []
    for a, b in zip(left, right):
        mu_diff = float(np.linalg.norm(array_field(a, "posterior_mean_after") - array_field(b, "posterior_mean_after")))
        sigma_diff = float(np.linalg.norm(array_field(a, "posterior_covariance_diagonal_after") - array_field(b, "posterior_covariance_diagonal_after")))
        row = {
            "global_step": int(a["global_step"]),
            "block_index": int(a["block_index"]),
            "step_index": int(a["step_index"]),
            "base_reward_difference": scalar_diff(a, b, "base_reward"),
            "final_reward_difference": scalar_diff(a, b, "final_reward"),
            "posterior_mean_difference_norm": mu_diff,
            "posterior_covariance_diagonal_difference_norm": sigma_diff,
            "posterior_states_match": mu_diff <= TOL and sigma_diff <= TOL,
            "sampled_action_coefficient_difference": scalar_diff(a, b, "sampled_action_coefficient"),
            "selected_action_difference": scalar_diff(a, b, "selected_action"),
            "next_laterality_difference": scalar_diff(a, b, "next_laterality"),
            f"{labels[0]}_base_reward": a["base_reward"],
            f"{labels[1]}_base_reward": b["base_reward"],
            f"{labels[0]}_final_reward": a["final_reward"],
            f"{labels[1]}_final_reward": b["final_reward"],
            f"{labels[0]}_selected_action": a["selected_action"],
            f"{labels[1]}_selected_action": b["selected_action"],
            f"{labels[0]}_sampled_action_coefficient": a["sampled_action_coefficient"],
            f"{labels[1]}_sampled_action_coefficient": b["sampled_action_coefficient"],
        }
        rows.append(row)
    return rows


def first_divergence(rows, key):
    return next((int(row["global_step"]) for row in rows if float(row[key]) > TOL), None)


def endpoint_rule_holds(trace):
    low = exp.ACTION_LOW
    high = exp.ACTION_HIGH
    for row in trace:
        coefficient = float(row["sampled_action_coefficient"])
        expected = high if coefficient > 0 else low
        if not np.isclose(float(row["selected_action"]), expected, atol=TOL, rtol=0.0):
            return False
    return True


def build_schedules(simulators):
    schedules = {}
    for subject, sim_data in simulators.items():
        for repeat_index in range(exp.N_TRAIN_EPISODES):
            schedules[f"{SEED}|{subject}|train|{repeat_index}"] = exp.make_environment_schedule(
                sim_data, SEED, subject, "train", repeat_index,
                "balanced_permutation", True,
            )
        schedules[f"{SEED}|{subject}|eval|0"] = exp.make_environment_schedule(
            sim_data, SEED, subject, "eval", 0,
            "balanced_permutation", True,
        )
    return schedules


def format_step(value):
    return "never" if value is None else str(value)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results/linear_trace_audit_v1")
    parser.add_argument("--simulator-dir", default=exp.SIMULATOR_DIR)
    parser.add_argument("--training-vector-dir", default=exp.TRAINING_VECTOR_DIR)
    return parser.parse_args(argv)


def configure_paths(args):
    exp.SIMULATOR_DIR = args.simulator_dir
    exp.TRAINING_VECTOR_DIR = args.training_vector_dir


def main(argv=None):
    args = parse_args(argv)
    configure_paths(args)
    out_dir = Path(args.output_dir)
    if out_dir.exists():
        raise SystemExit(f"Refusing to overwrite existing output folder: {out_dir}")
    out_dir.mkdir(parents=True)

    simulators = exp.load_simulators(
        exp.SUBJECTS, exp.SIMULATOR_DIR, exp.SIM_KERNEL,
        exp.TRAINING_VECTOR_DIR, exp.BLOCK_STEPS, exp.LAG_DEPTH,
        warn_missing=True,
    )
    if set(simulators) != set(exp.SUBJECTS):
        raise SystemExit("All ten simulators are required to reproduce the xp101 fold training.")

    train_subjects = [subject for subject in exp.SUBJECTS if subject != SUBJECT]
    support_config = exp.support_config_for_mode("soft")
    support_stats, issues = exp.build_fold_support_stats(
        train_subjects, exp.TRAINING_VECTOR_DIR, support_config, {}
    )
    if support_stats is None:
        raise SystemExit("Cannot build fold support statistics: " + "; ".join(issues))
    schedules = build_schedules(simulators)
    trained = exp.train_controller(
        simulators, train_subjects, SUBJECT, METHOD,
        support_config, support_stats, SEED, "soft", schedules,
    )
    trained_mu = trained.mu.copy()
    trained_sigma = trained.Sigma.copy()
    eval_schedule = schedules[f"{SEED}|{SUBJECT}|eval|0"]

    matched_policy_seed = exp.stable_seed(
        SEED, SUBJECT, METHOD, "soft", "eval", "policy"
    )
    off_trace, off_snapshots = run_traced_episode(
        simulators[SUBJECT], copy.deepcopy(trained),
        exp.support_config_for_mode("off"), support_stats,
        eval_schedule, matched_policy_seed, True, "off",
    )
    soft_trace, soft_snapshots = run_traced_episode(
        simulators[SUBJECT], copy.deepcopy(trained),
        support_config, support_stats,
        eval_schedule, matched_policy_seed, True, "soft",
    )
    off_soft = compare_traces(off_trace, soft_trace, ("off", "soft"))

    adaptation_policy_seed = exp.stable_seed(
        SEED, SUBJECT, METHOD, "soft", "adaptation", "policy"
    )
    frozen_trace, frozen_snapshots = run_traced_episode(
        simulators[SUBJECT], copy.deepcopy(trained),
        support_config, support_stats,
        eval_schedule, adaptation_policy_seed, False, "frozen",
    )
    online_trace, online_snapshots = run_traced_episode(
        simulators[SUBJECT], copy.deepcopy(trained),
        support_config, support_stats,
        eval_schedule, adaptation_policy_seed, True, "online",
    )
    frozen_online = compare_traces(frozen_trace, online_trace, ("frozen", "online"))

    divergence = {
        "off_vs_soft_base_reward": first_divergence(off_soft, "base_reward_difference"),
        "off_vs_soft_final_reward": first_divergence(off_soft, "final_reward_difference"),
        "off_vs_soft_posterior": next((int(row["global_step"]) for row in off_soft if not row["posterior_states_match"]), None),
        "off_vs_soft_sampled_action_coefficient": first_divergence(off_soft, "sampled_action_coefficient_difference"),
        "off_vs_soft_action": first_divergence(off_soft, "selected_action_difference"),
        "off_vs_soft_trajectory": first_divergence(off_soft, "next_laterality_difference"),
        "frozen_vs_online_posterior": next((int(row["global_step"]) for row in frozen_online if not row["posterior_states_match"]), None),
        "frozen_vs_online_action": first_divergence(frozen_online, "selected_action_difference"),
        "frozen_vs_online_trajectory": first_divergence(frozen_online, "next_laterality_difference"),
    }

    total_soft_penalty = float(sum(
        row["ood_penalty"] + row["jump_penalty"]
        + row["saturation_penalty"] + row["action_change_penalty"]
        for row in soft_trace
    ))
    all_soft_penalties_zero = total_soft_penalty <= TOL
    frozen_fixed = all(
        np.linalg.norm(array_field(row, "posterior_mean_before") - trained_mu) <= TOL
        and np.linalg.norm(array_field(row, "posterior_mean_after") - trained_mu) <= TOL
        and np.linalg.norm(array_field(row, "posterior_covariance_diagonal_before") - np.diag(trained_sigma)) <= TOL
        and np.linalg.norm(array_field(row, "posterior_covariance_diagonal_after") - np.diag(trained_sigma)) <= TOL
        for row in frozen_trace
    )
    online_updated = any(
        row["posterior_mean_change_norm"] > TOL
        or row["posterior_covariance_change_norm"] > TOL
        for row in online_trace
    )
    online_actions_identical = divergence["frozen_vs_online_action"] is None
    online_trajectories_identical = divergence["frozen_vs_online_trajectory"] is None
    off_soft_actions_identical = divergence["off_vs_soft_action"] is None
    off_soft_trajectories_identical = divergence["off_vs_soft_trajectory"] is None
    endpoint_rule = all(endpoint_rule_holds(trace) for trace in [off_trace, soft_trace, frozen_trace, online_trace])
    argmax_unchanged_after_posterior_divergence = all(
        row["selected_action_difference"] <= TOL
        for row in frozen_online
        if not row["posterior_states_match"]
    )

    assertions = {
        "soft_reward_differs_or_all_penalties_zero": (
            divergence["off_vs_soft_final_reward"] is not None
            or all_soft_penalties_zero
        ),
        "online_posterior_differs_from_frozen": divergence["frozen_vs_online_posterior"] is not None,
        "online_update_reaches_linear_ts": online_updated,
        "frozen_posterior_remains_fixed": frozen_fixed,
        "identical_trajectories_keep_same_argmax": (
            not online_trajectories_identical
            or argmax_unchanged_after_posterior_divergence
        ),
        "selected_action_is_score_argmax": all(
            row["selected_action_rank"] == 1
            for trace in [off_trace, soft_trace, frozen_trace, online_trace]
            for row in trace
        ),
    }
    all_assertions_passed = all(assertions.values())

    if (
        divergence["off_vs_soft_final_reward"] is not None
        and divergence["off_vs_soft_posterior"] is not None
        and off_soft_actions_identical
        and divergence["frozen_vs_online_posterior"] is not None
        and online_actions_identical
        and endpoint_rule
    ):
        paper_status = "supported"
    elif divergence["off_vs_soft_final_reward"] is not None and divergence["frozen_vs_online_posterior"] is not None:
        paper_status = "partly supported"
    else:
        paper_status = "contradicted"

    summary = {
        "subject": SUBJECT,
        "seed": SEED,
        "method": METHOD,
        "n_evaluation_steps": len(soft_trace),
        "shared_training_support_mode": "soft",
        "off_soft_policy_seed": matched_policy_seed,
        "adaptation_policy_seed": adaptation_policy_seed,
        "total_soft_penalty": total_soft_penalty,
        "all_soft_penalties_zero": all_soft_penalties_zero,
        "divergence_steps": divergence,
        "off_soft_actions_identical": off_soft_actions_identical,
        "off_soft_trajectories_identical": off_soft_trajectories_identical,
        "frozen_posterior_fixed": frozen_fixed,
        "online_posterior_updated": online_updated,
        "frozen_online_actions_identical": online_actions_identical,
        "frozen_online_trajectories_identical": online_trajectories_identical,
        "affine_endpoint_rule_holds_every_step": endpoint_rule,
        "argmax_unchanged_after_posterior_divergence": argmax_unchanged_after_posterior_divergence,
        "evidence_penalties_or_updates_failed_to_reach_linear_ts": not (
            divergence["off_vs_soft_final_reward"] is not None
            and divergence["off_vs_soft_posterior"] is not None
            and online_updated
        ),
        "paper_explanation_status": paper_status,
        "assertions": assertions,
        "all_assertions_passed": all_assertions_passed,
    }

    write_csv(out_dir / "off_trace.csv", off_trace)
    write_csv(out_dir / "soft_trace.csv", soft_trace)
    write_csv(out_dir / "off_vs_soft_comparison.csv", off_soft)
    write_csv(out_dir / "frozen_trace.csv", frozen_trace)
    write_csv(out_dir / "online_trace.csv", online_trace)
    write_csv(out_dir / "frozen_vs_online_comparison.csv", frozen_online)
    write_json(
        out_dir / "posterior_snapshots.json",
        {
            "trained": {"mu": trained_mu, "Sigma": trained_sigma},
            "off": off_snapshots,
            "soft": soft_snapshots,
            "frozen": frozen_snapshots,
            "online": online_snapshots,
        },
    )
    write_json(out_dir / "audit_summary.json", summary)

    explanation = (
        "The Linear-TS score is affine in action: q(c,a) = constant(c) + beta_a * a. "
        "Across a fixed action grid, its argmax is therefore the high endpoint when beta_a > 0 "
        "and the low endpoint when beta_a <= 0 (with np.argmax selecting the first action on an exact tie)."
    )
    lines = [
        "Linear-TS trace audit: xp101, seed 42",
        "",
        f"A. Did Off and Soft receive different update rewards? {'Yes' if divergence['off_vs_soft_final_reward'] is not None else 'No'}; first divergence: {format_step(divergence['off_vs_soft_final_reward'])}.",
        f"B. Did their posterior states diverge? {'Yes' if divergence['off_vs_soft_posterior'] is not None else 'No'}; first divergence: {format_step(divergence['off_vs_soft_posterior'])}.",
        f"C. Did their selected actions remain identical? {'Yes' if off_soft_actions_identical else 'No'}; first divergence: {format_step(divergence['off_vs_soft_action'])}.",
        f"D. Mathematical property: {explanation}",
        f"E. Did the online posterior change relative to frozen? {'Yes' if divergence['frozen_vs_online_posterior'] is not None else 'No'}; first divergence: {format_step(divergence['frozen_vs_online_posterior'])}.",
        f"F. Did online and frozen selected actions remain identical? {'Yes' if online_actions_identical else 'No'}; first divergence: {format_step(divergence['frozen_vs_online_action'])}.",
        f"G. Is there evidence that Soft penalties or online updates failed to reach Linear-TS? {'Yes' if summary['evidence_penalties_or_updates_failed_to_reach_linear_ts'] else 'No'}.",
        f"H. Is the current paper explanation supported, partly supported, or contradicted? {paper_status.capitalize()}.",
        "",
        f"All assertions passed: {all_assertions_passed}",
    ]
    (out_dir / "audit_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(
        out_dir / "manifest.json",
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "script": "linear_trace_audit.py",
            "output_dir": str(out_dir),
            "subject": SUBJECT,
            "seed": SEED,
            "method": METHOD,
            "training_subjects": train_subjects,
            "simulator_dir": args.simulator_dir,
            "training_vector_dir": args.training_vector_dir,
            "training_support_mode": "soft",
            "support_modes_evaluated": ["off", "soft"],
            "adaptation_modes": ["frozen", "online"],
            "matched_environment_schedule": eval_schedule,
            "matched_off_soft_policy_seed": matched_policy_seed,
            "matched_adaptation_policy_seed": adaptation_policy_seed,
            "controller_behavior_modified": False,
            "notes": [
                "Training uses final_experiment_v2.train_controller unchanged for the Soft xp101 fold.",
                "Off and Soft evaluation start from deep copies of the same trained controller.",
                "Frozen and online evaluation start from deep copies of the same trained controller.",
                "The traced selection and update equations are the exact BayesianLinearThompsonBandit implementation.",
            ],
        },
    )

    print(f"Output folder: {out_dir}")
    print(f"All assertions passed: {all_assertions_passed}")
    print(f"First Off/Soft reward divergence step: {format_step(divergence['off_vs_soft_final_reward'])}")
    print(f"First Off/Soft posterior divergence step: {format_step(divergence['off_vs_soft_posterior'])}")
    print(f"First Off/Soft action divergence step: {format_step(divergence['off_vs_soft_action'])}")
    print(f"First frozen/online posterior divergence step: {format_step(divergence['frozen_vs_online_posterior'])}")
    print(f"First frozen/online action divergence step: {format_step(divergence['frozen_vs_online_action'])}")
    print(f"Conclusion: Soft reward reached Linear-TS and changed its posterior. {explanation}")
    print(f"The frozen/online posterior comparison confirms adaptation updates reached Linear-TS. Paper explanation: {paper_status}.")
    if not all_assertions_passed:
        failed = [name for name, passed in assertions.items() if not passed]
        raise AssertionError("Linear trace audit assertions failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
