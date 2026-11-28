"""Diagnostic-only adequacy audit for the Bootstrapped MLP-TS baseline."""

import argparse
import csv
import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

from neurofeedback import final_experiment_v2 as exp
from neurofeedback.baseline_bandits import BootstrappedMLPThompsonBandit


class AuditedMLPBandit(BootstrappedMLPThompsonBandit):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.audit = {
            "total_samples_observed": 0,
            "first_fit_update_number": None,
            "n_ensemble_refits": 0,
            "fitted_model_count_after_refit": [],
            "model_fit_failures": 0,
            "prediction_exceptions": 0,
            "random_before_first_fit": 0,
            "random_fallback_after_fit": 0,
            "action_selection_count": 0,
            "convergence_warning_count": 0,
            "warning_messages": [],
            "ensemble_prediction_variances": [],
            "selected_actions": [],
            "finite_prediction_count": 0,
            "nonfinite_prediction_count": 0,
        }

    def select_action(self, context, candidate_actions=None):
        self.audit["action_selection_count"] += 1
        if self.dim_x is None:
            self.dim_x = len(context)
        actions = self.actions if candidate_actions is None else np.asarray(candidate_actions, dtype=float)
        if len(actions) == 0:
            actions = self.actions
        if not self.is_fitted or len(self.X_buffer) < self.min_samples:
            self.audit["random_before_first_fit"] += 1
            action = float(self.rng.choice(actions))
            self.audit["selected_actions"].append(action)
            return action

        X = self._candidate_matrix(context, actions)
        all_preds = []
        for model in self.models:
            try:
                pred = np.asarray(model.predict(X), dtype=float)
                all_preds.append(pred)
                self.audit["finite_prediction_count"] += int(np.isfinite(pred).sum())
                self.audit["nonfinite_prediction_count"] += int((~np.isfinite(pred)).sum())
            except Exception:
                self.audit["prediction_exceptions"] += 1
        if not all_preds:
            self.audit["random_fallback_after_fit"] += 1
            action = float(self.rng.choice(actions))
            self.audit["selected_actions"].append(action)
            return action
        pred_matrix = np.vstack(all_preds)
        self.audit["ensemble_prediction_variances"].append(float(np.mean(np.var(pred_matrix, axis=0))))
        model_idx = int(self.rng.choice(len(all_preds)))
        preds = pred_matrix[model_idx]
        if not np.isfinite(preds).all():
            self.audit["random_fallback_after_fit"] += 1
            action = float(self.rng.choice(actions))
        else:
            action = float(actions[np.argmax(preds)])
        self.audit["selected_actions"].append(action)
        return action

    def update(self, context, action, reward):
        before_fit = self.is_fitted
        super().update(context, action, reward)
        self.audit["total_samples_observed"] = len(self.y_buffer)
        if self.is_fitted and not before_fit and self.audit["first_fit_update_number"] is None:
            self.audit["first_fit_update_number"] = self.update_counter

    def _fit_ensemble(self):
        if exp.sklearn_available():
            from sklearn.exceptions import ConvergenceWarning
            from sklearn.neural_network import MLPRegressor
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
        else:
            raise ImportError("scikit-learn is required for the MLP audit.")

        X = np.asarray(self.X_buffer, dtype=float)
        y = np.asarray(self.y_buffer, dtype=float)
        n_samples = len(y)
        bootstrap_size = max(1, int(self.bootstrap_fraction * n_samples))
        previous_models = self.models
        previous_indices = self.fitted_model_indices
        fitted_models = []
        self.audit["n_ensemble_refits"] += 1

        for model_idx in range(self.n_models):
            indices = self.rng.choice(n_samples, size=bootstrap_size, replace=True)
            model_seed = int(self.rng.integers(0, np.iinfo(np.int32).max))
            model = make_pipeline(
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=self.hidden_layer_sizes,
                    activation=self.activation,
                    solver=self.solver,
                    alpha=self.alpha,
                    learning_rate_init=self.learning_rate_init,
                    max_iter=self.max_iter,
                    random_state=model_seed,
                ),
            )
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model.fit(X[indices], y[indices])
                for warning in caught:
                    if issubclass(warning.category, ConvergenceWarning):
                        self.audit["convergence_warning_count"] += 1
                    self.audit["warning_messages"].append(str(warning.message))
            except Exception as exc:
                self.audit["model_fit_failures"] += 1
                self.audit["warning_messages"].append(f"fit exception model {model_idx}: {exc}")
                continue
            fitted_models.append(model)

        if fitted_models:
            self.models = fitted_models
            self.fitted_model_indices = list(range(len(fitted_models)))
        else:
            self.models = previous_models
            self.fitted_model_indices = previous_indices
        self.audit["fitted_model_count_after_refit"].append(len(self.fitted_model_indices))


def make_audited_mlp(seed):
    return AuditedMLPBandit(
        n_models=5,
        hidden_layer_sizes=(32,),
        max_iter=150,
        min_samples=30,
        retrain_interval=exp.BLOCK_STEPS,
        random_state=seed,
        action_low=exp.ACTION_LOW,
        action_high=exp.ACTION_HIGH,
        action_bins=exp.ACTION_BINS,
    )


def action_entropy(actions, action_grid):
    if not actions:
        return float("nan")
    counts, _ = np.histogram(actions, bins=np.append(action_grid, action_grid[-1] + 1e-9))
    probs = counts[counts > 0] / np.sum(counts)
    return float(-np.sum(probs * np.log2(probs))) if len(probs) else 0.0


def summarize_audit(bandit, subject, seed):
    audit = bandit.audit
    n_select = max(1, audit["action_selection_count"])
    variances = np.asarray(audit["ensemble_prediction_variances"], dtype=float)
    actions = np.asarray(audit["selected_actions"], dtype=float)
    return {
        "subject": subject,
        "seed": seed,
        "total_samples_observed": audit["total_samples_observed"],
        "first_fit_update_number": audit["first_fit_update_number"],
        "number_of_ensemble_refits": audit["n_ensemble_refits"],
        "fitted_model_count_after_refit": json.dumps(audit["fitted_model_count_after_refit"]),
        "model_fit_failures": audit["model_fit_failures"],
        "prediction_exceptions_fallbacks": audit["prediction_exceptions"],
        "convergence_warning_count": audit["convergence_warning_count"],
        "fraction_actions_before_first_fit": audit["random_before_first_fit"] / n_select,
        "fraction_random_fallback_after_fitting": audit["random_fallback_after_fit"] / n_select,
        "mean_ensemble_prediction_variance": float(np.nanmean(variances)) if len(variances) else float("nan"),
        "median_ensemble_prediction_variance": float(np.nanmedian(variances)) if len(variances) else float("nan"),
        "fraction_effectively_zero_ensemble_disagreement": float(np.mean(variances <= 1e-12)) if len(variances) else float("nan"),
        "selected_action_min": float(np.min(actions)) if len(actions) else float("nan"),
        "selected_action_max": float(np.max(actions)) if len(actions) else float("nan"),
        "selected_action_mean": float(np.mean(actions)) if len(actions) else float("nan"),
        "lower_bound_action_rate": float(np.mean(np.isclose(actions, exp.ACTION_LOW))) if len(actions) else float("nan"),
        "upper_bound_action_rate": float(np.mean(np.isclose(actions, exp.ACTION_HIGH))) if len(actions) else float("nan"),
        "action_entropy": action_entropy(actions.tolist(), bandit.actions),
        "finite_prediction_count": audit["finite_prediction_count"],
        "nonfinite_prediction_count": audit["nonfinite_prediction_count"],
        "warning_message_sample": " | ".join(audit["warning_messages"][:5]),
    }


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


def decide(rows):
    if not rows:
        return "FAIL_REMOVE", ["No audit rows were produced."]
    reasons = []
    for row in rows:
        counts = json.loads(row["fitted_model_count_after_refit"]) if row["fitted_model_count_after_refit"] else []
        if counts and np.mean([count < 4 for count in counts]) > 0.25:
            reasons.append("Fewer than 4 of 5 ensemble models fit in a substantial fraction of refits.")
        if int(row["prediction_exceptions_fallbacks"]) > 0:
            reasons.append("Prediction exceptions occurred after fitting.")
        if int(row["nonfinite_prediction_count"]) > 0:
            reasons.append("Non-finite predictions occurred.")
        if np.isfinite(float(row["fraction_effectively_zero_ensemble_disagreement"])) and float(row["fraction_effectively_zero_ensemble_disagreement"]) > 0.95:
            reasons.append("Ensemble disagreement was effectively zero across nearly all contexts.")
        if float(row["fraction_random_fallback_after_fitting"]) > 0.5:
            reasons.append("Most evaluation actions were random fallbacks after fitting.")
        if int(row["number_of_ensemble_refits"]) > 0 and not counts:
            reasons.append("Fitting systematically failed to produce usable models.")
    if any("Non-finite" in reason or "Prediction exceptions" in reason or "systematically failed" in reason for reason in reasons):
        return "FAIL_REMOVE", sorted(set(reasons))
    if reasons:
        return "FUNCTIONAL_BUT_APPENDIX", sorted(set(reasons))
    return "PASS_MAIN", ["No predefined functional inadequacy flags were triggered."]


def write_markdown(path, decision, reasons, rows, quick=False):
    lines = [
        "# MLP Baseline Audit",
        "",
        f"Decision: {decision}",
        "",
    ]
    if quick:
        lines.extend(
            [
                "Note: this file currently reflects the Codex quick smoke run on two held-out",
                "subjects. Regenerate and review it with the full ten-subject audit before",
                "including `mlp_boot_ts` in the main experiment.",
                "",
            ]
        )
    lines.extend([
        "This decision is based on functional adequacy diagnostics, not on performance against RFF-TS.",
        "",
        "## Flags",
        "",
    ])
    lines.extend([f"- {reason}" for reason in reasons])
    lines.extend(["", "## Scope", "", "- Method: MLP only", "- Support: Soft", "- Architecture: five models, hidden layer (32,), min_samples 30, retrain_interval 79, max_iter 150"])
    if rows:
        lines.extend(["", "## Fold Summaries", ""])
        for row in rows:
            lines.append(
                f"- {row['subject']} seed {row['seed']}: refits={row['number_of_ensemble_refits']}, "
                f"fit_failures={row['model_fit_failures']}, prediction_exceptions={row['prediction_exceptions_fallbacks']}, "
                f"nonfinite={row['nonfinite_prediction_count']}, random_after_fit={float(row['fraction_random_fallback_after_fitting']):.3f}"
            )
    if decision != "PASS_MAIN":
        lines.extend(["", "## Follow-Up", "", "Run one narrow sensitivity check only after reviewing these diagnostics:", "", "```powershell", "python -m scripts.mlp_baseline_audit --seed 42 --results-dir results\\mlp_audit_sensitivity", "```"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    simulators = exp.load_simulators(
        exp.SUBJECTS,
        args.simulator_dir,
        exp.SIM_KERNEL,
        args.training_vector_dir,
        exp.BLOCK_STEPS,
        exp.LAG_DEPTH,
        warn_missing=True,
    )
    simulators = {subject: simulators[subject] for subject in exp.SUBJECTS if subject in simulators}
    if args.quick:
        simulators = dict(list(simulators.items())[:2])

    rows = []
    vector_cache = {}
    for test_subject in simulators:
        train_subjects = [subject for subject in simulators if subject != test_subject]
        support_config = exp.support_config_for_mode("soft")
        support_stats, issues = exp.build_fold_support_stats(train_subjects, args.training_vector_dir, support_config, vector_cache)
        if support_stats is None:
            raise SystemExit("Cannot build fold support statistics:\n  " + "\n  ".join(issues))
        schedules = {}
        for subject in simulators:
            for repeat_index in range(exp.N_TRAIN_EPISODES):
                schedules[f"{args.seed}|{subject}|train|{repeat_index}"] = exp.make_environment_schedule(
                    simulators[subject], args.seed, subject, "train", repeat_index, "balanced_permutation", True
                )
        schedule = exp.make_environment_schedule(simulators[test_subject], args.seed, test_subject, "eval", 0, "balanced_permutation", True)
        policy_seed = exp.stable_seed(args.seed, test_subject, "mlp_boot_ts", "soft", "audit", "policy")
        bandit = make_audited_mlp(policy_seed)
        for train_subject in train_subjects:
            for repeat_index in range(exp.N_TRAIN_EPISODES):
                exp.run_episode_collect(
                    simulators[train_subject],
                    support_config,
                    support_stats,
                    False,
                    schedules[f"{args.seed}|{train_subject}|train|{repeat_index}"],
                    bandit=bandit,
                    update_bandit=True,
                    policy_seed=exp.stable_seed(args.seed, train_subject, "mlp_boot_ts", "soft", "train", repeat_index, "policy"),
                )
        exp.run_episode_collect(
            simulators[test_subject],
            support_config,
            support_stats,
            True,
            schedule,
            bandit=bandit,
            update_bandit=True,
            policy_seed=policy_seed,
        )
        rows.append(summarize_audit(bandit, test_subject, args.seed))

    decision, reasons = decide(rows)
    write_csv(results_dir / "mlp_baseline_audit.csv", rows)
    with (results_dir / "mlp_baseline_audit.json").open("w", encoding="utf-8") as handle:
        json.dump({"created_at": datetime.now().isoformat(timespec="seconds"), "decision": decision, "reasons": reasons, "rows": rows}, handle, indent=2)
    write_markdown(results_dir / "MLP_BASELINE_AUDIT.md", decision, reasons, rows, quick=args.quick)
    print(f"MLP audit decision: {decision}")
    print(f"Saved audit outputs to: {results_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-dir", default="results/mlp_baseline_audit")
    parser.add_argument("--simulator-dir", default=exp.SIMULATOR_DIR)
    parser.add_argument("--training-vector-dir", default=exp.TRAINING_VECTOR_DIR)
    return parser.parse_args()


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
