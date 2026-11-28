"""Baseline Thompson-sampling bandits for neurofeedback simulations.

These controllers share the same action-grid and ``select_action`` / ``update``
API as :class:`rff_bandit.RFFThompsonBandit`, so they can be passed directly to
``simulation_core.run_episode``.
"""

import warnings

import numpy as np

try:
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError:
    ConvergenceWarning = None
    MLPRegressor = None
    make_pipeline = None
    StandardScaler = None


class BayesianLinearThompsonBandit:
    """Bayesian linear Thompson Sampling baseline.

    Linear-TS is a direct ablation of RFF-TS. It keeps Bayesian posterior
    sampling and the same action grid, but removes the nonlinear random Fourier
    feature map.

    RFF-TS is nonlinear in the input but linear in the learned weights after the
    random feature map, so it supports a simple Gaussian posterior update. This
    baseline uses the same posterior update directly on ``[context, action]``
    features.
    """

    def __init__(
        self,
        prior_var=1.0,
        noise_var=0.1,
        exploration_scale=1.0,
        action_low=-0.70,
        action_high=0.50,
        action_bins=50,
        include_bias=True,
        random_state=None,
    ):
        self.prior_var = prior_var
        self.noise_var = noise_var
        self.exploration_scale = exploration_scale
        self.actions = np.linspace(action_low, action_high, action_bins)
        self.include_bias = include_bias
        self.rng = None
        self.set_random_state(random_state)

        self.mu = None
        self.Sigma = None
        self.dim_x = None

    def set_random_state(self, random_state):
        if random_state is None:
            self.rng = None
        elif isinstance(random_state, np.random.Generator):
            self.rng = random_state
        else:
            self.rng = np.random.default_rng(random_state)

    def _initialize(self, dim_x):
        self.dim_x = dim_x
        dim_phi = dim_x + 1 + int(self.include_bias)
        self.mu = np.zeros(dim_phi)
        self.Sigma = self.prior_var * np.eye(dim_phi)

    def _phi(self, context, action):
        context = np.asarray(context, dtype=float).ravel()
        z = np.concatenate([context, [float(action)]])
        if self.include_bias:
            z = np.concatenate([[1.0], z])
        return z

    def _phi_batch(self, context, actions):
        context = np.asarray(context, dtype=float).ravel()
        actions = np.asarray(actions, dtype=float).ravel()
        context_block = np.tile(context, (len(actions), 1))
        Z = np.column_stack([context_block, actions])
        if self.include_bias:
            Z = np.column_stack([np.ones(len(actions)), Z])
        return Z

    def select_action(self, context, candidate_actions=None):
        if self.mu is None:
            self._initialize(len(context))

        if candidate_actions is None:
            actions = self.actions
        else:
            actions = np.asarray(candidate_actions, dtype=float)
            if len(actions) == 0:
                actions = self.actions

        Phi = self._phi_batch(context, actions)
        cov = self.exploration_scale * self.Sigma + 1e-9 * np.eye(len(self.mu))
        if self.rng is None:
            beta_tilde = np.random.multivariate_normal(self.mu, cov)
        else:
            beta_tilde = self.rng.multivariate_normal(self.mu, cov)
        return float(actions[np.argmax(Phi @ beta_tilde)])

    def update(self, context, action, reward):
        if not np.isfinite(reward):
            return
        if self.mu is None:
            self._initialize(len(context))

        phi = self._phi(context, action)
        v = self.Sigma @ phi
        denom = self.noise_var + phi @ v
        if not np.isfinite(denom) or denom <= 0:
            return

        self.Sigma -= np.outer(v, v) / denom
        self.Sigma = (self.Sigma + self.Sigma.T) / 2
        self.mu += v * (reward - phi @ self.mu) / denom


class BootstrappedMLPThompsonBandit:
    """Bootstrapped MLP Thompson Sampling baseline.

    Bootstrapped MLP-TS is a neural contextual-bandit baseline. Because exact
    posterior sampling over MLP weights is intractable, the ensemble
    approximates Thompson Sampling by sampling one bootstrapped reward model at
    decision time.

    RFF-TS is nonlinear in the input but linear in the learned weights after the
    random feature map, so it supports a simple Gaussian posterior update. The
    MLP is nonlinear in its learned parameters, so uncertainty must be
    approximated.
    """

    def __init__(
        self,
        n_models=5,
        hidden_layer_sizes=(32,),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        learning_rate_init=1e-3,
        max_iter=150,
        min_samples=30,
        retrain_interval=79,
        bootstrap_fraction=1.0,
        action_low=-0.70,
        action_high=0.50,
        action_bins=50,
        random_state=42,
        exploration_scale=1.0,
    ):
        if MLPRegressor is None:
            raise ImportError(
                "BootstrappedMLPThompsonBandit requires scikit-learn. "
                "Install scikit-learn to use the MLP baseline."
            )

        self.n_models = n_models
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.solver = solver
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.min_samples = min_samples
        self.retrain_interval = retrain_interval
        self.bootstrap_fraction = bootstrap_fraction
        self.actions = np.linspace(action_low, action_high, action_bins)
        self.random_state = random_state
        self.exploration_scale = exploration_scale

        self.rng = np.random.default_rng(random_state)
        self.X_buffer = []
        self.y_buffer = []
        self.models = []
        self.fitted_model_indices = []
        self.update_counter = 0
        self.dim_x = None

    @property
    def is_fitted(self):
        return len(self.fitted_model_indices) > 0

    def _features(self, context, action):
        context = np.asarray(context, dtype=float).ravel()
        return np.concatenate([context, [float(action)]])

    def _candidate_matrix(self, context, actions):
        context = np.asarray(context, dtype=float).ravel()
        actions = np.asarray(actions, dtype=float).ravel()
        context_block = np.tile(context, (len(actions), 1))
        return np.column_stack([context_block, actions])

    def select_action(self, context, candidate_actions=None):
        if self.dim_x is None:
            self.dim_x = len(context)

        if candidate_actions is None:
            actions = self.actions
        else:
            actions = np.asarray(candidate_actions, dtype=float)
            if len(actions) == 0:
                actions = self.actions

        if not self.is_fitted or len(self.X_buffer) < self.min_samples:
            return float(self.rng.choice(actions))

        model_idx = int(self.rng.choice(self.fitted_model_indices))
        X = self._candidate_matrix(context, actions)
        try:
            preds = self.models[model_idx].predict(X)
        except Exception:
            return float(self.rng.choice(actions))
        return float(actions[np.argmax(preds)])

    def update(self, context, action, reward):
        if not np.isfinite(reward):
            return
        if self.dim_x is None:
            self.dim_x = len(context)

        self.X_buffer.append(self._features(context, action))
        self.y_buffer.append(float(reward))
        self.update_counter += 1

        should_fit = (
            len(self.X_buffer) >= self.min_samples
            and (not self.is_fitted or self.update_counter % self.retrain_interval == 0)
        )
        if should_fit:
            self._fit_ensemble()

    def _fit_ensemble(self):
        X = np.asarray(self.X_buffer, dtype=float)
        y = np.asarray(self.y_buffer, dtype=float)
        n_samples = len(y)
        bootstrap_size = max(1, int(self.bootstrap_fraction * n_samples))

        previous_models = self.models
        previous_indices = self.fitted_model_indices
        fitted_models = []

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
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    model.fit(X[indices], y[indices])
            except Exception:
                continue

            fitted_models.append(model)

        if fitted_models:
            self.models = fitted_models
            self.fitted_model_indices = list(range(len(fitted_models)))
        else:
            self.models = previous_models
            self.fitted_model_indices = previous_indices
