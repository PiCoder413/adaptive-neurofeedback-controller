"""Random Fourier feature Thompson-sampling controller."""

import numpy as np


class RFFThompsonBandit:
    def __init__(self, n_features=100, kernel_type='rational_quadratic',
                 lengthscale=0.5426, alpha_rq=1.0, nu_matern=1.5,
                 prior_var=1.0, noise_var=0.1, exploration_scale=1.0,
                 action_low=-0.70, action_high=0.50, action_bins=50,
                 random_state=None):
        self.n_features = n_features
        self.kernel_type = kernel_type.lower()
        self.lengthscale = lengthscale
        self.alpha_rq = alpha_rq
        self.nu_matern = nu_matern
        self.prior_var = prior_var
        self.noise_var = noise_var
        self.exploration_scale = exploration_scale
        self.actions = np.linspace(action_low, action_high, action_bins)
        self.rng = None
        self.set_random_state(random_state)
        self.W = self.b = self.mu = self.Sigma = self.dim_x = None

    def set_random_state(self, random_state):
        if random_state is None:
            self.rng = None
        elif isinstance(random_state, np.random.Generator):
            self.rng = random_state
        else:
            self.rng = np.random.default_rng(random_state)

    def _normal(self, loc=0.0, scale=1.0, size=None):
        if self.rng is None:
            return np.random.normal(loc, scale, size=size)
        return self.rng.normal(loc, scale, size=size)

    def _gamma(self, shape, scale=1.0, size=None):
        if self.rng is None:
            return np.random.gamma(shape=shape, scale=scale, size=size)
        return self.rng.gamma(shape=shape, scale=scale, size=size)

    def _uniform(self, low=0.0, high=1.0, size=None):
        if self.rng is None:
            return np.random.uniform(low, high, size=size)
        return self.rng.uniform(low, high, size=size)

    def _standard_normal(self, size=None):
        if self.rng is None:
            if size is None:
                return np.random.randn()
            return np.random.randn(*size) if isinstance(size, tuple) else np.random.randn(size)
        return self.rng.standard_normal(size=size)

    def _sample_weights(self, d):
        if self.kernel_type == 'rbf':
            self.W = self._normal(0, 1 / self.lengthscale, size=(self.n_features, d))
        elif self.kernel_type == 'rational_quadratic':
            tau = self._gamma(
                shape=self.alpha_rq,
                scale=1 / (self.alpha_rq * self.lengthscale ** 2),
                size=self.n_features,
            )
            self.W = self._normal(0, np.sqrt(tau[:, None]), size=(self.n_features, d))
        elif self.kernel_type == 'matern':
            z = self._normal(0, 1, size=(self.n_features, d))
            v = self._gamma(shape=self.nu_matern, scale=2, size=self.n_features)
            u = z * np.sqrt(2 * self.nu_matern / v[:, None])
            self.W = (self.lengthscale / np.sqrt(2 * self.nu_matern)) * u
        else:
            raise ValueError(f"Unknown kernel: {self.kernel_type}")
        self.b = self._uniform(0, 2 * np.pi, size=self.n_features)

    def _initialize(self, dim_x):
        self.dim_x = dim_x
        self._sample_weights(dim_x + 1)
        self.mu = np.zeros(self.n_features)
        self.Sigma = self.prior_var * np.eye(self.n_features)

    def _phi(self, z):
        return np.sqrt(2 / self.n_features) * np.cos(self.W @ z + self.b)

    def _phi_batch(self, Z):
        return np.sqrt(2 / self.n_features) * np.cos(Z @ self.W.T + self.b)

    def select_action(self, context, candidate_actions=None):
        if self.W is None:
            self._initialize(len(context))

        if candidate_actions is None:
            actions = self.actions
        else:
            actions = np.asarray(candidate_actions, dtype=float)
            if len(actions) == 0:
                actions = self.actions

        Z = np.column_stack([np.tile(context, (len(actions), 1)), actions])
        Phi = self._phi_batch(Z)
        cov = self.exploration_scale * self.Sigma + 1e-9 * np.eye(self.n_features)
        L = np.linalg.cholesky(cov)
        w_tilde = self.mu + L @ self._standard_normal(self.n_features)
        return actions[np.argmax(Phi @ w_tilde)]

    def update(self, context, action, reward):
        if self.W is None:
            self._initialize(len(context))

        z = np.concatenate([context, [action]])
        phi = self._phi(z)
        v = self.Sigma @ phi
        denom = self.noise_var + phi @ v
        self.Sigma -= np.outer(v, v) / denom
        self.Sigma = (self.Sigma + self.Sigma.T) / 2
        self.mu += v * (reward - phi @ self.mu) / denom
