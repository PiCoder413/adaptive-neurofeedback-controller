import numpy as np


class RFFThompsonBandit:
    def __init__(self, n_features=100, kernel_type='rational_quadratic',
                 lengthscale=0.5426, alpha_rq=1.0, nu_matern=1.5,
                 prior_var=1.0, noise_var=0.1, exploration_scale=1.0,
                 action_low=-0.70, action_high=0.50, action_bins=50):
        self.n_features = n_features
        self.kernel_type = kernel_type.lower()
        self.lengthscale = lengthscale
        self.alpha_rq = alpha_rq
        self.nu_matern = nu_matern
        self.prior_var = prior_var
        self.noise_var = noise_var
        self.exploration_scale = exploration_scale
        self.actions = np.linspace(action_low, action_high, action_bins)
        self.W = self.b = self.mu = self.Sigma = self.dim_x = None

    def _sample_weights(self, d):
        if self.kernel_type == 'rbf':
            self.W = np.random.normal(0, 1 / self.lengthscale, size=(self.n_features, d))
        elif self.kernel_type == 'rational_quadratic':
            tau = np.random.gamma(
                shape=self.alpha_rq,
                scale=1 / (self.alpha_rq * self.lengthscale ** 2),
                size=self.n_features,
            )
            self.W = np.random.normal(0, np.sqrt(tau[:, None]), size=(self.n_features, d))
        elif self.kernel_type == 'matern':
            z = np.random.normal(0, 1, size=(self.n_features, d))
            v = np.random.gamma(shape=self.nu_matern, scale=2, size=self.n_features)
            u = z * np.sqrt(2 * self.nu_matern / v[:, None])
            self.W = (self.lengthscale / np.sqrt(2 * self.nu_matern)) * u
        else:
            raise ValueError(f"Unknown kernel: {self.kernel_type}")
        self.b = np.random.uniform(0, 2 * np.pi, size=self.n_features)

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
        w_tilde = self.mu + L @ np.random.randn(self.n_features)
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
