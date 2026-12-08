"""Parameter-sharing IPPO with local actor and value inputs."""

import numpy as np

ACTION_SIZE = 3
SELF_SIZE = 18
EDGE_SIZE = 3
LOG_STD = -0.8


class Policy:
    def __init__(self, rng, architecture="gnn", agents=5, obstacle_rays=0):
        if architecture not in ("gnn", "mlp"):
            raise ValueError(f"Unknown architecture {architecture}")
        self.architecture = architecture
        self.edge_end = SELF_SIZE + EDGE_SIZE * (agents - 1)
        self.obs_size = self.edge_end + obstacle_rays
        self.local_size = SELF_SIZE + obstacle_rays
        input_size = self.local_size + 16 if architecture == "gnn" else self.obs_size
        self.weights = [
            rng.normal(0, 0.3 / np.sqrt(input_size), (input_size, 64)),
            np.zeros(64),
            rng.normal(0, 0.03 / np.sqrt(64), (64, ACTION_SIZE + 1)),
            np.zeros(ACTION_SIZE + 1),
        ]
        if architecture == "gnn":
            self.weights.extend([rng.normal(0, 0.5 / np.sqrt(EDGE_SIZE), (EDGE_SIZE, 16)), np.zeros(16)])
        self.first = [np.zeros_like(w) for w in self.weights]
        self.second = [np.zeros_like(w) for w in self.weights]
        self.iteration = 0

    def _encode(self, obs):
        if self.architecture == "mlp":
            return obs, None, None
        edges = obs[:, SELF_SIZE:self.edge_end].reshape(len(obs), -1, EDGE_SIZE)
        messages = np.tanh(edges @ self.weights[4] + self.weights[5])
        local = np.concatenate((obs[:, :SELF_SIZE], obs[:, self.edge_end:]), axis=1)
        return np.concatenate((local, messages.mean(axis=1)), axis=1), edges, messages

    def forward(self, obs):
        encoded, _, _ = self._encode(obs)
        return self._forward_encoded(encoded)

    def _forward_encoded(self, encoded):
        w1, b1, w2, b2 = self.weights[:4]
        hidden = np.tanh(encoded @ w1 + b1)
        output = hidden @ w2 + b2
        return hidden, output[:, :ACTION_SIZE], output[:, ACTION_SIZE]

    def act(self, obs, rng=None):
        _, mean, value = self.forward(obs)
        raw = mean if rng is None else mean + np.exp(LOG_STD) * rng.normal(size=mean.shape)
        return np.tanh(raw), raw, value, log_probability(raw, mean)

    def update(self, obs, raw, old_logp, advantage, target, rng):
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        losses = []
        for _ in range(4):
            order = rng.permutation(len(obs))
            for start in range(0, len(order), 256):
                ind = order[start:start + 256]
                local = obs[ind]
                encoded, edges, messages = self._encode(local)
                hidden, mean, value = self._forward_encoded(encoded)
                log_ratio = log_probability(raw[ind], mean) - old_logp[ind]
                ratio = np.exp(np.clip(log_ratio, -30, 30))
                adv = advantage[ind]
                clipped = ratio.clip(0.8, 1.2)
                active = ratio * adv <= clipped * adv
                actor = -(active * adv * ratio)[:, None] * (raw[ind] - mean) / np.exp(2 * LOG_STD)
                error = value - target[ind]
                output_gradient = np.column_stack((actor, 0.5 * error)) / len(ind)
                hidden_gradient = (output_gradient @ self.weights[2].T) * (1 - hidden**2)
                gradients = [
                    encoded.T @ hidden_gradient, hidden_gradient.sum(axis=0),
                    hidden.T @ output_gradient, output_gradient.sum(axis=0),
                ]
                if edges is not None:
                    aggregate_gradient = (hidden_gradient @ self.weights[0].T)[:, self.local_size:]
                    message_gradient = aggregate_gradient[:, None, :] * (1 - messages**2) / edges.shape[1]
                    gradients.extend([
                        np.einsum("bei,bej->ij", edges, message_gradient),
                        message_gradient.sum(axis=(0, 1)),
                    ])
                self._adam(gradients)
                losses.append([-np.minimum(ratio * adv, clipped * adv).mean(), (error**2).mean()])
        return np.mean(losses, axis=0).tolist()

    def _adam(self, gradients):
        self.iteration += 1
        norm = np.sqrt(sum(np.sum(g**2) for g in gradients))
        for i, gradient in enumerate(gradients):
            gradient = gradient * min(1.0, 0.5 / max(norm, 1e-12))
            self.first[i] = 0.9 * self.first[i] + 0.1 * gradient
            self.second[i] = 0.999 * self.second[i] + 0.001 * gradient**2
            first = self.first[i] / (1 - 0.9**self.iteration)
            second = self.second[i] / (1 - 0.999**self.iteration)
            self.weights[i] -= 0.0003 * first / (np.sqrt(second) + 1e-8)

    def save(self, path):
        np.savez(path, *self.weights)

    @classmethod
    def load(cls, path, architecture="gnn", agents=5, obstacle_rays=0):
        policy = cls(np.random.default_rng(0), architecture, agents, obstacle_rays)
        with np.load(path, allow_pickle=False) as data:
            weights = [data[f"arr_{i}"] for i in range(len(policy.weights))]
        for saved, expected in zip(weights, policy.weights, strict=True):
            if saved.shape != expected.shape or not np.isfinite(saved).all():
                raise ValueError(f"Invalid policy weights in {path}")
        policy.weights = weights
        return policy


def log_probability(raw, mean):
    # The tanh Jacobian cancels in the ratio for the same sampled action.
    return -0.5 * (((raw - mean) / np.exp(LOG_STD))**2).sum(axis=-1)
