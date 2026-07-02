"""A tiny numpy "policy LM" that emits a two-token completion per prompt.

Architecture: one-hot prompt -> tanh hidden layer -> one softmax head per
output position. The log-probability of a completion is the sum of the
per-token categorical log-probs, mirroring how token log-probs are summed
in an autoregressive language model.
"""

import numpy as np

from task import ANSWER_LEN, NUM_DIGITS


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class Policy:
    def __init__(self, input_dim=2 * NUM_DIGITS, hidden=64, seed=0):
        rng = np.random.default_rng(seed)
        self.hidden = hidden
        self.params = {
            "W1": rng.normal(0.0, 0.1, (hidden, input_dim)),
            "b1": np.zeros(hidden),
        }
        for t in range(ANSWER_LEN):
            self.params[f"W2_{t}"] = rng.normal(0.0, 0.1, (NUM_DIGITS, hidden))
            self.params[f"b2_{t}"] = np.zeros(NUM_DIGITS)

    @staticmethod
    def forward_with(params, X):
        """Forward pass with an explicit parameter dict (used for the frozen
        reference policy as well as the live one).

        X: (B, input_dim). Returns (H, [probs_t]) where probs_t is (B, 10).
        """
        H = np.tanh(X @ params["W1"].T + params["b1"])
        probs = [
            softmax(H @ params[f"W2_{t}"].T + params[f"b2_{t}"])
            for t in range(ANSWER_LEN)
        ]
        return H, probs

    def forward(self, X):
        return self.forward_with(self.params, X)

    def sample(self, X, rng):
        """Sample one completion per row of X. Returns (B, ANSWER_LEN) ints."""
        _, probs = self.forward(X)
        B = X.shape[0]
        out = np.zeros((B, ANSWER_LEN), dtype=int)
        for t in range(ANSWER_LEN):
            cum = probs[t].cumsum(axis=1)
            u = rng.random((B, 1))
            out[:, t] = (u < cum).argmax(axis=1)
        return out

    def greedy(self, X):
        """Deterministic argmax decoding, used for evaluation."""
        _, probs = self.forward(X)
        return np.stack([p.argmax(axis=1) for p in probs], axis=1)

    def snapshot(self):
        """Deep copy of parameters (frozen reference policy for the KL term)."""
        return {k: v.copy() for k, v in self.params.items()}


class Adam:
    """Minimal Adam optimizer over a dict of numpy arrays."""

    def __init__(self, params, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mhat = self.m[k] / (1 - self.b1 ** self.t)
            vhat = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mhat / (np.sqrt(vhat) + self.eps)
