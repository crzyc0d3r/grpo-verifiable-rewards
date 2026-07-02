"""Group Relative Policy Optimization (GRPO) with a programmatic verifier.

The three ingredients that distinguish GRPO from PPO-style RLHF:

1. No learned reward model. Rewards come from `task.verify`, a deterministic
   checker, so the reward signal is exact and cannot be gamed.
2. No critic / value network. For each prompt we sample a *group* of G
   completions and use the group's own reward statistics as the baseline:
       A_i = (r_i - mean(r_group)) / (std(r_group) + eps)
3. A KL penalty against a frozen reference policy keeps the fine-tuned
   policy from drifting arbitrarily far from where it started.

Everything is implemented with explicit numpy math, including the backward
pass, so every gradient in the objective is visible.
"""

import numpy as np

from policy import Adam, softmax
from task import ANSWER_LEN, all_prompts, encode_prompt, verify


class GRPOTrainer:
    def __init__(self, policy, group_size=8, beta=0.02, lr=0.01, seed=0):
        self.policy = policy
        self.ref = policy.snapshot()  # frozen reference for the KL penalty
        self.group_size = group_size
        self.beta = beta
        self.opt = Adam(policy.params, lr=lr)
        self.rng = np.random.default_rng(seed)
        self.prompts = all_prompts()
        self.X_unique = np.stack([encode_prompt(a, b) for a, b in self.prompts])

    def train_step(self):
        """One GRPO iteration over the full prompt set.

        Returns (mean_reward, mean_kl) for logging.
        """
        P, G = len(self.prompts), self.group_size

        # 1) Roll out a group of G completions per prompt.
        X = np.repeat(self.X_unique, G, axis=0)          # (P*G, D)
        completions = self.policy.sample(X, self.rng)    # (P*G, T)

        # 2) Score every completion with the verifier (no reward model).
        rewards = np.array(
            [verify(*self.prompts[i // G], completions[i]) for i in range(P * G)]
        )

        # 3) Group-relative advantages: each group is its own baseline,
        #    which is what makes the critic unnecessary.
        r = rewards.reshape(P, G)
        adv = (r - r.mean(axis=1, keepdims=True)) / (r.std(axis=1, keepdims=True) + 1e-6)
        A = adv.reshape(P * G)

        # 4) Policy-gradient + KL-penalty update.
        grads, mean_kl = self._compute_grads(X, completions, A)
        self.opt.step(self.policy.params, grads)
        return rewards.mean(), mean_kl

    def _compute_grads(self, X, completions, A):
        """Manual backward pass for:

            L = -(1/N) sum_n A_n * log pi(o_n | q_n)
                + (beta/N) sum_n KL(pi(.|q_n) || pi_ref(.|q_n))
        """
        N = X.shape[0]
        p = self.policy.params

        H = np.tanh(X @ p["W1"].T + p["b1"])
        Href = np.tanh(X @ self.ref["W1"].T + self.ref["b1"])

        grads = {k: np.zeros_like(v) for k, v in p.items()}
        dH = np.zeros_like(H)
        total_kl = 0.0

        for t in range(ANSWER_LEN):
            z = H @ p[f"W2_{t}"].T + p[f"b2_{t}"]
            probs = softmax(z)
            zref = Href @ self.ref[f"W2_{t}"].T + self.ref[f"b2_{t}"]
            pref = softmax(zref)

            onehot = np.zeros_like(probs)
            onehot[np.arange(N), completions[:, t]] = 1.0

            # d/dz of -(A/N) * log p[sampled] is -(A/N) * (onehot - p)
            dz = -(A[:, None] / N) * (onehot - probs)

            # KL(pi || pi_ref) term: grad_z KL = p * (d - KL) with
            # d = log p - log p_ref (the softmax-Jacobian result).
            d = np.log(probs + 1e-12) - np.log(pref + 1e-12)
            kl = (probs * d).sum(axis=1)  # (N,)
            total_kl += kl.mean()
            dz += (self.beta / N) * probs * (d - kl[:, None])

            grads[f"W2_{t}"] += dz.T @ H
            grads[f"b2_{t}"] += dz.sum(axis=0)
            dH += dz @ p[f"W2_{t}"]

        # Backprop through the shared tanh trunk.
        dpre = dH * (1.0 - H * H)
        grads["W1"] += dpre.T @ X
        grads["b1"] += dpre.sum(axis=0)
        return grads, total_kl / ANSWER_LEN
