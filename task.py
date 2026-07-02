"""Verifiable task: single-digit addition with an exact-match verifier.

Prompts are pairs (a, b) with a, b in [0, 9]. A completion is a two-token,
zero-padded answer such as (0, 7) for "07" or (1, 5) for "15". The verifier
awards partial credit per correct digit, so the reward stays fully checkable
(no learned reward model) while being dense enough for a tiny CPU demo to
learn quickly.
"""

import numpy as np

NUM_DIGITS = 10  # token vocabulary: digits 0-9
ANSWER_LEN = 2   # completions are 2 tokens (zero-padded sum)


def all_prompts():
    """Return every (a, b) prompt in the task distribution (100 total)."""
    return [(a, b) for a in range(NUM_DIGITS) for b in range(NUM_DIGITS)]


def encode_prompt(a, b):
    """One-hot encode a prompt into a (20,) float vector."""
    x = np.zeros(2 * NUM_DIGITS, dtype=np.float64)
    x[a] = 1.0
    x[NUM_DIGITS + b] = 1.0
    return x


def target_digits(a, b):
    """The correct zero-padded answer digits for a + b."""
    s = a + b
    return (s // 10, s % 10)


def verify(a, b, completion):
    """Programmatic verifier: +0.5 per correct digit, 1.0 for exact match.

    This is the whole 'reward model'. It is a deterministic check against
    ground truth, so it cannot be reward-hacked the way a learned reward
    model can.
    """
    tens, units = target_digits(a, b)
    reward = 0.0
    if completion[0] == tens:
        reward += 0.5
    if completion[1] == units:
        reward += 0.5
    return reward


def is_exact(a, b, completion):
    """True when the completion is the exactly correct answer."""
    tens, units = target_digits(a, b)
    return completion[0] == tens and completion[1] == units
