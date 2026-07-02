# grpo-verifiable-rewards

A from-scratch, CPU-only implementation of **GRPO (Group Relative Policy
Optimization) with verifiable rewards** — the post-training recipe behind
DeepSeek-R1 and most recent reasoning models — written in plain numpy on a
deliberately tiny task so every moving part of the algorithm is inspectable.

## What it does and why

Classic RLHF needs four models in memory at once: the policy, a frozen
reference, a *learned* reward model, and a critic (value network). GRPO with
verifiable rewards collapses that to two:

- **The reward model is replaced by a verifier.** When correctness is
  programmatically checkable (math, code, formal logic), a deterministic
  checker gives an exact reward signal that cannot be reward-hacked.
- **The critic is replaced by group statistics.** For each prompt, sample a
  *group* of G completions and normalize each completion's reward against
  the group's mean and standard deviation:

  `A_i = (r_i - mean(r_group)) / (std(r_group) + eps)`

  Because rewards from a verifier are cheap, sampling extra completions is
  far cheaper than training and running a value network.
- **A KL penalty** against the frozen initial policy keeps the update from
  wandering too far from the starting distribution.

Here the "LLM" is a two-headed numpy MLP that answers single-digit addition
prompts (`3 + 9 -> "12"`), and the verifier simply checks the digits. The
policy starts at ~1% exact-match accuracy and climbs to ~100% purely from
verifier feedback — no supervised answer demonstrations, no reward model,
no critic. The same objective, scaled up (e.g., with
[Unsloth](https://github.com/unslothai/unsloth) or
[TRL's GRPOTrainer](https://github.com/huggingface/trl)), is how models are
fine-tuned to solve real math problems.

Reference: [DeepSeekMath, the paper that introduced GRPO
(arXiv:2402.03300)](https://arxiv.org/abs/2402.03300) and the
[DeepSeek-R1 report (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948).

## Code map

| File | Responsibility |
|---|---|
| `task.py` | The verifiable task: addition prompts, one-hot encoding, and `verify()` — the deterministic reward function that replaces a learned reward model. |
| `policy.py` | Tiny numpy policy network (shared tanh trunk + one softmax head per output token), sampling/greedy decoding, parameter snapshots, and a minimal Adam optimizer. |
| `grpo.py` | The GRPO trainer: group rollouts, group-relative advantage computation, KL penalty vs. the frozen reference, and the fully manual backward pass. |
| `train.py` | CLI entry point: training loop, accuracy evaluation, sample printout, optional matplotlib learning curves. |
| `requirements.txt` | numpy (+ matplotlib only for `--plot`). |

## Architecture

```mermaid
flowchart LR
    P[Prompt set<br/>a + b] --> S[Sample G completions<br/>per prompt]
    PI[Policy pi_theta] --> S
    S --> V[Verifier<br/>digit-exact check]
    V --> R[Rewards r_1..r_G]
    R --> GA[Group-relative advantages<br/>normalize within each group]
    GA --> L[GRPO objective<br/>-A * log pi + beta * KL]
    REF[Frozen reference policy] --> L
    L --> U[Adam update] --> PI
```

## Run it

```bash
pip install -r requirements.txt
python train.py                # trains in seconds on CPU
python train.py --plot         # also saves grpo_training.png
python train.py --beta 0.0     # ablate the KL penalty
python train.py --group-size 2 # starve the group baseline and watch it struggle
```

Expected output: mean reward rising from ~0.10 toward 1.0 and greedy
exact-match accuracy reaching ~100% within a few hundred iterations.

## Notes / deliberate simplifications

- One gradient step per batch of rollouts, so the PPO-style clipped ratio is
  identically 1 and is omitted; the objective reduces to the policy-gradient
  term plus the KL penalty (this matches GRPO's single-update regime).
- The completion has a fixed length of two tokens, which keeps the math
  readable; length-bias issues that appear with variable-length completions
  are discussed in the GRPO literature (e.g., Dr. GRPO) but are out of scope
  for this demo.
