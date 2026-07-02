"""Train a tiny policy with GRPO and verifiable rewards.

Usage:
    python train.py                 # default settings
    python train.py --iters 400 --group-size 8 --beta 0.02 --plot
"""

import argparse

import numpy as np

from grpo import GRPOTrainer
from policy import Policy
from task import all_prompts, encode_prompt, is_exact, target_digits


def evaluate(policy):
    """Greedy exact-match accuracy over all 100 prompts."""
    prompts = all_prompts()
    X = np.stack([encode_prompt(a, b) for a, b in prompts])
    preds = policy.greedy(X)
    correct = sum(is_exact(a, b, preds[i]) for i, (a, b) in enumerate(prompts))
    return correct / len(prompts)


def show_samples(policy, n=6, seed=1):
    rng = np.random.default_rng(seed)
    prompts = all_prompts()
    picks = rng.choice(len(prompts), size=n, replace=False)
    X = np.stack([encode_prompt(*prompts[i]) for i in picks])
    preds = policy.greedy(X)
    print("\nGreedy completions from the trained policy:")
    for row, i in enumerate(picks):
        a, b = prompts[i]
        tens, units = target_digits(a, b)
        got = f"{preds[row][0]}{preds[row][1]}"
        want = f"{tens}{units}"
        mark = "OK " if got == want else "MISS"
        print(f"  [{mark}] {a} + {b} -> model says {got} (truth {want})")


def main():
    ap = argparse.ArgumentParser(description="GRPO with verifiable rewards (numpy)")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--beta", type=float, default=0.02, help="KL penalty weight")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", action="store_true", help="save grpo_training.png")
    args = ap.parse_args()

    policy = Policy(hidden=args.hidden, seed=args.seed)
    trainer = GRPOTrainer(
        policy,
        group_size=args.group_size,
        beta=args.beta,
        lr=args.lr,
        seed=args.seed,
    )

    print(f"initial greedy accuracy: {evaluate(policy):.2%}")
    history = {"iter": [], "reward": [], "accuracy": [], "kl": []}

    for it in range(1, args.iters + 1):
        mean_reward, mean_kl = trainer.train_step()
        if it == 1 or it % 10 == 0:
            acc = evaluate(policy)
            history["iter"].append(it)
            history["reward"].append(mean_reward)
            history["accuracy"].append(acc)
            history["kl"].append(mean_kl)
            print(
                f"iter {it:4d} | mean reward {mean_reward:.3f} "
                f"| greedy accuracy {acc:.2%} | KL(pi||ref) {mean_kl:.4f}"
            )

    show_samples(policy)

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
        axes[0].plot(history["iter"], history["reward"])
        axes[0].set_title("Mean verifiable reward")
        axes[1].plot(history["iter"], history["accuracy"])
        axes[1].set_title("Greedy exact-match accuracy")
        axes[2].plot(history["iter"], history["kl"])
        axes[2].set_title("KL(policy || reference)")
        for ax in axes:
            ax.set_xlabel("iteration")
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("grpo_training.png", dpi=120)
        print("\nSaved learning curves to grpo_training.png")


if __name__ == "__main__":
    main()
