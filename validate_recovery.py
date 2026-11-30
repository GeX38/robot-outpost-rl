"""Evaluate an RGB checkpoint on a set of public episode seeds."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from env.gym_wrapper import RobotAlienGarden
from recovery.policy import RGBPolicy


def evaluate(policy, seeds):
    env = RobotAlienGarden()
    scores = []
    try:
        for seed in seeds:
            policy.reset()
            observation, _ = env.reset(seed=int(seed))
            score = 0
            while True:
                observation, reward, terminal, truncated, _ = env.step(
                    policy.act(observation)
                )
                score += reward
                if terminal or truncated:
                    scores.append(score)
                    break
    finally:
        env.close()
    return np.asarray(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--first-seed", type=int, default=200_000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--scores", type=Path, help="Write one return per episode seed as CSV."
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    torch.set_num_threads(1)
    seeds = range(args.first_seed, args.first_seed + args.episodes)
    scores = evaluate(RGBPolicy(args.checkpoint, args.device), seeds)
    print(
        f"Episodes: {len(scores)}\nMean return: {scores.mean():.2f}/100\nPerfect episodes: {(scores == 100).sum()}/{len(scores)}"
    )
    if args.scores:
        args.scores.parent.mkdir(parents=True, exist_ok=True)
        with args.scores.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("episode_seed", "return"))
            writer.writerows(zip(seeds, scores))


if __name__ == "__main__":
    main()
