"""Compare the RGB action mask with the simulator during random rollouts."""

import numpy as np

from env.gym_wrapper import RobotAlienGarden
from recovery.vision import Vision


def main():
    rng = np.random.default_rng(903)
    env = RobotAlienGarden()
    vis = Vision(False)
    n = fn = fp = total_valid = coins_bad = invalid = 0
    sizes = []
    scores = []
    for seed in range(30):
        frame, _ = env.reset(seed=seed)
        vis.reset()
        score = 0.0
        while True:
            o = vis(frame)
            pred = o.actions >= 0
            actual = env.game.legal()
            fn += int((~pred & actual).sum())
            fp += int((pred & ~actual).sum())
            total_valid += int(actual.sum())
            coins_bad += int(o.hud[:6].argmax() != env.game.coins)
            n += 1
            candidates = np.flatnonzero(pred)
            sizes.append(len(candidates))
            w = o.prior[candidates]
            a = int(rng.choice(candidates, p=w / w.sum()))
            invalid += int(not actual[a])
            frame, r, t, tr, _ = env.step(a)
            score += r
            if t or tr:
                scores.append(score)
                break
    env.close()
    print(
        {
            "frames": n,
            "coins_mismatch": coins_bad,
            "false_negative_actions": fn,
            "false_positive_actions": fp,
            "total_valid": total_valid,
            "sampled_invalid": invalid,
            "mean_candidates": float(np.mean(sizes)),
            "random_policy_mean": float(np.mean(scores)),
        }
    )


if __name__ == "__main__":
    main()
