"""Train and evaluate Double DQN on RGB tile features."""

import argparse
import csv
import json
import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from env.gym_wrapper import RobotAlienGarden
from recovery.replay import NStep, Replay
from recovery.tiles import BoardPixels, QValues, greedy
from train import device


@torch.inference_mode()
def evaluate(model, pixels, seeds):
    env = RobotAlienGarden()
    model_device = next(model.parameters()).device
    scores = []
    for seed in seeds:
        frame, _ = env.reset(seed=seed)
        total = 0
        while True:
            action = greedy(model, *pixels.encode(frame), model_device)
            frame, reward, terminated, truncated, _ = env.step(action)
            total += reward
            if terminated or truncated:
                scores.append(total)
                break
    return np.asarray(scores)


def exploration_weights(features, mask):
    board = features[:-2].reshape(5, 7, 7)
    generators = board[:, :5, 0]
    shooters = board[:, :5, 1].sum(axis=1)
    enemy = board[:, :, 3] > 0.5
    near_enemy = enemy[:, :5].any(axis=1)
    threat = enemy.any(axis=1)
    nearest = np.where(enemy, np.arange(7), 7).min(axis=1)
    cols = np.arange(5)[None, :]
    can_shoot = cols < nearest[:, None]

    generator_need = 5.0 / (1 + generators.sum())
    generator_need *= 0.2 if features[-1] > 0.85 else 1.0
    generator = generator_need * np.broadcast_to([0.5, 2, 2, 1, 0.5], (5, 5))
    generator = generator * np.where(threat[:, None], 0.2, 1.0)
    shooter = (6 / (1 + shooters))[:, None] * np.array([2.5, 1.8, 0.8, 0.4, 0.2])
    shooter *= np.where(threat[:, None], 2.5, 1.0)
    shooter *= np.where(can_shoot, 1.0, 0.05)
    blocker = np.where(near_enemy[:, None] & (cols <= nearest[:, None]), 1.2, 0.08)
    removal = np.full((5, 5), 0.08)
    removal += (generators * (board[:, :5, 5] < 0.35)) * 0.3
    weights = np.concatenate(
        ([3.0], generator.ravel(), shooter.ravel(), blocker.ravel(), removal.ravel())
    )
    return weights[mask]


def update(online, target, optimizer, replay, model_device, step, total_steps):
    if isinstance(replay, Replay):
        samples, indices, weights = replay.sample(64, 0.4 + 0.6 * step / total_steps)
    else:
        samples = random.sample(replay, 64)
        weights = np.ones(64, dtype=np.float32)
    states, actions, rewards, next_states, next_masks, discounts = [
        torch.as_tensor(np.stack(column), device=model_device)
        for column in zip(*samples)
    ]
    with torch.no_grad():
        best = (
            online(next_states)
            .masked_fill(~next_masks, -torch.inf)
            .argmax(dim=1, keepdim=True)
        )
        bootstrap = target(next_states).gather(1, best).squeeze(1)
        expected = rewards + discounts * bootstrap
    current = online(states).gather(1, actions[:, None]).squeeze(1)
    loss = (
        F.smooth_l1_loss(current, expected, reduction="none")
        * torch.as_tensor(weights, device=model_device)
    ).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(online.parameters(), 10)
    optimizer.step()
    if isinstance(replay, Replay):
        replay.update(indices, (expected - current).detach().cpu().numpy())


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model_device = device()
    pixels = BoardPixels(use_mask=not args.no_mask)
    env = RobotAlienGarden()
    online = QValues().to(model_device)
    target = QValues().to(model_device)
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.AdamW(online.parameters(), lr=3e-4, weight_decay=0)
    rng = np.random.default_rng(args.seed)
    replay = (
        Replay(30_000, 101, rng, alpha=0.35)
        if args.prioritized
        else deque(maxlen=30_000)
    )
    append = replay.add if args.prioritized else replay.append
    nstep = NStep(args.n_step, gamma=0.99)
    state, mask = pixels.encode(env.reset(seed=args.seed)[0])
    args.output.mkdir(parents=True, exist_ok=True)
    config = vars(args) | {"eval_every": 10_000}
    (args.output / "config.json").write_text(
        json.dumps(config, default=str, indent=2) + "\n"
    )
    checkpoint = online.state_dict()
    if args.no_mask:
        checkpoint = {"model": checkpoint, "rgb_mask": False}
    best_mean = -np.inf
    updates = 0
    with (args.output / "training.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("steps", "validation_mean_survival", "validation_win_rate"))
        for step in range(1, args.total_steps + 1):
            epsilon = max(
                args.min_epsilon,
                1 - (1 - args.min_epsilon) * (step - 1) / args.epsilon_decay,
            )
            if random.random() < epsilon:
                valid_actions = np.flatnonzero(mask)
                if args.guidance and rng.random() < args.guidance:
                    weights = exploration_weights(state, mask)
                    action = int(rng.choice(valid_actions, p=weights / weights.sum()))
                else:
                    action = int(random.choice(valid_actions))
            else:
                action = greedy(online, state, mask, model_device)
            frame, reward, terminated, truncated, _ = env.step(action)
            next_state, next_mask = pixels.encode(frame)
            done = terminated or truncated
            for first_state, first_action, total, successor, discount in nstep.push(
                state,
                action,
                reward / 10,
                (next_state, next_mask),
                terminated,
                truncated,
            ):
                features, available = successor
                append(
                    (
                        first_state,
                        first_action,
                        np.float32(total),
                        features,
                        available,
                        np.float32(discount),
                    )
                )
            state, mask = (
                pixels.encode(env.reset()[0]) if done else (next_state, next_mask)
            )
            if step > 1000 and step % args.train_every == 0:
                update(
                    online,
                    target,
                    optimizer,
                    replay,
                    model_device,
                    step,
                    args.total_steps,
                )
                updates += 1
                if step % 500 == 0:
                    target.load_state_dict(online.state_dict())
            if step % 10_000 == 0 or step == args.total_steps:
                scores = evaluate(
                    online, pixels, range(100000, 100000 + args.eval_episodes)
                )
                row = step, scores.mean(), (scores == 100).mean()
                writer.writerow(row)
                file.flush()
                print(
                    f"steps={step} mean_return={row[1]:.2f} "
                    f"win_rate={row[2]:.1%} updates={updates}",
                    flush=True,
                )
                torch.save(checkpoint, args.output / f"checkpoint_{step:06d}.pt")
                if row[1] > best_mean:
                    best_mean = row[1]
                    torch.save(checkpoint, args.output / "best.pt")
    torch.save(checkpoint, args.output / "checkpoint.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--total-steps",
        type=int,
        choices=range(1, 100001),
        metavar="1..100000",
        default=100_000,
    )
    parser.add_argument("--output", type=Path, default=Path("runs/guided/s1"))
    parser.add_argument("--no-mask", action="store_true")
    parser.add_argument("--guidance", type=float, default=0.75)
    parser.add_argument("--prioritized", action="store_true")
    parser.add_argument("--train-every", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--n-step", type=int, choices=range(1, 33), default=8)
    parser.add_argument("--min-epsilon", type=float, default=0.10)
    parser.add_argument("--epsilon-decay", type=int, default=30_000)
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--evaluation-start", type=int, default=200_000)
    parser.add_argument("--evaluation-episodes", type=int, default=1000)
    args = parser.parse_args()
    if not 0 <= args.guidance <= 1 or not 0 <= args.min_epsilon <= 1:
        parser.error("--guidance and --min-epsilon must be in [0, 1]")
    if min(args.epsilon_decay, args.eval_episodes, args.evaluation_episodes) < 1:
        parser.error("decay and episode counts must be positive")
    if args.no_mask and args.guidance:
        parser.error("--no-mask requires --guidance 0")
    torch.set_num_threads(1)
    if args.evaluate is None:
        train(args)
    else:
        model = QValues()
        weights = torch.load(args.evaluate, map_location="cpu", weights_only=True)
        model.load_state_dict(weights.get("model", weights))
        model.eval()
        start = args.evaluation_start
        scores = evaluate(
            model,
            BoardPixels(use_mask=weights.get("rgb_mask", True)),
            range(start, start + args.evaluation_episodes),
        )
        print(f"Episodes: {len(scores)}")
        print(f"Mean return: {scores.mean():.2f}/100")
        print(f"Wins: {(scores == 100).sum()}/{len(scores)}")


if __name__ == "__main__":
    main()
