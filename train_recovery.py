"""Train RecoveryNet from RGB frames."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from env.gym_wrapper import RobotAlienGarden
from recovery.model import LaneQ
from recovery.replay import NStep, Replay
from recovery.vision import Vision
from train import device


def batch(obs, dev):
    return tuple(
        torch.as_tensor(np.stack([getattr(o, k) for o in obs]), device=dev)
        for k in ("tiles", "hud", "actions")
    )


def masked_q(model, tiles, hud, actions):
    return model(tiles, hud).masked_fill(actions < 0, -torch.inf)


@torch.inference_mode()
def greedy(model, obs, dev):
    return int(masked_q(model, *batch([obs], dev)).argmax(1).item())


@torch.inference_mode()
def evaluate(model, seeds, compact, history, dev):
    env = RobotAlienGarden()
    vis = Vision(compact, history)
    scores = []
    model.eval()
    for seed in seeds:
        vis.reset()
        frame, _ = env.reset(seed=int(seed))
        obs = vis(frame)
        score = 0.0
        while True:
            a = greedy(model, obs, dev)
            frame, r, term, trunc, _ = env.step(int(obs.actions[a]))
            score += r
            if term or trunc:
                break
            obs = vis(frame)
        scores.append(score)
    model.train()
    env.close()
    return np.array(scores)


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    dev = device()
    rng = np.random.default_rng(args.seed)
    compact = not args.full_actions
    history = not args.no_history
    model = LaneQ(compact, args.width).to(dev)
    target = LaneQ(compact, args.width).to(dev)
    target.load_state_dict(model.state_dict())
    target.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    replay = Replay(args.buffer, 21 if compact else 101, rng, args.alpha)
    nstep = NStep(args.n_step, args.gamma)
    env = RobotAlienGarden()
    vis = Vision(compact, history)
    frame, _ = env.reset(seed=args.seed)
    obs = vis(frame)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )
    started = time.monotonic()
    best = -1.0
    updates = 0
    with (args.output / "training.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("steps", "validation_mean_survival", "validation_win_rate"))
        for step in range(1, args.total_steps + 1):
            eps = max(
                args.eps_final, 1 - (1 - args.eps_final) * (step - 1) / args.eps_decay
            )
            if rng.random() < eps:
                valid = np.flatnonzero(obs.actions >= 0)
                if rng.random() < args.prior_mix:
                    w = obs.prior[valid]
                    a = int(rng.choice(valid, p=w / w.sum()))
                else:
                    a = int(rng.choice(valid))
            else:
                a = greedy(model, obs, dev)
            frame, r, term, trunc, _ = env.step(int(obs.actions[a]))
            nxt = vis(frame)
            for tr in nstep.push(obs, a, r, nxt, term, trunc):
                replay.add(tr)
            if term or trunc:
                vis.reset()
                frame, _ = env.reset()
                obs = vis(frame)
            else:
                obs = nxt
            if (
                step >= args.learning_starts
                and len(replay) >= args.batch
                and step % args.train_every == 0
            ):
                for _ in range(args.gradient_steps):
                    samples, idx, weights = replay.sample(
                        args.batch, min(1.0, 0.4 + 0.6 * step / args.total_steps)
                    )
                    states, actions, returns, next_states, discounts = zip(*samples)
                    x, h, _ = batch(states, dev)
                    nx, nh, mask = batch(next_states, dev)
                    a_t = torch.as_tensor(actions, dtype=torch.long, device=dev)
                    r_t = torch.as_tensor(returns, dtype=torch.float32, device=dev)
                    d_t = torch.as_tensor(discounts, dtype=torch.float32, device=dev)
                    with torch.no_grad():
                        # Double DQN: select with online network, evaluate with target.
                        na = masked_q(model, nx, nh, mask).argmax(1)
                        y = r_t + d_t * target(nx, nh).gather(1, na[:, None]).squeeze(1)
                    q = model(x, h).gather(1, a_t[:, None]).squeeze(1)
                    td = y - q
                    loss = (
                        F.smooth_l1_loss(q, y, reduction="none")
                        * torch.as_tensor(weights, device=dev)
                    ).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                    opt.step()
                    replay.update(idx, td.detach().cpu().numpy())
                    updates += 1
                    if updates % args.target_updates == 0:
                        target.load_state_dict(model.state_dict())
            if step % args.eval_every == 0 or step == args.total_steps:
                scores = evaluate(
                    model,
                    range(100000, 100000 + args.eval_episodes),
                    compact,
                    history,
                    dev,
                )
                row = (step, float(scores.mean()), float((scores == 100).mean()))
                writer.writerow(row)
                file.flush()
                print(
                    f"steps={step} mean_return={row[1]:.2f} win_rate={row[2]:.1%} "
                    f"updates={updates} elapsed={time.monotonic() - started:.1f}s",
                    flush=True,
                )
                ckpt = {
                    "model": model.state_dict(),
                    "compact": compact,
                    "history": history,
                    "width": args.width,
                    "steps": step,
                    "seed": args.seed,
                }
                torch.save(ckpt, args.output / f"checkpoint_{step:06d}.pt")
                if row[1] > best:
                    best = row[1]
                    torch.save(ckpt, args.output / "best.pt")
                torch.save(ckpt, args.output / "checkpoint.pt")
    env.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--total-steps",
        type=int,
        choices=range(1, 100001),
        metavar="1..100000",
        default=100000,
    )
    p.add_argument("--eval-every", type=int, default=10000)
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--buffer", type=int, default=50000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--n-step", type=int, default=5)
    p.add_argument("--alpha", type=float, default=0.6)
    p.add_argument("--learning-starts", type=int, default=1000)
    p.add_argument("--train-every", type=int, default=2)
    p.add_argument("--gradient-steps", type=int, default=2)
    p.add_argument("--target-updates", type=int, default=500)
    p.add_argument("--eps-decay", type=int, default=40000)
    p.add_argument("--eps-final", type=float, default=0.05)
    p.add_argument("--prior-mix", type=float, default=0.7)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--full-actions", action="store_true")
    p.add_argument("--no-history", action="store_true")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
