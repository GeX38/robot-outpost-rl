"""Train agents and plot learning curves."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SEEDS = (1, 2, 3)
STEPS = np.arange(10_000, 100_001, 10_000)
ROOT = Path(__file__).resolve().parent
SCRIPTS = {
    "baseline": "train.py",
    "rgb_unmasked": "train_rgb.py",
    "rgb": "train_rgb.py",
    "compact_no_history": "train_recovery.py",
    "compact": "train_recovery.py",
    "recovery": "train_recovery.py",
}
STAGES = ("baseline", "rgb_unmasked", "rgb", "compact_no_history", "compact")


def complete(path):
    try:
        rows = np.loadtxt(path / "training.csv", delimiter=",", skiprows=1, ndmin=2)
    except (OSError, ValueError):
        return False
    return np.array_equal(rows[:, 0], STEPS) and (path / "checkpoint.pt").is_file()


def recovery_settings(args):
    return {
        "full_actions": args.full_actions,
        "no_history": args.no_history,
        "gradient_steps": args.gradient_steps,
        "train_every": args.train_every,
        "width": args.width,
        "threads": args.threads,
    }


def verify_existing(path, method, seed, args):
    config = json.loads((path / "config.json").read_text())
    expected = {
        "seed": seed,
        "total_steps": 100_000,
        "eval_every": 10_000,
        "eval_episodes": 50,
        **(
            recovery_settings(args)
            | {"no_history": method == "compact_no_history" or args.no_history}
            if SCRIPTS[method] == "train_recovery.py"
            else {
                "guidance": 0,
                "no_mask": method == "rgb_unmasked",
                "prioritized": False,
                "train_every": 4,
                "n_step": 8,
                "min_epsilon": 0.10,
                "epsilon_decay": 30_000,
            }
        ),
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise SystemExit(
            f"Existing run has different settings: {path}. Use --force or a new --root."
        )


def train_command(method, seed, output, args):
    command = [
        sys.executable,
        str(ROOT / SCRIPTS[method]),
        "--seed",
        str(seed),
        "--total-steps",
        "10000" if args.benchmark else "100000",
        "--output",
        str(output),
    ]
    if SCRIPTS[method] == "train_rgb.py":
        command += ["--guidance", "0"]
        if method == "rgb_unmasked":
            command.append("--no-mask")
    if SCRIPTS[method] == "train_recovery.py":
        settings = recovery_settings(args)
        if method == "compact_no_history":
            settings["no_history"] = True
        for key, value in settings.items():
            flag = "--" + key.replace("_", "-")
            if isinstance(value, bool):
                if value:
                    command.append(flag)
            else:
                command += [flag, str(value)]
    return command


def plot_results(root, methods, output):
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "plot_comparison.py"),
            "--root",
            str(root),
            "--methods",
            *methods,
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/comparison"))
    parser.add_argument(
        "--method", choices=("both", "stages", *SCRIPTS), default="both"
    )
    parser.add_argument(
        "--benchmark", action="store_true", help="Time 10,000 steps on seed 1."
    )
    parser.add_argument(
        "--export",
        type=Path,
        help="Copy completed CSV and config files to this directory.",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--full-actions", action="store_true")
    parser.add_argument("--no-history", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--gradient-steps", type=int, default=1)
    parser.add_argument("--train-every", type=int, default=4)
    parser.add_argument("--width", type=int, default=64)
    args = parser.parse_args()
    if min(args.threads, args.gradient_steps, args.train_every, args.width) < 1:
        parser.error("thread, update and width settings must be positive")

    if args.benchmark and args.export:
        parser.error("Benchmark runs are not exported as results.")
    if args.method in ("stages", *STAGES) and (args.full_actions or args.no_history):
        parser.error("Use --method recovery for custom vision settings.")

    root = args.root.resolve()
    if args.method == "both":
        methods = ("baseline", "recovery")
    elif args.method == "stages":
        methods = STAGES
    else:
        methods = (args.method,)
    if args.benchmark:
        root = root / "benchmark"

    elapsed = {}
    for method in methods:
        for seed in SEEDS[:1] if args.benchmark else SEEDS:
            path = root / method / f"s{seed}"
            if not args.benchmark and not args.force and complete(path):
                if method != "baseline":
                    verify_existing(path, method, seed, args)
                print("Already complete:", path, flush=True)
            else:
                command = train_command(method, seed, path, args)
                print(" ".join(command), flush=True)
                start = time.monotonic()
                subprocess.run(command, cwd=ROOT, check=True)
                seconds = time.monotonic() - start
                print(f"{method}, seed {seed}: {seconds:.1f} s", flush=True)
                if args.benchmark:
                    elapsed[method] = seconds
            if args.export:
                if not complete(path):
                    raise SystemExit(f"Incomplete run: {path}")
                output = args.export / method / f"s{seed}"
                output.mkdir(parents=True, exist_ok=True)
                for name in ("training.csv", "config.json"):
                    source = path / name
                    if not source.is_file():
                        continue
                    contents = source.read_text()
                    if name == "config.json":
                        config = json.loads(contents)
                        config.pop("output", None)
                        contents = json.dumps(config, indent=2) + "\n"
                    (output / name).write_text(contents, newline="\n")

    if args.benchmark:
        print(
            f"Estimated total for these methods, 3 × 100,000 steps: {sum(elapsed.values()) / 120:.2f} h"
        )
    elif args.method == "stages":
        report_root = args.export.resolve() if args.export else root
        ablation = report_root / "ablation" if args.export else root
        plot_results(report_root, methods, ablation)
        plot_results(
            report_root, ("baseline", "compact_no_history"), report_root / "submission"
        )
    elif args.method == "both" or (
        args.method in {"baseline", "recovery"}
        and all(
            complete(root / method / f"s{seed}")
            for method in ("baseline", "recovery")
            for seed in SEEDS
        )
    ):
        plot_results(root, ("baseline", "recovery"), root)


if __name__ == "__main__":
    main()
