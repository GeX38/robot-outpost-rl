"""Plot rewards across training seeds 1, 2 and 3."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS = (1, 2, 3)
STEPS = np.arange(10_000, 100_001, 10_000)
NAMES = {
    "baseline": "Nature CNN DQN",
    "recovery": "RecoveryNet · 21 actions",
    "compact": "RecoveryNet-21 · history",
    "compact_no_history": "RecoveryNet-21 · no history",
    "rgb": "Double DQN · RGB mask",
    "rgb_unmasked": "Double DQN · no mask",
    "guided": "RGB templates · guided exploration",
    "replay": "RGB templates · guided + prioritized replay",
    "impala": "IMPALA CNN DQN",
}


def load(root, method):
    runs = []
    shared_config = None
    for seed in SEEDS:
        directory = root / method / f"s{seed}"
        path = directory / "training.csv"
        values = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        if (
            values.shape != (len(STEPS), 3)
            or not np.array_equal(values[:, 0], STEPS)
            or not np.isfinite(values).all()
            or not ((values[:, 1:] >= 0) & (values[:, 1:] <= [100, 1])).all()
        ):
            raise ValueError(f"Invalid or incomplete curve: {path}")
        config_path = directory / "config.json"
        if (
            method
            in {
                "recovery",
                "compact",
                "compact_no_history",
                "guided",
                "replay",
                "rgb_unmasked",
            }
            or config_path.is_file()
        ):
            config = json.loads(config_path.read_text())
            expected = {
                "seed": seed,
                "total_steps": 100_000,
                "eval_every": 10_000,
                "eval_episodes": 50,
            }
            if any(config[key] != value for key, value in expected.items()):
                raise ValueError(f"Incompatible settings: {config_path}")
            if method in {"rgb", "rgb_unmasked"} and (
                config["guidance"] != 0
                or config.get("no_mask", False) != (method == "rgb_unmasked")
            ):
                raise ValueError(
                    f"Wrong RGB mask or exploration setting: {config_path}"
                )
            if method in {"compact", "compact_no_history"} and (
                config["full_actions"]
                or config["no_history"] != (method == "compact_no_history")
            ):
                raise ValueError(
                    f"Wrong action space or frame history setting: {config_path}"
                )
            comparable = {
                key: value
                for key, value in config.items()
                if key not in {"seed", "output"}
            }
            if shared_config is None:
                shared_config = comparable
            elif shared_config != comparable:
                raise ValueError(f"Settings differ across seeds: {config_path}")
        runs.append(values[:, 1:])
    return np.stack(runs)


def check_matched_pairs(root, methods):
    for left, right, flag in (
        ("rgb_unmasked", "rgb", "no_mask"),
        ("compact_no_history", "compact", "no_history"),
    ):
        if not {left, right}.issubset(methods):
            continue
        pair = []
        for method in (left, right):
            path = root / method / "s1" / "config.json"
            config = json.loads(path.read_text())
            pair.append({k: v for k, v in config.items() if k not in {"output", flag}})
        if pair[0] != pair[1]:
            raise ValueError(f"{left} and {right} must differ only in {flag} settings.")


def summarize(values):
    returns = values[:, :, 0]
    means = returns.mean(axis=0)
    spread = returns.std(axis=0, ddof=1)
    peak = int(means.argmax())
    return {
        "peak_step": int(STEPS[peak]),
        "peak_mean": float(means[peak]),
        "peak_std": float(spread[peak]),
        "peak_seed_returns": returns[:, peak].tolist(),
        "final_mean": float(means[-1]),
        "final_std": float(spread[-1]),
        "final_win_rate": float(values[:, -1, 1].mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/comparison"))
    parser.add_argument(
        "--methods", nargs="+", choices=NAMES, default=["baseline", "recovery"]
    )
    parser.add_argument("--impala", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    methods = args.methods + (["impala"] if args.impala else [])
    data = {method: load(args.root, method) for method in methods}
    check_matched_pairs(args.root, methods)
    summary = {method: summarize(values) for method, values in data.items()}
    output = args.output or args.root
    output.mkdir(parents=True, exist_ok=True)

    with (output / "comparison.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            (
                "method",
                "seed",
                "steps",
                "validation_mean_survival",
                "validation_win_rate",
            )
        )
        for method, values in data.items():
            for seed, rows in zip(SEEDS, values):
                writer.writerows(
                    (method, seed, int(step), *row) for step, row in zip(STEPS, rows)
                )

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    curve_rows = []
    upper_bound = 105
    for method, values in data.items():
        returns = values[:, :, 0]
        means = returns.mean(axis=0)
        spread = returns.std(axis=0, ddof=1)
        upper_bound = max(upper_bound, float((means + spread).max()) + 1)
        curve_rows.extend(
            (method, int(step), *per_seed, mean, sd)
            for step, per_seed, mean, sd in zip(STEPS, returns.T, means, spread)
        )
        (line,) = ax.plot(STEPS, means, marker="o", markersize=4, label=NAMES[method])
        ax.fill_between(
            STEPS, means - spread, means + spread, alpha=0.15, color=line.get_color()
        )
        ax.scatter(
            summary[method]["peak_step"],
            summary[method]["peak_mean"],
            s=58,
            color=line.get_color(),
            zorder=5,
        )
    ax.set(
        xlabel="Training environment steps",
        ylabel="Mean evaluation return",
        xlim=(0, 102_000),
        ylim=(0, upper_bound),
        title="Recovery Battle · seeds 1, 2, 3",
    )
    ax.set_xticks(range(0, 100_001, 20_000))
    ax.ticklabel_format(style="plain", axis="x")
    ax.grid(alpha=0.2)
    ax.legend(title="Line: mean · band: ±1 sample SD")
    fig.savefig(output / "learning_curves.png", dpi=200)
    plt.close(fig)

    with (output / "learning_curve_stats.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            (
                "method",
                "steps",
                *(f"seed_{seed}" for seed in SEEDS),
                "mean_reward",
                "sample_sd",
            )
        )
        writer.writerows(curve_rows)

    if {"baseline", "recovery"}.issubset(summary):
        summary["peak_difference"] = (
            summary["recovery"]["peak_mean"] - summary["baseline"]["peak_mean"]
        )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
