"""Plot training curves from the CSV logs written by the training scripts.
Usage: python plot_curves.py --truck-log checkpoints/truck_log.csv
                             --drone-log checkpoints/drone_log.csv"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) if r[k] not in ("", "None") else float("nan")
                for r in rows] for k in rows[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truck-log", default="checkpoints/truck_log.csv")
    ap.add_argument("--drone-log", default="checkpoints/drone_log.csv")
    ap.add_argument("--out", default="figures/training_curves.png")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    t, d = read(args.truck_log), read(args.drone_log)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))

    ax[0].plot(t["episodes"], t["success_200"], color="tab:blue",
               label="success (last 200 episodes)")
    ax[0].set_xlabel("Training episode")
    ax[0].set_ylabel("Success rate")
    ax[0].set_ylim(0, 1.02)
    ax[0].grid(alpha=0.3)
    e = ax[0].twinx()
    e.plot(t["episodes"], t["epsilon"], color="tab:gray", ls="--",
           label="epsilon")
    e.set_ylabel("Epsilon")
    ax[0].set_title("Truck DQN")
    h1, l1 = ax[0].get_legend_handles_labels()
    h2, l2 = e.get_legend_handles_labels()
    ax[0].legend(h1 + h2, l1 + l2, loc="center right")

    ax[1].plot(d["epoch"], d["delivery"], label="delivery success")
    ax[1].plot(d["epoch"], d["intercept"], label="intercept success")
    ax[1].set_xlabel("PPO epoch (512 env steps each)")
    ax[1].set_ylabel("Success rate (rolling 500 episodes)")
    ax[1].set_ylim(0, 1.02)
    ax[1].grid(alpha=0.3)
    e2 = ax[1].twinx()
    e2.plot(d["epoch"], d["entropy"], color="tab:gray", ls="--",
            label="policy entropy")
    e2.set_ylabel("Entropy")
    ax[1].set_title("Unified drone PPO")
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = e2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, loc="center right")

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
