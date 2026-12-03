"""Train + evaluate over several seeds and report mean and std.
Usage: python sweep.py --seeds 0 1 2 3 4 --device cuda
Each seed gets its own folder under runs/seed<N>/ (checkpoints, logs, metrics)."""
import argparse
import json
import os
import shlex
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--grid-size", type=int, default=100)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--truck-args", default="--n-envs 64",
                    help="extra args for train_truck.py (quoted string)")
    ap.add_argument("--drone-args", default="--stop-success 0.95",
                    help="extra args for train_drone.py (quoted string)")
    ap.add_argument("--eval-episodes", type=int, default=1000)
    ap.add_argument("--force", action="store_true",
                    help="redo seeds that already have runs/seed<N>/metrics.json")
    ap.add_argument("--skip-training", action="store_true",
                    help="only evaluate existing runs/seed<N>/ checkpoints")
    args = ap.parse_args()
    py = sys.executable

    results = []
    for s in args.seeds:
        d = os.path.join(args.runs_dir, f"seed{s}")
        os.makedirs(os.path.join(HERE, d), exist_ok=True)
        truck, drone = os.path.join(d, "truck.pt"), os.path.join(d, "drone.pt")
        metrics = os.path.join(d, "metrics.json")
        if os.path.exists(os.path.join(HERE, metrics)) and not args.force:
            print(f"Seed {s}: metrics.json found, skipping (use --force).")
            with open(os.path.join(HERE, metrics)) as f:
                m = json.load(f)
            m["seed"] = s
            results.append(m)
            continue
        common = ["--device", args.device, "--grid-size", str(args.grid_size),
                  "--seed", str(s)]
        if not args.skip_training:
            run([py, "train_truck.py", *common, "--out", truck,
                 *shlex.split(args.truck_args)])
            run([py, "train_drone.py", *common, "--truck", truck,
                 "--out", drone, *shlex.split(args.drone_args)])
        run([py, "evaluate.py", *common, "--truck", truck, "--drone", drone,
             "--episodes", str(args.eval_episodes), "--json", metrics])
        with open(os.path.join(HERE, metrics)) as f:
            m = json.load(f)
        m["seed"] = s
        results.append(m)

    keys = ["delivery_success", "intercept_success", "truck_only_success",
            "time_saving"]
    summary = {}
    print("\n=== Sweep summary over seeds", args.seeds, "===")
    for k in keys:
        v = np.array([r[k] for r in results if r[k] is not None], dtype=float)
        if len(v):
            summary[k] = {"mean": float(v.mean()),
                          "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
            print(f"{k:20s} {100 * v.mean():6.1f}% +/- "
                  f"{100 * summary[k]['std']:.1f}")
    out = os.path.join(HERE, args.runs_dir, "sweep_summary.json")
    with open(out, "w") as f:
        json.dump({"per_seed": results, "summary": summary}, f, indent=2)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
