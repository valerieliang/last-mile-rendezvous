"""Evaluate trained agents on the grid world.
Usage: python evaluate.py --truck checkpoints/truck.pt --drone checkpoints/drone.pt"""
import argparse
import json

import numpy as np
import torch

from lmr import config as C
from lmr.drone import PPOTrainer, UnifiedVecEnv
from lmr.truck import TruckQNet, evaluate_truck
from lmr.utils import get_device, load_checkpoint, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--truck", default="checkpoints/truck.pt")
    ap.add_argument("--drone", default="checkpoints/drone.pt")
    ap.add_argument("--grid-size", type=int, default=C.GRID_SIZE)
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--n-envs", type=int, default=50)
    ap.add_argument("--stochastic", action="store_true",
                    help="sample actions instead of taking the argmax")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--json", default="", help="write metrics to this file")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    truck = TruckQNet().to(device)
    load_checkpoint(args.truck, truck, device)
    truck.eval()
    tr = PPOTrainer(device)
    load_checkpoint(args.drone, tr.net, device)
    tr.net.eval()

    env = UnifiedVecEnv(args.n_envs, args.grid_size, truck, device,
                        seed=args.seed)
    obs, infos = env.obs(), []
    while len(infos) < args.episodes:
        a, _, _ = tr.act(obs, greedy=not args.stochastic)
        obs, _, _, inf = env.step(a.cpu().numpy())
        infos += inf
    infos = infos[:args.episodes]

    deliv = np.mean([i["delivered"] for i in infos])
    inter = np.mean([i["intercepted"] for i in infos])
    # Grid-world proxy for time saving: a truck-only route must detour through
    # the delivery point; in the hybrid system the truck drives straight to its
    # goal while the drone delivers and rejoins it (measured in truck moves).
    saved = []
    for i in infos:
        if i["intercepted"]:
            m = lambda a, b: int(np.abs(a - b).sum())
            base = m(i["start"], i["deliv"]) + m(i["deliv"], i["goal"])
            hybrid = m(i["start"], i["goal"])
            saved.append(1.0 - hybrid / base)

    truck_only = evaluate_truck(truck, device, args.grid_size)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({
                "episodes": len(infos),
                "delivery_success": float(deliv),
                "intercept_success": float(inter),
                "truck_only_success": float(truck_only),
                "time_saving": float(np.mean(saved)) if saved else None,
            }, f, indent=2)

    print("--- Evaluation ---")
    print(f"Episodes:                  {len(infos)}")
    print(f"Delivery success:          {100 * deliv:.1f}%")
    print(f"Interception success:      {100 * inter:.1f}%  (delivery+intercept)")
    print(f"Truck-only goal success:   "
          f"{100 * truck_only:.1f}%")
    if saved:
        print(f"Mean route-time saving vs truck-only detour (successful "
              f"episodes): {100 * np.mean(saved):.1f}%")


if __name__ == "__main__":
    main()
