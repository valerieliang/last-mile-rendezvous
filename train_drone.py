"""Train the unified drone PPO agent.
Usage: python train_drone.py --truck checkpoints/truck.pt --device cuda"""
import argparse
import csv
import os
from collections import deque

import numpy as np

from lmr import config as C
from lmr.drone import PPOTrainer, UnifiedVecEnv
from lmr.truck import TruckQNet
from lmr.utils import get_device, load_checkpoint, save_checkpoint, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--truck", default="checkpoints/truck.pt")
    ap.add_argument("--grid-size", type=int, default=C.GRID_SIZE)
    ap.add_argument("--epochs", type=int, default=C.PPO_TRAIN_EPOCHS)
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--rollout-steps", type=int, default=C.ROLLOUT_STEPS,
                    help="total env steps per PPO epoch (split over n-envs)")
    ap.add_argument("--stop-success", type=float, default=0.0,
                    help="early stop on rolling combined success (0=off)")
    ap.add_argument("--out", default="checkpoints/drone.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100, help="epochs")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    truck = TruckQNet().to(device)
    load_checkpoint(args.truck, truck, device)
    truck.eval()

    env = UnifiedVecEnv(args.n_envs, args.grid_size, truck, device,
                        seed=args.seed)
    tr = PPOTrainer(device)
    T = max(1, args.rollout_steps // args.n_envs)
    obs = env.obs()
    deliv, inter = deque(maxlen=500), deque(maxlen=500)
    ent = 0.0
    log_path = os.path.splitext(args.out)[0] + "_log.csv"
    log_f = open(log_path, "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["epoch", "delivery", "intercept", "entropy"])

    for epoch in range(1, args.epochs + 1):
        buf, obs, infos = tr.collect(env, obs, T)
        ent = tr.update(buf, obs)
        for i in infos:
            deliv.append(float(i["delivered"]))
            inter.append(float(i["intercepted"]))
        if epoch % args.log_every == 0:
            ds = np.mean(deliv) if deliv else 0.0
            ins = np.mean(inter) if inter else 0.0
            print(f"epoch {epoch:6d} | delivery {ds:.3f} | intercept {ins:.3f}"
                  f" | entropy {ent:.3f}", flush=True)
            log.writerow([epoch, ds, ins, ent])
            log_f.flush()
            save_checkpoint(args.out, tr.net, {"grid_size": args.grid_size})
            if (args.stop_success and len(inter) == 500
                    and np.mean(inter) >= args.stop_success):
                print("Early stop: success target reached.")
                break

    log_f.close()
    save_checkpoint(args.out, tr.net, {"grid_size": args.grid_size})
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
