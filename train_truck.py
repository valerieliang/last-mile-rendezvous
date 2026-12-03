"""Train the truck DQN agent.  Usage: python train_truck.py --device cuda"""
import argparse
import csv
import os
from collections import deque

import numpy as np
import torch

from lmr import config as C
from lmr.truck import TruckAgent, TruckVecEnv, evaluate_truck
from lmr.utils import get_device, save_checkpoint, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--grid-size", type=int, default=C.GRID_SIZE)
    ap.add_argument("--episodes", type=int, default=C.TRUCK_EPISODES)
    ap.add_argument("--n-envs", type=int, default=16,
                    help="parallel environments (transitions added per step)")
    ap.add_argument("--updates-per-step", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=C.DQN_BATCH)
    ap.add_argument("--replay-size", type=int, default=C.REPLAY_SIZE)
    ap.add_argument("--max-steps", type=int, default=C.TRUCK_MAX_STEPS)
    ap.add_argument("--stop-success", type=float, default=0.99,
                    help="early stop when rolling success reaches this (0=off)")
    ap.add_argument("--out", default="checkpoints/truck.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=500, help="episodes")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    env = TruckVecEnv(args.n_envs, args.grid_size, args.max_steps, args.seed)
    agent = TruckAgent(device, batch=args.batch_size, replay=args.replay_size)
    recent = deque(maxlen=200)
    log_path = os.path.splitext(args.out)[0] + "_log.csv"
    log_f = open(log_path, "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["episodes", "success_200", "epsilon", "loss"])
    episodes, next_log, state, loss = 0, args.log_every, env.state(), None

    while episodes < args.episodes:
        a = agent.act(state)
        s2, r, d, ok = env.step(a)
        agent.buf.add(state, a, r, s2, d)
        state = env.state()
        for _ in range(args.updates_per_step):
            l = agent.train_step()
            loss = l if l is not None else loss
        k = int(d.sum())
        if k:
            episodes += k
            recent.extend(ok[d].astype(float).tolist())
            agent.decay_epsilon(k)
        if episodes >= next_log:
            next_log += args.log_every
            sr = float(np.mean(recent)) if recent else 0.0
            print(f"ep {episodes:7d} | success(200) {sr:.3f} | "
                  f"eps {agent.epsilon:.3f} | loss {loss}", flush=True)
            log.writerow([episodes, sr, agent.epsilon, loss])
            log_f.flush()
            if args.stop_success and len(recent) == 200 and sr >= args.stop_success:
                print("Early stop: success target reached.")
                break

    log_f.close()
    save_checkpoint(args.out, agent.q, {"grid_size": args.grid_size})
    sr = evaluate_truck(agent.q, device, args.grid_size)
    print(f"Saved {args.out}. Greedy eval success on {args.grid_size}x"
          f"{args.grid_size}: {sr:.3f}")


if __name__ == "__main__":
    main()
