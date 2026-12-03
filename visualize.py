"""Render one successful delivery + interception episode as a GIF and plots.
Usage: python visualize.py --truck checkpoints/truck.pt --drone checkpoints/drone.pt
Outputs (in --out-dir): episode_demo.gif, episode_trajectory.png,
episode_timeline.png"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

from lmr import config as C
from lmr.drone import PPOTrainer, UnifiedVecEnv
from lmr.truck import TruckQNet
from lmr.utils import get_device, load_checkpoint, set_seed

DRONE_C, TRUCK_C, DELIV_C, GOAL_C = "#e8730c", "#1f5fbf", "#c0392b", "#2e9e5b"


def record_episode(env, trainer, greedy, min_truck_dist, min_steps, max_tries):
    """Roll out episodes until a successful, reasonably long one is found.
    Returns a dict of arrays describing that episode."""
    obs = env.obs()
    for _ in range(max_tries):
        ep = {"drone": [env.drone[0].copy()], "truck": [env.truck[0].copy()],
              "phase": [int(env.phase[0])], "reward": [0.0]}
        start, goal, deliv = (env.start[0].copy(), env.goal[0].copy(),
                              env.deliv[0].copy())
        while True:
            a, _, _ = trainer.act(obs, greedy=greedy)
            obs, r, done, infos = env.step(a.cpu().numpy())
            if done[0]:
                inf = infos[0]
                ep["drone"].append(inf["drone"])
                ep["truck"].append(inf["truck"])
                ep["phase"].append(1 if inf["delivered"] else 0)
                ep["reward"].append(float(r[0]))
                break
            ep["drone"].append(env.drone[0].copy())
            ep["truck"].append(env.truck[0].copy())
            ep["phase"].append(int(env.phase[0]))
            ep["reward"].append(float(r[0]))
        n_steps = len(ep["drone"]) - 1
        long_enough = (np.abs(start - goal).sum() >= min_truck_dist
                       and n_steps >= min_steps)
        if infos[0]["intercepted"] and long_enough:
            return {"drone": np.array(ep["drone"]), "truck": np.array(ep["truck"]),
                    "phase": np.array(ep["phase"]), "reward": np.array(ep["reward"]),
                    "start": start, "goal": goal, "deliv": deliv}
    raise RuntimeError("No suitable successful episode found; "
                       "try lowering --min-truck-dist / --min-steps.")


def setup_axes(ax, n, ep):
    ax.set_xlim(-2, n + 1)
    ax.set_ylim(n + 1, -2)          # row 0 at top
    ax.set_aspect("equal")
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.grid(alpha=0.2)
    s, g, d = ep["start"], ep["goal"], ep["deliv"]
    ax.scatter(s[1], s[0], marker="s", s=70, c="white", edgecolors=TRUCK_C,
               linewidths=2, zorder=3)
    ax.scatter(g[1], g[0], marker="*", s=230, c=GOAL_C, edgecolors="k", zorder=3)
    ax.scatter(d[1], d[0], marker="X", s=130, c=DELIV_C, edgecolors="k", zorder=3)
    handles = [
        Line2D([], [], marker="s", ls="", mfc="white", mec=TRUCK_C, mew=2,
               label="truck start"),
        Line2D([], [], marker="*", ls="", mfc=GOAL_C, mec="k", ms=14,
               label="truck goal"),
        Line2D([], [], marker="X", ls="", mfc=DELIV_C, mec="k", ms=10,
               label="delivery point"),
        Line2D([], [], color=TRUCK_C, lw=2.5, label="truck path"),
        Line2D([], [], color=DRONE_C, lw=1.8, ls="--",
               label="drone: delivery flight"),
        Line2D([], [], color=DRONE_C, lw=2.2, label="drone: return to truck"),
    ]
    ax.legend(handles=handles, loc="upper center", ncol=3, fontsize=8,
              bbox_to_anchor=(0.5, -0.12), frameon=False)


def draw_paths(ax, ep, upto):
    """Draw trails up to step index `upto` (inclusive). Returns artists."""
    d, t, ph = ep["drone"], ep["truck"], ep["phase"]
    arts = []
    arts += ax.plot(t[:upto + 1, 1], t[:upto + 1, 0], color=TRUCK_C, lw=2.5, zorder=2)
    sw = np.nonzero(ph[:upto + 1] == 1)[0]
    k = int(sw[0]) if len(sw) else upto + 1       # first step in phase 1
    seg0 = d[:min(k, upto) + 1]
    arts += ax.plot(seg0[:, 1], seg0[:, 0], color=DRONE_C, lw=1.8, ls="--", zorder=2)
    if k <= upto:
        seg1 = d[k:upto + 1]
        arts += ax.plot(seg1[:, 1], seg1[:, 0], color=DRONE_C, lw=2.2, zorder=2)
    return arts


def make_gif(ep, n, path, fps, max_frames, hold):
    T = len(ep["drone"])
    idx = np.unique(np.linspace(0, T - 1, min(T, max_frames)).astype(int))
    idx = list(idx) + [T - 1] * hold
    fig, ax = plt.subplots(figsize=(7.2, 7.8))
    setup_axes(ax, n, ep)
    state = {"arts": []}

    def update(f):
        for a in state["arts"]:
            a.remove()
        i = idx[f]
        arts = draw_paths(ax, ep, i)
        d, t = ep["drone"][i], ep["truck"][i]
        arts.append(ax.scatter(t[1], t[0], marker="s", s=110, c=TRUCK_C,
                               edgecolors="k", zorder=5))
        arts.append(ax.scatter(d[1], d[0], marker="^", s=130, c=DRONE_C,
                               edgecolors="k", zorder=6))
        caught = i == T - 1
        phase = ("DELIVERED, drone returned to truck" if caught else
                 "Phase 1: drone returning to the moving truck"
                 if ep["phase"][i] == 1 else
                 "Phase 0: drone flying out to the delivery point")
        ax.set_title(f"step {i}/{T - 1}   |   {phase}", fontsize=11)
        if caught:
            arts.append(ax.scatter(d[1], d[0], s=600, facecolors="none",
                                   edgecolors=GOAL_C, linewidths=3, zorder=7))
        state["arts"] = arts
        return arts

    anim = FuncAnimation(fig, update, frames=len(idx), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def make_trajectory_png(ep, n, path):
    fig, ax = plt.subplots(figsize=(7.2, 7.8))
    setup_axes(ax, n, ep)
    draw_paths(ax, ep, len(ep["drone"]) - 1)
    d = ep["drone"]
    k = int(np.nonzero(ep["phase"] == 1)[0][0])
    ax.scatter(d[k][1], d[k][0], marker="o", s=70, c="white", edgecolors=DELIV_C,
               linewidths=2, zorder=6)
    ax.annotate("delivery done", (d[k][1], d[k][0]), xytext=(8, -12),
                textcoords="offset points", fontsize=9)
    ax.scatter(d[-1][1], d[-1][0], s=500, facecolors="none", edgecolors=GOAL_C,
               linewidths=3, zorder=7)
    ax.annotate("rendezvous", (d[-1][1], d[-1][0]), xytext=(10, 10),
                textcoords="offset points", fontsize=9, color=GOAL_C)
    ax.set_title("One episode: truck path and drone flight")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_timeline_png(ep, path):
    d, t, ph = ep["drone"], ep["truck"], ep["phase"]
    T = len(d)
    x = np.arange(T)
    k = int(np.nonzero(ph == 1)[0][0])
    d_truck = np.abs(d - t).max(axis=1)                 # Chebyshev
    # distance of drone to the delivery point
    d_deliv = np.abs(d - ep["deliv"]).sum(axis=1)       # Manhattan
    d_start = np.abs(d - ep["start"]).max(axis=1)
    fig, ax = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True)
    for a in ax:
        a.axvspan(0, k, color=DRONE_C, alpha=0.08)
        a.axvspan(k, T - 1, color=GOAL_C, alpha=0.08)
        a.axvline(k, color="k", ls=":", lw=1)
        a.grid(alpha=0.3)
    ax[0].plot(x, d_deliv, color=DELIV_C, lw=2)
    ax[0].set_ylabel("drone to delivery\npoint (Manhattan)")
    ax[0].text(k / 2, ax[0].get_ylim()[1] * 0.9, "phase 0: deliver",
               ha="center", fontsize=9)
    ax[0].text(k + (T - 1 - k) / 2, ax[0].get_ylim()[1] * 0.9,
               "phase 1: intercept truck", ha="center", fontsize=9)
    ax[1].plot(x, d_truck, color=TRUCK_C, lw=2, label="drone to truck")
    ax[1].plot(x, d_start, color="gray", lw=1.2, ls="--",
               label="drone from launch cell")
    ax[1].set_ylabel("distance (Chebyshev)")
    ax[1].legend(loc="upper left", fontsize=8)
    ax[1].scatter([T - 1], [d_truck[-1]], s=80, c=GOAL_C, zorder=5)
    ax[2].plot(x, np.cumsum(ep["reward"]), color="k", lw=2)
    ax[2].set_ylabel("cumulative reward")
    ax[2].set_xlabel("simulation step (truck moves every "
                     f"{C.TRUCK_PERIOD} steps)")
    ax[2].annotate(f"delivery bonus +{C.R_DELIVERY_SUCCESS:.0f}",
                   (k, np.cumsum(ep["reward"])[k]), xytext=(-110, 15),
                   textcoords="offset points", fontsize=9,
                   arrowprops=dict(arrowstyle="->"))
    ax[2].annotate("interception reward", (T - 1, np.cumsum(ep["reward"])[-1]),
                   xytext=(-130, -25), textcoords="offset points", fontsize=9,
                   arrowprops=dict(arrowstyle="->"))
    fig.suptitle("Episode timeline", y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--truck", default="checkpoints/truck.pt")
    ap.add_argument("--drone", default="checkpoints/drone.pt")
    ap.add_argument("--grid-size", type=int, default=C.GRID_SIZE)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--max-frames", type=int, default=160)
    ap.add_argument("--hold", type=int, default=12,
                    help="extra frames held on the last step of the GIF")
    ap.add_argument("--min-truck-dist", type=int, default=60,
                    help="min Manhattan start-goal distance of the episode")
    ap.add_argument("--min-steps", type=int, default=60)
    ap.add_argument("--stochastic", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    truck = TruckQNet().to(device)
    load_checkpoint(args.truck, truck, device)
    truck.eval()
    tr = PPOTrainer(device)
    load_checkpoint(args.drone, tr.net, device)
    tr.net.eval()
    env = UnifiedVecEnv(1, args.grid_size, truck, device, seed=args.seed)

    ep = record_episode(env, tr, not args.stochastic, args.min_truck_dist,
                        args.min_steps, max_tries=500)
    T = len(ep["drone"]) - 1
    k = int(np.nonzero(ep["phase"] == 1)[0][0])
    print(f"Episode: {T} steps, delivery reached at step {k}, intercepted "
          f"at step {T}. Truck moves: {int(np.sum(np.any(np.diff(ep['truck'], axis=0) != 0, axis=1)))}")

    g = os.path.join(args.out_dir, "episode_demo.gif")
    make_gif(ep, args.grid_size, g, args.fps, args.max_frames, args.hold)
    make_trajectory_png(ep, args.grid_size,
                        os.path.join(args.out_dir, "episode_trajectory.png"))
    make_timeline_png(ep, os.path.join(args.out_dir, "episode_timeline.png"))
    print(f"Saved GIF and PNGs in {args.out_dir}/")


if __name__ == "__main__":
    main()
