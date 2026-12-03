# Decentralized MARL for Hybrid Truck-Drone Last-Mile Delivery

Code for "Decentralized Multi-Agent Reinforcement Learning for Hybrid
Truck-Drone Last-Mile Delivery" (Liang, Deniz, Chakraborty, TRB 2026).

Author preprint (IEEE format, reformatted by the authors; the TRB proceedings version is the citable record): [Liang_Deniz_Chakraborty_2026_Decentralized_MARL_Truck_Drone_LMD.pdf](Liang_Deniz_Chakraborty_2026_Decentralized_MARL_Truck_Drone_LMD.pdf). LaTeX source of the IEEE version: `paper/ieee_paper.tex`
(build with `pdflatex`/`bibtex` next to `references.bib` and the paper's `figures/`).

- Truck agent: DQN (double DQN, prioritized replay, hard target updates).
- Drone agent: one PPO policy with a shared encoder and phase-specific
  actor/critic heads (phase 0 = deliver to a fixed point, phase 1 = intercept
  the moving truck). Coordination is one-way: the drone observes the truck, the
  truck ignores the drone.

## Demo

One evaluation episode on the 100 x 100 grid (trained agents, greedy actions).
The drone launches from the truck, flies to the delivery point (dashed), then
returns and catches the moving truck mid-route (solid) without the truck
stopping or changing course.

![Truck-drone delivery and rendezvous](figures/episode_demo.gif)

| Trajectory | Timeline |
|---|---|
| ![Trajectory](figures/episode_trajectory.png) | ![Timeline](figures/episode_timeline.png) |

The timeline shows the drone's distance to the delivery point (phase 0),
its distance to the truck (phase 1), and cumulative reward. Regenerate with
`python visualize.py` (see below).

## Install

    pip install -r requirements.txt

For GPU training install a CUDA build of PyTorch from https://pytorch.org
(`torch.cuda.is_available()` must be True).

## Train and evaluate

    python train_truck.py --device cuda --n-envs 64     # -> checkpoints/truck.pt
    python train_drone.py --device cuda --stop-success 0.95   # -> checkpoints/drone.pt
    python evaluate.py    --device cuda
    python plot_curves.py                               # -> figures/training_curves.png

`--device` is `auto` (default, CUDA if present), `cuda` (errors if CUDA is
missing) or `cpu`. Environments are vectorized (`--n-envs`); the networks,
replay buffer and PPO updates live on the selected device. Hyperparameters are
in `lmr/config.py` and follow Tables 1-5 of the paper. Each training script
also writes a CSV log next to its checkpoint (`*_log.csv`), which
`plot_curves.py` turns into a figure. Add `--stop-success 0` to the drone
command to train for the full 10,000 PPO epochs.

Multiple seeds (trains, evaluates, and reports mean +/- std; per-seed output
goes to `runs/seed<N>/`):

    python sweep.py --seeds 0 1 2 3 4 --device cuda

Quick CPU check on a small grid:

    python train_truck.py --device cpu --grid-size 12 --episodes 6000 --batch-size 256 --max-steps 100
    python train_drone.py --device cpu --grid-size 12 --epochs 600 --truck checkpoints/truck.pt
    python -m unittest discover -s tests

## Visualize one episode

    python visualize.py --truck checkpoints/truck.pt --drone checkpoints/drone.pt

Writes `figures/episode_demo.gif` (truck driving, drone flying out to the
delivery point and then returning to the moving truck), `episode_trajectory.png`
and `episode_timeline.png` (distances and cumulative reward per phase) for one
successful episode. Use `--seed` to pick a different episode.

## Results (100 x 100 grid, 5 seeds, RTX 5070 Ti Laptop GPU)

Produced by `python sweep.py --seeds 0 1 2 3 4 --device cuda`. Each seed trains
its own truck (early stop at 0.99 rolling success, about 7,500-9,000 episodes)
and its own drone (early stop at 0.95 rolling interception success, 2,100-2,600
PPO epochs, i.e. about 1.1-1.3M environment steps), then is evaluated for 1,000
episodes with greedy actions.

| Seed | Delivery | Delivery + interception | Truck-only goal | Route-time saving |
|---|---|---|---|---|
| 0 | 98.5% | 94.2% | 99.0% | 38.2% |
| 1 | 100.0% | 99.6% | 100.0% | 41.3% |
| 2 | 100.0% | 84.3% | 100.0% | 37.1% |
| 3 | 95.4% | 93.7% | 100.0% | 38.7% |
| 4 | 100.0% | 96.4% | 99.4% | 39.6% |
| **Mean +/- std** | **98.8 +/- 2.0%** | **93.6 +/- 5.7%** | **99.7 +/- 0.5%** | **39.0 +/- 1.6%** |

(std is the sample standard deviation over the 5 seeds.)

- Seed 2 is the weak run: its greedy interception rate (84.3%) is well below
  its rolling training rate at the stopping point (97.4%, sampled actions).
  Training longer (`--stop-success 0`, up to the paper's 10,000 epochs) is the
  first thing to try for a final model.
- The route-time saving is a grid-world proxy (Manhattan route length with the
  delivery detour vs. driving straight to the goal), so it is not comparable to
  the Knoxville numbers in Table 6 of the paper.

## Notes on reproducibility

- The Knoxville / REACH results (Table 6) come from UT's REACH platform, which
  is not part of this repository. `evaluate.py` reports grid-world metrics
  (success rates and a route-time-saving proxy), not Table 6.
- Differences between the paper text and tables are resolved as follows:
  truck episode limit 500 steps (Table 2; the text says 100); interception base
  reward +50 (text; Table 4 lists 1); the drone learner is PPO (the text also
  mentions SAC in places).
- The drone's value targets use rewards scaled by `REWARD_SCALE = 0.1`. Without
  it, training at lr 3e-4 collapsed in our runs.
- Start configurations are filtered so that interception is feasible, as
  described in the paper.

## Citation

```bibtex
@inproceedings{liang2026decentralized,
  title     = {Decentralized Multi-Agent Reinforcement Learning for Hybrid
               Truck-Drone Last-Mile Delivery},
  author    = {Liang, Valerie and Deniz, Sabrullah and Chakraborty, Subhadeep},
  booktitle = {Transportation Research Board (TRB) Annual Meeting},
  year      = {2026}
}
```

## Acknowledgment and license

This material is based upon work supported by the National Science Foundation
under Grant No. 2244052. Any opinions, findings, and conclusions or
recommendations expressed in this material are those of the authors and do not
necessarily reflect the views of the National Science Foundation.

Code is released under the MIT License (see `LICENSE`).
