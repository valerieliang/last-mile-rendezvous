"""Drone agent: unified two-phase PPO (delivery + interception of the truck)."""
import numpy as np
import torch
import torch.nn as nn

from . import config as C
from .truck import TruckQNet, TRUCK_MOVES, truck_state, sample_distinct

DRONE_MOVES = np.array(C.DRONE_MOVES, dtype=np.int64)


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------
def _head(out):
    return nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(),
                         nn.Linear(128, out))


class UnifiedPPO(nn.Module):
    """Shared encoder + phase-specific actor/critic heads.

    The last input element is the phase flag (0 = delivery, 1 = intercept).
    It is passed through unnormalized so it can be used to route the heads.
    """

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(C.OBS_DIM, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU())
        self.delivery_actor, self.intercept_actor = _head(8), _head(8)
        self.delivery_critic, self.intercept_critic = _head(1), _head(1)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain("relu"))
            nn.init.zeros_(m.bias)

    def forward(self, x):
        f = self.encoder(x)
        intercept = (x[:, -1] > 0.5).unsqueeze(1)
        logits = torch.where(intercept, self.intercept_actor(f),
                             self.delivery_actor(f))
        value = torch.where(intercept, self.intercept_critic(f),
                            self.delivery_critic(f))
        return logits, value.squeeze(1)


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------
def _cheb(a, b):
    return np.abs(a - b).max(axis=-1)


def _manh(a, b):
    return np.abs(a - b).sum(axis=-1)


class UnifiedVecEnv:
    """Batched drone + truck environment.

    Phase 0: the drone leaves the truck's start cell and flies to a fixed
    delivery point. Phase 1: the drone intercepts the moving truck before it
    reaches its goal. The truck is driven by a trained DQN and moves once
    every `truck_period` steps. Start configurations are filtered so that
    interception is feasible (see `_feasible`).
    """

    def __init__(self, n_envs, grid_size, truck_net, device,
                 max_steps=None, truck_period=C.TRUCK_PERIOD, margin=5,
                 capture_radius=0, seed=0):
        self.B, self.n = n_envs, grid_size
        self.max_steps = max_steps or 4 * grid_size
        self.period, self.margin, self.cap_r = truck_period, margin, capture_radius
        self.truck_net, self.device = truck_net, device
        self.rng = np.random.default_rng(seed)
        B = self.B
        z2 = lambda: np.zeros((B, 2), dtype=np.int64)
        self.drone, self.truck, self.goal = z2(), z2(), z2()
        self.deliv, self.start, self.tdir = z2(), z2(), z2()
        self.phase = np.zeros(B, dtype=np.int64)
        self.steps = np.zeros(B, dtype=np.int64)
        self.delivered = np.zeros(B, dtype=bool)
        self.hist = np.full((B, C.HISTORY_LEN, 2), -1, dtype=np.int64)
        self.hist_i = np.zeros(B, dtype=np.int64)
        for i in range(B):
            self._reset_one(i)

    # ---- helpers ---------------------------------------------------------
    def _push(self, i, p):
        self.hist[i, self.hist_i[i] % C.HISTORY_LEN] = p
        self.hist_i[i] += 1

    def _clear_hist(self, i, p):
        self.hist[i] = -1
        self.hist_i[i] = 0
        self._push(i, p)

    def _feasible(self, start, deliv, goal):
        drone_steps = _cheb(start, deliv) + _cheb(deliv, goal)
        truck_steps = _manh(start, goal) * self.period
        return drone_steps + self.margin <= truck_steps

    def _reset_one(self, i):
        while True:
            a, b = sample_distinct(self.rng, self.n, 1)
            start, goal = a[0], b[0]
            for _ in range(100):
                d = self.rng.integers(0, self.n, size=2)
                if (d != start).any() and self._feasible(start, d, goal):
                    self.start[i], self.goal[i], self.deliv[i] = start, goal, d
                    self.truck[i], self.drone[i] = start, start
                    self.tdir[i] = 0
                    self.phase[i], self.steps[i] = 0, 0
                    self.delivered[i] = False
                    self._clear_hist(i, start)
                    return

    # ---- observations ----------------------------------------------------
    def obs(self):
        n, B = float(self.n), self.B
        o = np.zeros((B, C.OBS_DIM), dtype=np.float32)
        d, t, g, p = self.drone / n, self.truck / n, self.goal / n, self.deliv / n
        m0 = self.phase == 0
        # delivery: drone(2) delivery(2) displacement(2) pad(9) phase
        o[m0, 0:2], o[m0, 2:4], o[m0, 4:6] = d[m0], p[m0], (p - d)[m0]
        # intercept: drone(2) truck(2) goal(2) d->t(2) d->g(2) dir(2) pad(3) phase
        m1 = ~m0
        o[m1, 0:2], o[m1, 2:4], o[m1, 4:6] = d[m1], t[m1], g[m1]
        o[m1, 6:8], o[m1, 8:10] = (t - d)[m1], (g - d)[m1]
        o[m1, 10:12] = self.tdir[m1]
        o[:, 15] = self.phase
        return o

    @torch.no_grad()
    def _truck_actions(self, idx):
        s = truck_state(self.truck[idx], self.goal[idx], self.n)
        q = self.truck_net(torch.as_tensor(s, device=self.device))
        return q.argmax(1).cpu().numpy()

    # ---- dynamics --------------------------------------------------------
    def step(self, actions):
        """Returns obs, reward, done, infos. `infos` is a list of dicts for
        finished episodes. Finished envs are reset automatically."""
        B, n = self.B, self.n
        self.steps += 1
        reward = np.zeros(B, dtype=np.float32)
        done = np.zeros(B, dtype=bool)
        fail_goal = np.zeros(B, dtype=bool)
        captured = np.zeros(B, dtype=bool)

        old = self.drone.copy()
        new = np.clip(self.drone + DRONE_MOVES[actions], 0, n - 1)
        cyc = (self.hist == new[:, None, :]).all(axis=2).any(axis=1)
        self.drone = new
        m0, m1 = self.phase == 0, self.phase == 1

        # --- phase 0 shaping / arrival
        if m0.any():
            od, nd = _manh(old, self.deliv), _manh(new, self.deliv)
            r = (C.R_DELIVERY_SHAPE * (od - nd) + C.R_DELIVERY_STEP
                 + C.R_DELIVERY_CYCLE * cyc)
            reward[m0] = r[m0]
            arrived = m0 & (nd == 0)
            reward[arrived] = C.R_DELIVERY_SUCCESS
            for i in np.nonzero(arrived)[0]:
                self.phase[i] = 1
                self.delivered[i] = True
                self._clear_hist(i, self.drone[i])
        # --- phase 1 shaping (envs that were already in phase 1)
        if m1.any():
            od, nd = _cheb(old, self.truck), _cheb(new, self.truck)
            pred = self.truck + self.tdir
            r = (C.R_INTERCEPT_STEP + C.R_INTERCEPT_SHAPE * (od - nd)
                 + C.R_INTERCEPT_PRED * (1.0 - _cheb(new, pred) / n)
                 + C.R_INTERCEPT_NEAR * (nd <= C.NEAR_RADIUS))
            reward[m1] = r[m1]
            captured |= m1 & (nd <= self.cap_r)
        for i in np.nonzero(~captured)[0]:
            self._push(i, self.drone[i])

        # --- truck moves every `period` steps
        mv = np.nonzero((self.steps % self.period == 0)
                        & (self.truck != self.goal).any(axis=1))[0]
        if len(mv):
            a = self._truck_actions(mv)
            mvec = TRUCK_MOVES[a]
            nt = np.clip(self.truck[mv] + mvec, 0, n - 1)
            self.tdir[mv] = np.where((nt == self.truck[mv]).all(1, keepdims=True),
                                     0, mvec)
            self.truck[mv] = nt
        in1 = self.phase == 1
        captured |= in1 & (_cheb(self.drone, self.truck) <= self.cap_r) & ~captured
        at_goal = (self.truck == self.goal).all(axis=1)

        # --- terminal conditions
        for i in np.nonzero(captured)[0]:
            early = (self.max_steps - self.steps[i]) / self.max_steps
            gd = _manh(self.truck[i], self.goal[i])
            pen = max(0, 20 - gd) / 20.0
            reward[i] = (C.R_INTERCEPT_BASE + C.R_INTERCEPT_EARLY * early
                         - C.R_INTERCEPT_GOAL_PEN * pen)
        done |= captured
        lost = at_goal & ~captured
        timeout = (self.steps >= self.max_steps) & ~done & ~lost
        fail = lost | timeout
        fail_goal |= fail
        for i in np.nonzero(fail)[0]:
            reward[i] = (C.R_INTERCEPT_FAIL if self.phase[i] == 1
                         else C.R_DELIVERY_FAIL)
        done |= fail

        infos = []
        for i in np.nonzero(done)[0]:
            infos.append({
                "delivered": bool(self.delivered[i]),
                "intercepted": bool(captured[i]),
                "steps": int(self.steps[i]),
                "start": self.start[i].copy(), "goal": self.goal[i].copy(),
                "deliv": self.deliv[i].copy(),
                "drone": self.drone[i].copy(), "truck": self.truck[i].copy(),
            })
            self._reset_one(i)
        return self.obs(), reward, done, infos


# --------------------------------------------------------------------------
# PPO
# --------------------------------------------------------------------------
class PPOTrainer:
    def __init__(self, device, lr=C.PPO_LR):
        self.device = device
        self.net = UnifiedPPO().to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)

    @torch.no_grad()
    def act(self, obs, greedy=False):
        x = torch.as_tensor(obs, device=self.device)
        logits, value = self.net(x)
        dist = torch.distributions.Categorical(logits=logits)
        a = logits.argmax(1) if greedy else dist.sample()
        return a, dist.log_prob(a), value

    def collect(self, env, obs, steps):
        """Roll out `steps` steps in every env. Returns a dict of tensors
        shaped (T, B, ...), the final obs, and finished-episode infos."""
        buf = {k: [] for k in ("obs", "act", "logp", "val", "rew", "done")}
        infos = []
        for _ in range(steps):
            a, lp, v = self.act(obs)
            nobs, r, d, inf = env.step(a.cpu().numpy())
            buf["obs"].append(torch.as_tensor(obs, device=self.device))
            buf["act"].append(a)
            buf["logp"].append(lp)
            buf["val"].append(v)
            buf["rew"].append(torch.as_tensor(r, device=self.device))
            buf["done"].append(torch.as_tensor(d, dtype=torch.float32,
                                               device=self.device))
            infos += inf
            obs = nobs
        out = {k: torch.stack(v) for k, v in buf.items()}
        return out, obs, infos

    @torch.no_grad()
    def gae(self, buf, last_obs):
        _, last_v = self.net(torch.as_tensor(last_obs, device=self.device))
        T = buf["rew"].shape[0]
        adv = torch.zeros_like(buf["rew"])
        g = torch.zeros_like(last_v)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else buf["val"][t + 1]
            nt = 1.0 - buf["done"][t]
            delta = buf["rew"][t] * C.REWARD_SCALE + C.GAMMA * nv * nt - buf["val"][t]
            g = delta + C.GAMMA * C.GAE_LAMBDA * nt * g
            adv[t] = g
        return adv, adv + buf["val"]

    def update(self, buf, last_obs):
        adv, ret = self.gae(buf, last_obs)
        obs = buf["obs"].flatten(0, 1)
        act, logp0 = buf["act"].flatten(), buf["logp"].flatten()
        adv, ret = adv.flatten(), ret.flatten()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        N = len(obs)
        ent_sum, cnt = 0.0, 0
        for _ in range(C.PPO_EPOCHS):
            perm = torch.randperm(N, device=self.device)
            for s in range(0, N, C.PPO_MINIBATCH):
                i = perm[s:s + C.PPO_MINIBATCH]
                logits, v = self.net(obs[i])
                dist = torch.distributions.Categorical(logits=logits)
                lp = dist.log_prob(act[i])
                ratio = (lp - logp0[i]).exp()
                s1 = ratio * adv[i]
                s2 = ratio.clamp(1 - C.PPO_CLIP, 1 + C.PPO_CLIP) * adv[i]
                pol = -torch.min(s1, s2).mean()
                val = (ret[i] - v).pow(2).mean()
                ent = dist.entropy().mean()
                loss = pol + C.VALUE_COEF * val - C.ENTROPY_COEF * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), C.MAX_GRAD_NORM)
                self.opt.step()
                ent_sum += ent.item() * len(i)
                cnt += len(i)
        return ent_sum / max(1, cnt)
