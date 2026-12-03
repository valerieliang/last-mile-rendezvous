"""Truck agent: DQN with prioritized replay on an N x N grid (paper Sec. Truck Agent)."""
import numpy as np
import torch
import torch.nn as nn

from . import config as C

TRUCK_MOVES = np.array(C.TRUCK_MOVES, dtype=np.int64)


class TruckQNet(nn.Module):
    """4 -> 256 -> 128 -> 4 MLP with ReLU."""

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(4, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 4))

    def forward(self, x):
        return self.model(x)


def truck_state(pos, goal, n):
    """State (row, col, goal_row - row, goal_col - col) / n. Arrays (B, 2)."""
    return np.concatenate([pos, goal - pos], axis=1).astype(np.float32) / n


def sample_distinct(rng, n, count):
    """Sample `count` start/goal pairs on the grid with start != goal."""
    a = rng.integers(0, n, size=(count, 2))
    b = rng.integers(0, n, size=(count, 2))
    same = (a == b).all(axis=1)
    while same.any():
        b[same] = rng.integers(0, n, size=(int(same.sum()), 2))
        same = (a == b).all(axis=1)
    return a, b


class TruckVecEnv:
    """Batched grid navigation env with the reward of Table 1."""

    def __init__(self, n_envs, grid_size, max_steps=C.TRUCK_MAX_STEPS, seed=0):
        self.B, self.n, self.max_steps = n_envs, grid_size, max_steps
        self.rng = np.random.default_rng(seed)
        self.pos, self.goal = sample_distinct(self.rng, self.n, self.B)
        self.steps = np.zeros(self.B, dtype=np.int64)
        self.hist = np.full((self.B, C.HISTORY_LEN, 2), -1, dtype=np.int64)
        self.hist_i = np.zeros(self.B, dtype=np.int64)
        for i in range(self.B):
            self._push(i, self.pos[i])

    def _push(self, i, p):
        self.hist[i, self.hist_i[i] % C.HISTORY_LEN] = p
        self.hist_i[i] += 1

    def _reset_one(self, i):
        a, b = sample_distinct(self.rng, self.n, 1)
        self.pos[i], self.goal[i] = a[0], b[0]
        self.steps[i] = 0
        self.hist[i] = -1
        self.hist_i[i] = 0
        self._push(i, self.pos[i])

    def state(self):
        return truck_state(self.pos, self.goal, self.n)

    def step(self, actions):
        """Returns (next_state, reward, done, success). States are terminal
        states for finished episodes; the env is reset afterwards and
        `state()` then returns the new episode's first state."""
        B, n = self.B, self.n
        self.steps += 1
        new = self.pos + TRUCK_MOVES[actions]
        oob = ((new < 0) | (new >= n)).any(axis=1)
        reward = np.zeros(B, dtype=np.float32)
        done = np.zeros(B, dtype=bool)
        success = np.zeros(B, dtype=bool)

        old_d = np.abs(self.pos - self.goal).sum(axis=1)
        new_c = np.where(oob[:, None], self.pos, new)
        new_d = np.abs(new_c - self.goal).sum(axis=1)
        cycle = (self.hist == new_c[:, None, :]).all(axis=2).any(axis=1)

        reached = (~oob) & (new_d == 0)
        shaped = (old_d - new_d) + C.R_TRUCK_STEP + C.R_TRUCK_CYCLE * cycle
        reward[:] = shaped
        reward[oob] = C.R_TRUCK_OOB
        reward[reached] = C.R_TRUCK_GOAL
        done |= reached
        success |= reached
        self.pos = new_c
        timeout = (self.steps >= self.max_steps) & ~done
        done |= timeout

        for i in np.nonzero(~oob)[0]:
            self._push(i, self.pos[i])
        term_state = self.state()
        for i in np.nonzero(done)[0]:
            self._reset_one(i)
        return term_state, reward, done, success


class PrioritizedReplay:
    """Proportional prioritized replay stored as tensors on `device`."""

    def __init__(self, capacity, device):
        self.cap, self.device = capacity, device
        self.s = torch.zeros(capacity, 4, device=device)
        self.s2 = torch.zeros(capacity, 4, device=device)
        self.a = torch.zeros(capacity, dtype=torch.long, device=device)
        self.r = torch.zeros(capacity, device=device)
        self.d = torch.zeros(capacity, device=device)
        self.prio = torch.zeros(capacity, device=device)
        self.ptr, self.size = 0, 0
        self.max_prio = 1.0
        self.beta = C.PER_BETA_START

    def add(self, s, a, r, s2, d):
        k = len(s)
        idx = (torch.arange(k, device=self.device) + self.ptr) % self.cap
        self.s[idx] = torch.as_tensor(s, device=self.device)
        self.s2[idx] = torch.as_tensor(s2, device=self.device)
        self.a[idx] = torch.as_tensor(a, device=self.device)
        self.r[idx] = torch.as_tensor(r, device=self.device)
        self.d[idx] = torch.as_tensor(d, dtype=torch.float32, device=self.device)
        self.prio[idx] = self.max_prio
        self.ptr = (self.ptr + k) % self.cap
        self.size = min(self.size + k, self.cap)

    def sample(self, batch):
        p = self.prio[:self.size] ** C.PER_ALPHA
        p = p / p.sum()
        idx = torch.multinomial(p, batch, replacement=True)
        w = (self.size * p[idx]) ** (-self.beta)
        w = w / w.max()
        self.beta = min(1.0, self.beta + C.PER_BETA_INC)
        return idx, w

    def update(self, idx, td_abs):
        new = td_abs + C.PER_EPS
        self.prio[idx] = new
        self.max_prio = max(self.max_prio, float(new.max()))


class TruckAgent:
    def __init__(self, device, lr=C.DQN_LR, batch=C.DQN_BATCH,
                 replay=C.REPLAY_SIZE):
        self.device, self.batch = device, batch
        self.q = TruckQNet().to(device)
        self.target = TruckQNet().to(device)
        self.target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buf = PrioritizedReplay(replay, device)
        self.epsilon = C.EPS_START
        self.grad_steps = 0

    @torch.no_grad()
    def act(self, states, greedy=False):
        s = torch.as_tensor(states, device=self.device)
        a = self.q(s).argmax(1).cpu().numpy()
        if not greedy:
            rnd = np.random.random(len(a)) < self.epsilon
            a = np.where(rnd, np.random.randint(0, 4, len(a)), a)
        return a

    def train_step(self):
        if self.buf.size < self.batch:
            return None
        idx, w = self.buf.sample(self.batch)
        s, a, r, s2, d = (self.buf.s[idx], self.buf.a[idx], self.buf.r[idx],
                          self.buf.s2[idx], self.buf.d[idx])
        q = self.q(s).gather(1, a[:, None]).squeeze(1)
        with torch.no_grad():
            a2 = self.q(s2).argmax(1, keepdim=True)          # double DQN
            q2 = self.target(s2).gather(1, a2).squeeze(1)
            tgt = r + C.GAMMA * q2 * (1.0 - d)
        td = q - tgt
        loss = (w * td.pow(2)).mean()
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        self.buf.update(idx, td.detach().abs())
        self.grad_steps += 1
        if self.grad_steps % C.TARGET_UPDATE == 0:
            self.target.load_state_dict(self.q.state_dict())
        return loss.item()

    def decay_epsilon(self, n_episodes):
        self.epsilon = max(C.EPS_END, self.epsilon * C.EPS_DECAY ** n_episodes)


@torch.no_grad()
def evaluate_truck(net, device, grid_size, episodes=500, n_envs=50, seed=123):
    """Greedy success rate of a trained Q-network."""
    env = TruckVecEnv(n_envs, grid_size, seed=seed)
    done_eps = succ = 0
    while done_eps < episodes:
        s = torch.as_tensor(env.state(), device=device)
        a = net(s).argmax(1).cpu().numpy()
        _, _, done, ok = env.step(a)
        done_eps += int(done.sum())
        succ += int(ok.sum())
    return succ / max(1, done_eps)
