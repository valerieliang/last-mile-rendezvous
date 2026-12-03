"""Fast sanity checks. Run: python -m unittest discover -s tests"""
import unittest

import numpy as np
import torch

from lmr import config as C
from lmr.drone import PPOTrainer, UnifiedPPO, UnifiedVecEnv
from lmr.truck import TruckAgent, TruckQNet, TruckVecEnv

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SmokeTests(unittest.TestCase):
    def test_truck_env_and_dqn_step(self):
        env = TruckVecEnv(4, 8, max_steps=50)
        agent = TruckAgent(DEV, batch=16, replay=256)
        s = env.state()
        for _ in range(40):
            a = agent.act(s)
            s2, r, d, ok = env.step(a)
            agent.buf.add(s, a, r, s2, d)
            s = env.state()
        self.assertIsNotNone(agent.train_step())

    def test_phase_flag_routes_heads(self):
        net = UnifiedPPO()
        x = torch.rand(2, C.OBS_DIM)
        x[0, -1], x[1, -1] = 0.0, 1.0
        with torch.no_grad():
            logits, _ = net(x)
            f = net.encoder(x)
            self.assertTrue(torch.allclose(logits[0], net.delivery_actor(f)[0]))
            self.assertTrue(torch.allclose(logits[1], net.intercept_actor(f)[1]))

    def test_unified_env_obs_and_ppo_update(self):
        truck = TruckQNet().to(DEV)
        env = UnifiedVecEnv(4, 10, truck, DEV, seed=0)
        o = env.obs()
        self.assertEqual(o.shape, (4, C.OBS_DIM))
        self.assertTrue((o[:, -1] == 0).all())
        tr = PPOTrainer(DEV)
        buf, o, _ = tr.collect(env, o, 16)
        self.assertTrue(np.isfinite(tr.update(buf, o)))


if __name__ == "__main__":
    unittest.main()
