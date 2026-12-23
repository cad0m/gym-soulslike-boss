"""Win rate on the 100 test fights with the wind-up timers set to 0 (report sec. 23; the v0 run used obs 17-18, tag v0).

python analysis/timer_ablation.py <round-6 checkpoint folder> <round-8 checkpoint folder>
"""

import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # implementation/
from baselines import rule_based
from common import N_ACTIONS, N_OBS, TEST_EPISODES, TEST_SEED, BossFightEnv, greedy, mlp

from boss_env import OBS

env = BossFightEnv()
env.reset(seed=1)
env.s.hp = 40
print("heal reward at 40 HP:", round(env.step(18)[1], 3))


def net(p):
    n = mlp(N_OBS, N_ACTIONS, hidden=64, activation=nn.Tanh)
    n.load_state_dict(torch.load(p))
    return greedy(n)


def wins(policy, zero):
    w = 0
    for f in range(TEST_EPISODES):
        obs, _ = env.reset(seed=TEST_SEED + f)
        done = False
        while not done:
            if zero:
                obs = obs.copy()
                obs[[OBS["wind progress"], OBS["release progress"], OBS["release time"]]] = 0
            obs, _, t, tr, info = env.step(policy(obs))
            done = t or tr
        w += info["result"] == "victory"
    return w


for name, p in [
    ("rule-based", rule_based),
    ("PPO g0.997 s1 final", net(sys.argv[2] + "/ppo_gamma0.997_seed1_3000320.pt")),
    ("PPO r6 s0 final", net(sys.argv[1] + "/ppo_seed0_4001792.pt")),
]:
    print(name, "normal", wins(p, False), "% | timer zeroed", wins(p, True), "%", flush=True)
