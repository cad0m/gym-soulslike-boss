"""First won test fight of a checkpoint (used to pick GIF fights).

python analysis/first_win.py <checkpoint>
"""

import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # implementation/
from common import N_ACTIONS, N_OBS, TEST_SEED, BossFightEnv, greedy, mlp

path = sys.argv[1]
net = mlp(N_OBS, N_ACTIONS) if "dqn" in path else mlp(N_OBS, N_ACTIONS, hidden=64, activation=nn.Tanh)
net.load_state_dict(torch.load(path))
policy = greedy(net)
env = BossFightEnv()
for f in range(100):
    obs, _ = env.reset(seed=TEST_SEED + f)
    done = False
    while not done:
        obs, _, t, tr, info = env.step(policy(obs))
        done = t or tr
    if info["result"] == "victory":
        print(path, TEST_SEED + f, env.steps)
        break
