"""Discounted value of several play styles under different gammas (report sec. 21).

python analysis/gamma_values.py <round-6 checkpoint folder> <round-7 checkpoint folder>
"""

import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # implementation/
from balance import face_tank
from baselines import rule_based
from common import N_ACTIONS, N_OBS, TEST_EPISODES, TEST_SEED, BossFightEnv, greedy, mlp

GAMMAS = [0.98, 0.99, 0.995, 0.997, 0.998, 0.999]


def net(path):
    n = mlp(N_OBS, N_ACTIONS) if "dqn" in path else mlp(N_OBS, N_ACTIONS, hidden=64, activation=nn.Tanh)
    n.load_state_dict(torch.load(path))
    return greedy(n)


R6, R7 = sys.argv[1] + "/", sys.argv[2] + "/"  # round-6 and round-7 checkpoint folders
agents = [
    ("rule-based (dodger)", rule_based),
    ("face-tank script", face_tank()),
    ("PPO s0 final: fast winner", net(R6 + "ppo_seed0_4001792.pt")),
    ("PPO s1 final: slow winner", net(R6 + "ppo_seed1_4001792.pt")),
    ("A2C r6 s0 final: tank", net(R6 + "a2c_seed0_4000000.pt")),
    ("A2C r7 s2 final", net(R7 + "a2c_seed2_4000000.pt")),
    ("A2C r7 s1 final: hider", net(R7 + "a2c_seed1_4000000.pt")),
    ("DQN s0 final: dies", net(R6 + "dqn_seed0_4000000.pt")),
]
env = BossFightEnv()
print(f"{'agent':28s} win  time  dead  len(s) | " + "  ".join(f"g={g}" for g in GAMMAS))
for name, policy in agents:
    vals = np.zeros(len(GAMMAS))
    ends = {"victory": 0, "dead": 0, "": 0}
    lens = []
    for f in range(TEST_EPISODES):
        obs, _ = env.reset(seed=TEST_SEED + f)
        rewards = []
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs))
            rewards.append(r)
            done = term or trunc
        ends[info["result"]] += 1
        lens.append(len(rewards))
        for i, g in enumerate(GAMMAS):
            G = float(np.sum(np.array(rewards) * g ** np.arange(len(rewards))))
            if trunc:
                G -= env.time_penalty * g ** len(rewards) / (1 - g)
            vals[i] += G / TEST_EPISODES
    print(
        f"{name:28s} {ends['victory']:3d}  {ends['']:4d}  {ends['dead']:4d}  {np.mean(lens) / 15:5.1f} | "
        + "  ".join(f"{v:+8.3f}" for v in vals),
        flush=True,
    )
