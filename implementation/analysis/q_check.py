"""Q(s, a) vs Monte-Carlo action values on 30 sampled states (report sec. 19).

python analysis/q_check.py <checkpoint>
"""

import copy
import os
import random
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # implementation/
from common import N_ACTIONS, N_OBS, TEST_SEED, BossFightEnv, greedy, mlp

GAMMA, ROLLOUTS, HORIZON, N_STATES = 0.99, 4, 300, 30
path = sys.argv[1]
is_q = "dqn" in path
net = mlp(N_OBS, N_ACTIONS) if is_q else mlp(N_OBS, N_ACTIONS, hidden=64, activation=nn.Tanh)
net.load_state_dict(torch.load(path))
policy = greedy(net)

# states visited by the greedy policy on test fights, every 7th step
env = BossFightEnv()
states = []
for f in range(40):
    obs, _ = env.reset(seed=TEST_SEED + f)
    done = False
    t = 0
    while not done and len(states) < N_STATES:
        if t > 5 and t % 7 == 0:
            states.append(copy.deepcopy(env))
        obs, _, a, b, _ = env.step(policy(obs))
        done = a or b
        t += 1
    if len(states) >= N_STATES:
        break


def rollout(e, first):
    obs, r, term, trunc, _ = e.step(first)
    G = r
    disc = GAMMA
    for _ in range(HORIZON):
        if term or trunc:
            break
        obs, r, term, trunc, _ = e.step(policy(obs))
        G += disc * r
        disc *= GAMMA
    return G


def ranks(x):
    return np.argsort(np.argsort(x))


agree, regret, gap, spread, err, bias, rho, qgap = [], [], [], [], [], [], [], []
for k, e0 in enumerate(states):
    mc = np.zeros(N_ACTIONS)
    for a in range(N_ACTIONS):
        for j in range(ROLLOUTS):
            e = copy.deepcopy(e0)
            e.s.rng = random.Random(1000 * k + j)
            mc[a] += rollout(e, a) / ROLLOUTS
    with torch.no_grad():
        q = net(torch.from_numpy(e0.observe())).numpy()
    s = np.sort(mc)[::-1]
    gap.append(s[0] - s[1])
    spread.append(s[0] - np.median(mc))
    agree.append(q.argmax() == mc.argmax())
    regret.append(mc.max() - mc[q.argmax()])
    rho.append(np.corrcoef(ranks(q), ranks(mc))[0, 1])
    if is_q:
        err.append(np.abs(q - mc).mean())
        bias.append((q - mc).mean())
        qs = np.sort(q)[::-1]
        qgap.append(qs[0] - qs[1])
print(
    f"{path}: {len(states)} states | true best-2nd gap median {np.median(gap):.3f} | true best-median {np.median(spread):.3f} | "
    f"net argmax = true best {np.mean(agree):.0%} | regret of net action {np.mean(regret):.3f} | rank corr {np.nanmean(rho):.2f}"
    + (
        f" | Q abs err {np.mean(err):.3f} bias {np.mean(bias):+.3f} | Q best-2nd gap median {np.median(qgap):.4f}"
        if is_q
        else ""
    ),
    flush=True,
)
