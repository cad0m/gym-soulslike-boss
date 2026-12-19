"""Re-test agents on 100 fresh fights (seeds 500000+) never used for any decision (report sec. 23).

python analysis/retest.py out.csv <checkpoint | rule-based | random> ...
"""

import csv
import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines import rule_based  # noqa: E402
from common import N_ACTIONS, N_OBS, evaluate, greedy, mlp  # noqa: E402

FRESH_SEED = 500_000
EPISODES = 100


def load(what):
    if what == "rule-based":
        return rule_based
    if what == "random":
        rng = np.random.default_rng(0)
        return lambda obs: int(rng.integers(N_ACTIONS))
    name = os.path.basename(what)
    net = mlp(N_OBS, N_ACTIONS) if "dqn" in name else mlp(N_OBS, N_ACTIONS, hidden=64, activation=nn.Tanh)
    net.load_state_dict(torch.load(what))
    return greedy(net)


out, agents = sys.argv[1], sys.argv[2:]
with open(out, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["agent", "win_rate", "mean_return", "boss_hp_left"])
    for what in agents:
        win_rate, mean_return, boss_hp = evaluate(load(what), EPISODES, FRESH_SEED)
        writer.writerow([what.replace("\\", "/"), win_rate, round(mean_return, 4), boss_hp])
        f.flush()
        print(f"{what}: {win_rate:.0%}", flush=True)
