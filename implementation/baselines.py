"""Random and rule-based (expert.py, playing from the observation) agents, evaluated on the 100 test fights.

python baselines.py
"""

import csv
import math
import os

import numpy as np

from common import N_ACTIONS, RESULTS, TEST_EPISODES, TEST_SEED, evaluate
from expert import Expert


def direction_index(dx, dy):
    """Index 0..7 of the closest of the 8 directions (E, SE, S, SW, W, NW, N, NE; screen y points down)."""
    angle = math.atan2(dy, dx)
    return round(angle / (math.pi / 4)) % 8


def expert_policy():
    """A new rule-based reference player (expert.py). It reads only the observation."""
    return Expert().act


rule_based = expert_policy()


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    def random_policy(obs):
        return int(rng.integers(N_ACTIONS))

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "baselines.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["agent", "win_rate", "mean_return", "boss_hp_left"])
        for name, policy in [("random", random_policy), ("rule-based", rule_based)]:
            win_rate, mean_return, boss_hp = evaluate(policy, TEST_EPISODES, TEST_SEED)
            writer.writerow([name, win_rate, mean_return, boss_hp])
            print(
                f"{name:10s}: win rate {win_rate:6.1%}   mean return {mean_return:+.3f}   boss hp left {boss_hp:5.1f}"
            )
    print("saved", path)
