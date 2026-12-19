"""Random and hand-written rule-based agents, evaluated on the 100 test fights.

python baselines.py
"""

import csv
import math
import os

import numpy as np

from common import N_ACTIONS, RESULTS, TEST_EPISODES, TEST_SEED, evaluate, g

ROLL_WHEN = (g.ROLL_IFRAMES - 2) / g.FPS  # roll this close to the hit, so the invincible frames cover it
ATTACK_DISTANCE = 95  # a bit less than the 110 px attack range
HEAL_BELOW = 0.5  # drink a flask under half HP


def direction_index(dx, dy):
    """Index 0..7 of the closest of the 8 directions (E, SE, S, SW, W, NW, N, NE; screen y points down)."""
    angle = math.atan2(dy, dx)
    return round(angle / (math.pi / 4)) % 8


def rule_based(obs):
    # undo the scaling of boss_env.observe() to get pixels and seconds back
    dx = obs[4] * g.W  # boss minus player
    dy = obs[5] * g.H
    dist = math.hypot(dx, dy)
    hp = obs[7]
    stamina = obs[8] * g.MAX_STAMINA
    flasks = obs[9]
    boss_wind = obs[12] == 1
    boss_idle = obs[11] == 1
    slam, lunge, sweep = obs[14] == 1, obs[15] == 1, obs[16] == 1
    seconds_left = obs[18]
    aim_x, aim_y = obs[19], obs[20]
    rolling = obs[24] > 0
    attacking = obs[26] > 0

    if rolling or attacking:
        return 0

    # 1. an attack is about to land: roll out of it
    if boss_wind and seconds_left <= ROLL_WHEN:
        in_danger = lunge or (slam and dist < g.SLAM_RADIUS + 20) or (sweep and dist < g.SWEEP_RANGE + 20)
        if in_danger and stamina >= g.ROLL_COST:
            if lunge:
                away = direction_index(-aim_y, aim_x)  # sideways to the charge
            else:
                away = direction_index(-dx, -dy)  # straight away from the boss
            return 9 + away

    # 2. low HP and nothing about to hit: heal
    if hp < HEAL_BELOW and flasks > 0 and not boss_wind:
        return 18

    # 3. boss recovering and close: hit it, but keep enough stamina for the next roll
    if boss_idle and dist < ATTACK_DISTANCE and stamina >= g.ATTACK_COST + g.ROLL_COST:
        return 17

    # 4. otherwise walk to the boss (or wait if already close)
    if dist > ATTACK_DISTANCE - 20:
        return 1 + direction_index(dx, dy)
    return 0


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
