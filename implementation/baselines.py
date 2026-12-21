"""Random and rule-based (expert.py, playing from the observation) agents, evaluated on the 100 test fights.

python baselines.py
"""

import csv
import math
import os

import numpy as np

from common import N_ACTIONS, RESULTS, TEST_EPISODES, TEST_SEED, evaluate, g
from expert import Expert

from boss_env import BOSS_STATES, KIND_NAMES, OBS


def direction_index(dx, dy):
    """Index 0..7 of the closest of the 8 directions (E, SE, S, SW, W, NW, N, NE; screen y points down)."""
    angle = math.atan2(dy, dx)
    return round(angle / (math.pi / 4)) % 8


def decode(obs):
    """Rebuild, from one observation, every State field expert.py reads (so it plays from the observation only)."""

    def o(name):
        return float(obs[OBS[name]])

    s = g.State(rng=None)
    s.px, s.py = o("player x") * g.W, o("player y") * g.H
    s.hp = round(o("player hp") * g.PLAYER_HP)
    s.stamina = o("stamina") * g.MAX_STAMINA
    s.flasks = round(o("flasks") * g.FLASKS)
    s.roll = round(o("rolling (fraction left)") * g.ROLL_FRAMES)
    s.attack = round(o("attacking (fraction left)") * g.ATTACK_FRAMES)
    s.drink = round(o("drinking (fraction left)") * g.DRINK_FRAMES)
    s.bx, s.by = s.px + o("boss dx") * g.W, s.py + o("boss dy") * g.H
    s.boss_hp = round(o("boss hp") * g.BOSS_HP)
    s.boss_state = BOSS_STATES[int(np.argmax(obs[OBS["boss idle"] : OBS["boss stagger"] + 1]))]
    kinds = obs[OBS["kind slam"] : OBS["kind lunge"] + 1]
    if kinds.max() > 0:
        s.boss_kind = KIND_NAMES[int(np.argmax(kinds))]
    if s.boss_state == "release":
        s.boss_timer_total = g.KINDS[s.boss_kind][2]
        s.boss_timer = round(o("release left") * s.boss_timer_total)
    s.tx, s.ty = s.px + o("target dx") * g.W, s.py + o("target dy") * g.H
    s.ax, s.ay = o("aim x"), o("aim y")
    s.sx, s.sy = s.px + o("release start dx") * g.W, s.py + o("release start dy") * g.H
    return s


def expert_policy():
    """The rule-based reference player (expert.py), reading only the observation."""
    player = Expert()

    def policy(obs):
        if obs[OBS["time left"]] == 1.0:  # first observation of a fight
            player.reset()
        return player.act(decode(obs))

    return policy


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
