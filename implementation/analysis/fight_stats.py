"""Fight statistics on the 100 test fights: wins, damage, hits, flasks, rolls, attacks, top actions.

python analysis/fight_stats.py <checkpoint> [<checkpoint> ...]
"""

import collections
import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # implementation/
from common import N_ACTIONS, N_OBS, TEST_EPISODES, TEST_SEED, BossFightEnv, g, greedy, mlp

from boss_env import ACTION_NAMES

stats = collections.Counter()
real_update = g.update


def counting_update(s, *a):
    hp, boss, flasks, roll, att, drink = s.hp, s.boss_hp, s.flasks, s.roll, s.attack, s.drink
    real_update(s, *a)
    healed = min(g.PLAYER_HP, hp + g.HEAL_AMOUNT) - hp if drink == 1 else 0  # a drink lands when it ends (v1)
    stats["flasks"] += s.flasks < flasks
    stats["healed"] += healed
    if s.hurt == g.HURT_FLASH:  # only boss hits set the full red flash
        stats["taken"] += hp + healed - s.hp
        stats["hits"] += 1
    stats["dealt"] += max(0, boss - s.boss_hp)
    stats["rolls"] += s.roll == g.ROLL_FRAMES and roll != g.ROLL_FRAMES
    stats["attacks"] += s.attack == g.ATTACK_FRAMES and att != g.ATTACK_FRAMES


g.update = counting_update


def load(path):
    if "dqn" in path:
        net = mlp(N_OBS, N_ACTIONS)
    else:
        net = mlp(N_OBS, N_ACTIONS, hidden=64, activation=nn.Tanh)
    net.load_state_dict(torch.load(path))
    return greedy(net)


def run(name, policy):
    stats.clear()
    env = BossFightEnv()
    ends = collections.Counter()
    acts = collections.Counter()
    secs = []
    for f in range(TEST_EPISODES):
        obs, _ = env.reset(seed=TEST_SEED + f)
        done = False
        while not done:
            a = policy(obs)
            acts[a] += 1
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        ends[info["result"] or "time limit"] += 1
        secs.append(env.steps / 15)
    n = TEST_EPISODES
    tot = sum(acts.values())
    top = ", ".join(f"{ACTION_NAMES[a]} {c / tot:.0%}" for a, c in acts.most_common(4))
    print(
        f"| {name} | {ends['victory']} % | {np.mean(secs):.1f} s | {stats['taken'] / n:.0f} | {stats['hits'] / n:.1f} | {stats['flasks'] / n:.1f} | "
        f"{stats['dealt'] / n:.0f} | {stats['rolls'] / n:.1f} | {stats['attacks'] / n:.1f} | "
        + ", ".join(f"{k} {v}" for k, v in ends.most_common())
        + f" | {top}",
        flush=True,
    )


for path in sys.argv[1:]:
    run(path.split("/")[-1][:-3], load(path))
