"""How does an agent avoid the boss's attacks? Each attack is classified by replaying copies of the game.

python analysis/dodge_stats.py <checkpoint | rule-based | random> [...] [--fights 50] [--seed 200000] [--sampled]

For every attack (from the boss leaving idle / stagger to reaching idle / stagger again):
- hit:   the player was hit (the full red flash, set only by boss hits);
- free:  a player standing still from the start of the tell would not have been hit (spacing, or a miss);
- late:  avoided, but a player frozen at the start of the release would have been hit: the agent avoided it by acting
         after the lock;
- early: avoided, and freezing at the start of the release would also have been safe (it acted before the lock).
Avoided attacks are also split into "i-frames saved it" (one of the hit frames replayed without invincibility hits)
and "moved out". The kind is the one that really came. The replays use copies of the real state, so they do not depend on how game.py orders its checks.
"""

import argparse
import collections
import copy
import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # implementation/
from baselines import expert_policy
from common import N_ACTIONS, N_OBS, BossFightEnv, g, greedy, mlp, sampled

IDLE = (0.0, 0.0, False, False, False)
CALM = ("idle", "stagger")  # the boss is between attacks
real_update = g.update
real_invincible = g.invincible


def hit_if_frozen(state):
    """Would a player who does nothing from this state on be hit before the current attack is over?"""
    s = copy.deepcopy(state)
    passed = False
    for _ in range(600):
        before = s.boss_state
        real_update(s, *IDLE)
        if s.hurt == g.HURT_FLASH:
            return True
        passed = passed or before not in CALM
        if s.result or (passed and s.boss_state in CALM):
            return False
    return False


def hit_without_iframes(state, inputs):
    """Replay one frame with the player's invincibility switched off: is the player hit?"""
    s = copy.deepcopy(state)
    g.invincible = lambda _: False
    try:
        real_update(s, *inputs)
    finally:
        g.invincible = real_invincible
    return s.hurt == g.HURT_FLASH


class Recorder:
    """Wraps game.update: keeps (state before, inputs) for the current attack and classifies it when it ends."""

    def __init__(self):
        self.attacks = []
        self.frames = None  # [(state before the frame, inputs)] of the current attack
        self.info = None

    def __call__(self, s, *inputs):
        before = s.boss_state
        if before in CALM and self.frames is not None:
            self.frames = None
        snapshot = copy.deepcopy(s) if (before not in CALM or self.frames is None) else None
        real_update(s, *inputs)
        if before in CALM and s.boss_state not in CALM:  # a tell starts
            self.frames = [(snapshot, inputs)]
            self.info = dict(kind=s.boss_kind, tell=s.boss_timer_total, hit=False, hit_frame=None, release_frame=None)
            return
        if self.frames is None:
            return
        if before not in CALM:
            self.frames.append((snapshot, inputs))
        a = self.info
        if before != "release" and s.boss_state == "release":
            a["release_frame"] = len(self.frames)  # index of the first frame played in "release"
        if before == "release" and s.boss_state in ("attack", "stagger"):
            a["hit_frame"] = len(self.frames) - 1  # the first frame on which the hitbox was checked
        if s.hurt == g.HURT_FLASH:
            a["hit"] = True
        if s.boss_state in CALM or s.result:
            self.finish()

    def finish(self):
        a, frames = self.info, self.frames
        self.frames = None
        if a["hit_frame"] is None:  # the fight ended before this attack's hit frame
            return
        a["free"] = not a["hit"] and not hit_if_frozen(frames[0][0])
        a["late"] = None
        a["iframes"] = False
        if not a["hit"] and not a["free"]:
            start = a["release_frame"] if a["release_frame"] is not None else 0
            a["late"] = hit_if_frozen(frames[start][0])
            a["iframes"] = any(hit_without_iframes(*frame) for frame in frames[a["hit_frame"] :])
        self.attacks.append(a)


def load(what):
    if what == "rule-based":
        return lambda: expert_policy()
    if what == "random":
        return lambda: (lambda obs, rng=np.random.default_rng(0): int(rng.integers(N_ACTIONS)))
    name = os.path.basename(what)
    net = mlp(N_OBS, N_ACTIONS) if "dqn" in name else mlp(N_OBS, N_ACTIONS, hidden=64, activation=nn.Tanh)
    net.load_state_dict(torch.load(what))
    return lambda: sampled(net) if args.sampled and "dqn" not in name else greedy(net)


def share(n, d):
    return f"{n / d:5.0%}" if d else "    -"


def report(name, attacks, results):
    print(f"\n== {name}: {dict(results)}")
    print(f"   {'attacks':14s} {'n':>5s} {'hit':>6s} {'free':>6s} {'late':>6s} {'early':>6s} | {'late/avoided':>12s} {'i-frames/avoided':>16s}")
    groups = [(k, [a for a in attacks if a["kind"] == k]) for k in ("slam", "quake", "lunge")]
    groups += [("tell <= 24 f", [a for a in attacks if a["tell"] <= 24]), ("tell > 24 f", [a for a in attacks if a["tell"] > 24])]
    groups += [("all", attacks)]
    for label, group in groups:
        n = len(group)
        hit = sum(a["hit"] for a in group)
        free = sum(a["free"] for a in group)
        late = sum(a["late"] is True for a in group)
        early = sum(a["late"] is False for a in group)
        avoided = n - hit
        iframes = sum(a["iframes"] for a in group)
        print(
            f"   {label:14s} {n:5d} {share(hit, n):>6s} {share(free, n):>6s} {share(late, n):>6s} {share(early, n):>6s} |"
            f" {share(late, avoided):>12s} {share(iframes, avoided):>16s}"
        )


parser = argparse.ArgumentParser()
parser.add_argument("agents", nargs="+")
parser.add_argument("--fights", type=int, default=50)
parser.add_argument("--seed", type=int, default=200_000)
parser.add_argument("--sampled", action="store_true", help="actor-critic checkpoints: sample actions instead of argmax")
args = parser.parse_args()

for what in args.agents:
    make_policy = load(what)
    recorder = Recorder()
    g.update = recorder
    results = collections.Counter()
    env = BossFightEnv()
    try:
        for fight in range(args.fights):
            policy = make_policy()
            obs, _ = env.reset(seed=args.seed + fight)
            done = False
            while not done:
                obs, _, done, _, info = env.step(policy(obs))
            results[info["result"]] += 1
    finally:
        g.update = real_update
    report(what, recorder.attacks, results)
