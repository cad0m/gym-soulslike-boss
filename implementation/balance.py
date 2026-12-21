"""Balance study: scripted agents play the 100 test fights with game constants changed in memory.

python balance.py
"""

import math

import numpy as np

import baselines
from baselines import direction_index, rule_based
from common import TEST_EPISODES, TEST_SEED, BossFightEnv, g

from boss_env import OBS

KNOBS = [
    "BOSS_HP",
    "SLAM_DAMAGE",
    "LUNGE_DAMAGE",
    "SWEEP_DAMAGE",
    "RECOVER_MIN",
    "RECOVER_MAX",
    "HEAL_AMOUNT",
    "FLASKS",
    "STAMINA_REGEN",
    "ATTACK_COST",
    "ROLL_COST",
    "ROLL_IFRAMES",
]
DEFAULT = {name: getattr(g, name) for name in KNOBS}


def face_tank(heal_at=0.5):
    def policy(obs):
        dx, dy = obs[OBS["boss dx"]] * g.W, obs[OBS["boss dy"]] * g.H
        if (
            obs[OBS["rolling (fraction left)"]] > 0 or obs[OBS["attacking (fraction left)"]] > 0
        ):  # busy rolling or attacking
            return 0
        if obs[OBS["player hp"]] < heal_at and obs[OBS["flasks"]] > 0:
            return 18
        if math.hypot(dx, dy) > 95:
            return 1 + direction_index(dx, dy)
        return 17

    return policy


def blind_roller(obs):
    dx, dy = obs[OBS["boss dx"]] * g.W, obs[OBS["boss dy"]] * g.H
    if obs[OBS["rolling (fraction left)"]] > 0 or obs[OBS["attacking (fraction left)"]] > 0:
        return 0
    if (
        obs[OBS["boss wind"]] == 1 and obs[OBS["stamina"]] * g.MAX_STAMINA >= g.ROLL_COST
    ):  # boss winds up: roll away now
        return 9 + direction_index(-dx, -dy)
    if obs[OBS["player hp"]] < 0.5 and obs[OBS["flasks"]] > 0:
        return 18
    if math.hypot(dx, dy) > 95:
        return 1 + direction_index(dx, dy)
    return 17


def roll_spammer(obs):
    dx, dy = obs[OBS["boss dx"]] * g.W, obs[OBS["boss dy"]] * g.H
    if obs[OBS["rolling (fraction left)"]] > 0 or obs[OBS["attacking (fraction left)"]] > 0:
        return 0
    if obs[OBS["stamina"]] * g.MAX_STAMINA >= g.ROLL_COST + g.ATTACK_COST and math.hypot(dx, dy) < 95:
        return 17
    if obs[OBS["stamina"]] * g.MAX_STAMINA >= g.ROLL_COST:
        return 9 + direction_index(-dx, -dy)
    if math.hypot(dx, dy) > 95:
        return 1 + direction_index(dx, dy)
    return 17


def apply(damage=1.0, recovery=1.0, **constants):
    """Reset every knob to its game.py value, then scale boss damage / recovery and set the given constants."""
    for name, value in DEFAULT.items():
        setattr(g, name, value)
    for name in ["SLAM_DAMAGE", "LUNGE_DAMAGE", "SWEEP_DAMAGE"]:
        setattr(g, name, round(DEFAULT[name] * damage))
    g.RECOVER_MIN = round(DEFAULT["RECOVER_MIN"] * recovery)
    g.RECOVER_MAX = round(DEFAULT["RECOVER_MAX"] * recovery)
    for name, value in constants.items():
        setattr(g, name, value)
    baselines.ROLL_WHEN = (g.ROLL_IFRAMES - 2) / g.FPS  # the rule-based agent follows the i-frame change


def play(policy):
    """Win rate and mean fight length (s) on the 100 test fights."""
    env = BossFightEnv()
    wins = 0
    seconds = []
    for fight in range(TEST_EPISODES):
        env.reset(seed=TEST_SEED + fight)
        env.s.boss_hp, env.s.flasks = g.BOSS_HP, g.FLASKS  # State's defaults were fixed when game.py was imported
        obs = env.observe()
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(policy(obs))
            done = terminated or truncated
        wins += info["result"] == "victory"
        seconds.append(env.steps / 15)
    return wins / TEST_EPISODES, float(np.mean(seconds))


def table(title, configs, agents):
    print(f"\n{title}")
    print(f"  {'setting':30s}" + "".join(f" | {name:>18s}" for name, _ in agents))
    for label, settings in configs:
        apply(**settings)
        cells = []
        for _, policy in agents:
            win_rate, seconds = play(policy)
            cells.append(f"{win_rate:4.0%} ({seconds:4.1f} s)")
        print(f"  {label:30s}" + "".join(f" | {cell:>18s}" for cell in cells))
    apply()


if __name__ == "__main__":
    pair = [("face-tank", face_tank()), ("rule-based", rule_based)]
    table("1. Boss HP", [(str(v), dict(BOSS_HP=v)) for v in [100, 140, 200]], pair)
    table("2. Boss damage (x all 3 attacks)", [(f"x{v}", dict(damage=v)) for v in [1.0, 1.5, 2.0]], pair)
    table("3. Boss recovery time", [(f"x{v}", dict(recovery=v)) for v in [1.0, 0.5, 0.25]], pair)
    table("4. Flask heal", [(str(v), dict(HEAL_AMOUNT=v)) for v in [45, 35, 25]], pair)
    table("5. Number of flasks", [(str(v), dict(FLASKS=v)) for v in [3, 2, 1]], pair)
    table("6. Stamina regen", [(str(v), dict(STAMINA_REGEN=v)) for v in [35, 28, 20]], pair)
    table("7. Attack stamina cost", [(str(v), dict(ATTACK_COST=v)) for v in [20, 30, 35]], pair)
    table("8. Roll stamina cost", [(str(v), dict(ROLL_COST=v)) for v in [25, 20, 15]], pair)
    table("9. Roll invincible frames", [(str(v), dict(ROLL_IFRAMES=v)) for v in [10, 13, 16]], pair)

    tanks = [
        ("tank heal@50%", face_tank(0.5)),
        ("tank heal@70%", face_tank(0.7)),
        ("tank heal@85%", face_tank(0.85)),
        ("rule-based", rule_based),
    ]
    table(
        "10. Combinations vs smarter tanks",
        [
            ("default", {}),
            ("dmg x2 + roll 20", dict(damage=2.0, ROLL_COST=20)),
            ("dmg x2 + roll 20 + 2 flasks", dict(damage=2.0, ROLL_COST=20, FLASKS=2)),
            ("dmg x1.5 + roll 20 + HP 140", dict(damage=1.5, ROLL_COST=20, BOSS_HP=140)),
        ],
        tanks,
    )

    exploits = [
        ("face-tank", face_tank()),
        ("blind roller", blind_roller),
        ("roll spammer", roll_spammer),
        ("rule-based", rule_based),
    ]
    table(
        "11. Does reading the timer matter?",
        [
            ("default", {}),
            ("dmg x2 + roll 20 + 2 flasks", dict(damage=2.0, ROLL_COST=20, FLASKS=2)),
            ("dmg x1.5 + roll 20 + HP 140", dict(damage=1.5, ROLL_COST=20, BOSS_HP=140)),
        ],
        exploits,
    )
