"""Checks of the v1 environment (stdlib + the project's own code). Run: python tests/test_env.py"""

import copy
import os
import sys
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "implementation"))

import gymnasium as gym
from baselines import decode, expert_policy
from gymnasium.utils.env_checker import check_env

import expert as ex
import game as g
from boss_env import ACTIONS, FRAME_SKIP, GAMMA, OBS, OBS_NAMES, TIME_PENALTY, BossFightEnv, potential

ROLL, ATTACK, HEAL = 9, 17, 18


def play(policy, seed, env=None):
    """One fight through the env. Returns rewards, the last info and every observation."""
    env = env or BossFightEnv()
    obs, info = env.reset(seed=seed)
    rewards, observations = [], [obs]
    done = False
    while not done:
        obs, r, terminated, truncated, info = env.step(policy(obs))
        assert not truncated, "v1 never truncates"
        rewards.append(r)
        observations.append(obs)
        done = terminated
    return rewards, info, observations


def staller():
    """The expert that never attacks: it only dodges (the stalling trap)."""
    pol = expert_policy()
    return lambda obs: 0 if (a := pol(obs)) == ATTACK else a


def random_policy(seed=0):
    rng = np.random.default_rng(seed)
    return lambda obs: int(rng.integers(len(ACTIONS)))


def discounted(rewards, gamma=GAMMA):
    return sum(r * gamma**t for t, r in enumerate(rewards))


# ---------------------------------------------------------------- API


def test_check_env_and_registration():
    check_env(gym.make("BossFight-v1").unwrapped)
    env = gym.make("BossFight-v1")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (len(OBS_NAMES),) == (39,)


def test_api_errors():
    env = BossFightEnv()
    for bad in (lambda: env.step(0), lambda: env.render()):
        try:
            bad()
            raise AssertionError("no error before reset")
        except RuntimeError:
            pass
    env.reset(seed=0)
    for action in (-1, 19, 3.5, "3", None):
        try:
            env.step(action)
            raise AssertionError(f"action {action!r} accepted")
        except ValueError:
            pass
    env.step(np.int64(3))
    env.step(np.array(3))
    _, info, _ = play(random_policy(), 1, env)
    try:
        env.step(0)
        raise AssertionError("step after the end accepted")
    except RuntimeError:
        pass


def test_determinism():
    a = play(random_policy(7), 42)
    b = play(random_policy(7), 42)
    assert a[0] == b[0] and all(np.array_equal(x, y) for x, y in zip(a[2], b[2]))
    env = BossFightEnv()
    first = env.reset(seed=3)[0]
    env.reset()
    assert np.array_equal(env.reset(seed=3)[0], first)


def test_observation_bounds():
    for policy, seed in ((random_policy(1), 5), (expert_policy(), 6)):
        _, _, observations = play(policy, seed)
        x = np.array(observations)
        assert x.dtype == np.float32 and x.min() >= -1 and x.max() <= 1


# ---------------------------------------------------------------- reward


def test_reward_identity():
    """Discounted return = gamma^(T-1) * end bonus - c * sum(gamma^t): the shaping adds exactly 0 over a fight."""
    for policy, seed in ((expert_policy(), 10), (random_policy(2), 11), (staller(), 12)):
        rewards, info, _ = play(policy, seed)
        T = len(rewards)
        bonus = 1.0 if info["result"] == "victory" else -1.0
        expected = GAMMA ** (T - 1) * bonus - TIME_PENALTY * sum(GAMMA**t for t in range(T))
        assert abs(discounted(rewards) - expected) < 1e-9, (info["result"], discounted(rewards), expected)


def test_reward_order():
    """Mean discounted return: expert (wins) > staller (timeouts) > random (dies)."""
    means = {}
    for name, make in (("expert", expert_policy), ("staller", staller), ("random", random_policy)):
        means[name] = np.mean([discounted(play(make(), 2000 + k)[0]) for k in range(10)])
    assert means["expert"] > means["staller"] + 0.3 > means["random"] + 0.3, means


def test_fight_end():
    env = BossFightEnv()
    env.max_steps = 10  # before his first attack: the fight can only time out
    rewards, info, _ = play(lambda obs: 0, 20, env)
    assert info["result"] == "timeout" and info["time_left"] == 0 and len(rewards) == 10, info
    assert abs(rewards[-1] - (-1 - TIME_PENALTY)) < 1e-9, rewards[-1]  # phi is still 0: just the loss
    _, info, _ = play(staller(), 20)
    assert info["result"] == "victory", info  # a perfect dodge hurts him (riposte): dodging alone wins
    _, info, _ = play(expert_policy(), 21)
    assert info["result"] == "victory" and info["perfect_dodges"] >= 1, info
    _, info, _ = play(random_policy(), 22)
    assert info["result"] == "dead", info


def test_potential_zero_at_start():
    env = BossFightEnv()
    for seed in range(20):
        env.reset(seed=seed)
        assert potential(env.s) == 0.0


# ---------------------------------------------------------------- observation


def test_no_hidden_tell_leak():
    """Two fights that differ only in the hidden tell length look the same until one of them releases."""
    env = BossFightEnv()
    for seed in range(30):
        env.reset(seed=seed)
        while env.s.boss_state != "wind":
            env.step(0)
        twin = copy.deepcopy(env)
        spread = env.s.boss_timer_total - g.KINDS[env.s.boss_kind][0] if env.s.string_left == 0 else 0
        if spread == 0:
            continue
        twin.s.boss_hold = (env.s.boss_hold + 1) % (spread + 1)
        twin.s.boss_release_at = spread - twin.s.boss_hold
        while env.s.boss_state == "wind" and twin.s.boss_state == "wind":
            assert np.array_equal(env.observe(), twin.observe()), seed
            env.step(0)
            twin.step(0)


def test_expert_reads_only_the_observation():
    """expert.py on the real State and on the State decoded from the observation choose the same action every step."""
    for seed in range(30, 40):
        env = BossFightEnv()
        obs, _ = env.reset(seed=seed)
        on_state, on_obs = ex.Expert(), ex.Expert()
        done = False
        while not done:
            a = on_state.act(env.s)
            assert a == on_obs.act(decode(obs)), (seed, env.steps)
            obs, _, done, _, _ = env.step(a)


def test_stale_values_are_zero():
    env = BossFightEnv()
    obs, _ = env.reset(seed=0)
    for name in ("kind slam", "kind sweep", "kind lunge", "target dx", "aim x", "release start dx", "roll x", "roll y"):
        assert obs[OBS[name]] == 0, name


def test_action_mask():
    """The mask says whether a roll / attack / heal press does something, checked by playing the frame."""
    env = BossFightEnv()
    rng = np.random.default_rng(0)
    checked = 0
    for seed in range(5):
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            mask = info["action_mask"]
            for action, did in (
                (ROLL, lambda s, t: t.roll == g.ROLL_FRAMES or t.roll_queued >= g.ROLL_BUFFER - 1),
                (ATTACK, lambda s, t: t.attack == g.ATTACK_FRAMES),
                (HEAL, lambda s, t: t.drink == g.DRINK_FRAMES),
            ):
                twin = copy.deepcopy(env.s)
                g.update(twin, *ACTIONS[action])
                assert bool(mask[action]) == did(env.s, twin), (seed, env.steps, action)
                checked += 1
            obs, _, done, _, info = env.step(int(rng.integers(len(ACTIONS))))
    assert checked > 300


def test_frame_skip():
    env = BossFightEnv()
    env.reset(seed=0)
    env.step(0)
    assert env.s.frame == FRAME_SKIP


if __name__ == "__main__":
    failed = 0
    for name, test in [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]:
        try:
            test()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{failed} failed")
    sys.exit(1 if failed else 0)
