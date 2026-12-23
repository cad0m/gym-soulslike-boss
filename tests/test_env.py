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
from baselines import expert_policy
from gymnasium.utils.env_checker import check_env

import game as g
from boss_env import ACTIONS, FRAME_SKIP, GAMMA, OBS, OBS_NAMES, TIME_PENALTY, BossFightEnv
from expert import Expert
from playtest_report import hit_if_still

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
    return Expert(attack=False).act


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
    assert obs.shape == (len(OBS_NAMES),) == (44,)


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
    """Sum of rewards = share of the boss's HP gone + end bonus - time penalty."""
    for policy, seed in ((expert_policy(), 10), (random_policy(2), 11), (staller(), 12)):
        rewards, info, _ = play(policy, seed)
        bonus = 1.0 if info["result"] == "victory" else -1.0
        expected = 1 - info["boss_hp"] / g.BOSS_HP + bonus - TIME_PENALTY * len(rewards)
        assert abs(sum(rewards) - expected) < 1e-9, (info["result"], sum(rewards), expected)


def test_reward_order():
    """Mean discounted return: expert (wins) > staller (burns) > stands still (dies at once)."""
    means = {}
    for name, make in (("expert", expert_policy), ("staller", staller), ("still", lambda: lambda obs: 0)):
        means[name] = np.mean([discounted(play(make(), 2000 + k)[0]) for k in range(10)])
    assert means["expert"] > means["staller"] + 0.3 > means["still"] + 0.3, means


def test_fight_end():
    env = BossFightEnv()
    env.max_steps = 10  # before his first attack: the fight can only time out
    rewards, info, _ = play(lambda obs: 0, 20, env)
    assert info["result"] == "timeout" and info["time_left"] == 0 and len(rewards) == 10, info
    assert abs(rewards[-1] - (-1 - TIME_PENALTY)) < 1e-9, rewards[-1]
    for seed in range(20, 25):
        _, info, _ = play(staller(), seed)
        assert info["result"] == "dead" and info["frame"] < 40 * g.FPS, info  # not attacking always loses
    results = [play(expert_policy(), seed)[1]["result"] for seed in range(20, 30)]
    assert results.count("victory") >= 8, results
    _, info, _ = play(random_policy(), 22)
    assert info["result"] == "dead", info


# ---------------------------------------------------------------- rules


def attack_on(kind, level=2, px=300.0, py=270.0, bx=500.0, by=270.0):
    """A fight on the first frame of the release of the given attack."""
    s = g.new_game(0, level)
    s.px, s.py, s.bx, s.by = px, py, bx, by
    s.boss_kind, s.boss_state = kind, "wind"
    s.boss_timer = s.boss_timer_total = 1
    g.update(s, 0, 0, False, False, False)
    assert s.boss_state == "release"
    return s


def finish(s, policy):
    """Play until he is stunned or idle again. policy(s) -> (move_x, move_y, roll). Returns whether the player was hit."""
    hit = False
    while s.boss_state in ("release", "attack") and not s.result:
        x, y, roll = policy(s)
        g.update(s, x, y, roll, False, False)
        hit = hit or s.hurt == g.HURT_FLASH
    return hit


def rolling_through(s):
    """Rolls 6 frames before the hit."""
    return 0, 1, s.boss_state == "release" and s.boss_timer == 6


def to_the_gap(s):
    way = g.way_out(s, 60) if g.on_crack(s, s.px, s.py) else None
    return (*way[1:], False) if way else (0, 0, False)


def test_quake():
    """Cracks are random, nobody can stand still (not even next to him), and there is always time to walk into a gap."""
    rng = np.random.default_rng(0)
    patterns = set()
    for seed in range(1500):
        s = g.new_game(seed)
        s.boss_kind, s.boss_state = "quake", "release"
        s.bx, s.by = rng.uniform(40, 920), rng.uniform(40, 500)
        angle, dist = rng.uniform(0, 2 * np.pi), rng.uniform(60, 90) if seed % 2 else rng.uniform(90, 500)
        s.px = min(max(s.bx + np.cos(angle) * dist, g.PLAYER_MARGIN), g.W - g.PLAYER_MARGIN)
        s.py = min(max(s.by + np.sin(angle) * dist, g.PLAYER_MARGIN), g.H - g.PLAYER_MARGIN)
        if np.hypot(s.px - s.bx, s.py - s.by) < 60:
            continue  # their bodies never overlap
        g.crack_the_ground(s)
        patterns.add(tuple(round(a - s.cracks[0], 6) for a in s.cracks))
        assert g.on_crack(s, s.px, s.py), "standing still must be hit"
        assert g.way_out(s, 40), (s.px, s.py, s.bx, s.by)
    assert len(patterns) > 1000


def test_one_answer_per_attack():
    """Walk out of a slam, walk into a gap of a quake, roll through a lunge; the other two answers are hit."""
    walk_out = lambda s: (*g.unit(s.px - s.bx, s.py - s.by), False)  # noqa: E731
    walk_in = lambda s: (*g.unit(s.bx - s.px, s.by - s.py), False)  # noqa: E731
    walk_aside = lambda s: (0, 1, False)  # noqa: E731
    roll_here = lambda s: (0, 0.01, s.boss_state == "release" and s.boss_timer == 6)  # noqa: E731
    assert not finish(attack_on("slam"), walk_aside)
    assert finish(attack_on("slam"), lambda s: (0, 0, False))
    assert not finish(attack_on("quake"), to_the_gap)
    for policy in (walk_in, walk_out, roll_here):
        assert finish(attack_on("quake"), policy)
    assert not finish(attack_on("lunge"), rolling_through)
    for walk in (walk_out, walk_in, walk_aside):
        assert finish(attack_on("lunge"), walk), "walking never escapes a lunge"


def test_only_a_roll_through_a_lunge_stuns_him():
    s = attack_on("lunge")
    assert not finish(s, rolling_through) and s.boss_state == "stagger"
    for kind, policy in (("slam", lambda s: (0, 1, False)), ("quake", to_the_gap)):
        s = attack_on(kind)
        assert not finish(s, policy) and s.boss_state == "idle", kind  # walking out only avoids it
    for kind in ("slam", "quake", "lunge"):
        s = attack_on(kind)
        s.boss_hp = 100
        assert finish(s, lambda s: (0, 0, False)) and s.boss_state == "idle"
        assert s.boss_hp == 100, "his hits never heal him"


def test_he_can_be_hit_at_any_time_from_any_side():
    for state in ("idle", "wind", "release", "attack", "stagger"):
        for side, facing in ((-70, 1), (-70, -1), (70, 1), (70, -1)):
            s = g.new_game(0)
            s.px, s.py, s.bx, s.by, s.fx = 470.0 + side, 270.0, 470.0, 270.0, facing
            s.boss_state, s.boss_timer, s.boss_timer_total, s.boss_hit_done = state, 40, 40, True
            s.sx, s.sy, s.tx, s.ty = 470.0, 270.0, 470.0, 270.0
            g.update(s, 0, 0, False, True, False)
            for _ in range(g.ATTACK_HIT_FRAME + 1):
                g.update(s, 0, 0, False, False, False)
            damage = g.STUN_DAMAGE if state == "stagger" else g.ATTACK_DAMAGE
            assert s.boss_hp == g.BOSS_HP - damage, (state, side, facing, s.boss_hp)


def test_burn():
    s = g.new_game(0)
    s.calm = g.BURN_AFTER
    s.boss_timer = 10_000  # he does nothing
    for _ in range(10 * g.BURN_EVERY):
        g.update(s, 0, 0, False, False, False)
    assert s.hp == g.PLAYER_HP - 10 and s.hurt == 0


def test_report_ends_on_a_finished_fight():
    s = attack_on("lunge")
    s.result = "dead"  # the fight can end on the frame an attack starts: this used to loop for ever
    assert not hit_if_still(s)


def test_levels():
    for level in g.LEVELS:
        env = BossFightEnv(level=level)
        kinds, releases = set(), set()
        for seed in range(8):
            obs, _ = env.reset(seed=seed)
            player, done = Expert(seed=seed), False
            while not done:
                obs, _, done, _, _ = env.step(player.act(obs))
                if env.s.boss_state == "release":
                    kinds.add(env.s.boss_kind)
                    if env.s.boss_kind == "lunge":
                        releases.add(env.s.boss_timer_total)
        assert kinds == set(g.LEVELS[level][0]), (level, kinds)
        assert len(releases) == {1: 0, 2: 1}.get(level, len(releases)) and (level < 3 or len(releases) > 5), releases
    for bad in (0, 4, "3"):
        try:
            BossFightEnv(level=bad)
            raise AssertionError(f"level {bad!r} accepted")
        except ValueError:
            pass


# ---------------------------------------------------------------- observation


def test_the_attack_is_never_hidden():
    """The shown kind is the one that comes, and both progress values reach 1 exactly on time, at a steady rate."""
    env = BossFightEnv()
    lengths = set()
    for seed in range(40):
        env.reset(seed=seed)
        s = env.s
        while s.boss_state != "wind":
            g.update(s, 0, 0, False, False, False)
        shown = env.observe()[OBS["kind slam"] : OBS["kind lunge"] + 1]
        for state, name in (("wind", "wind progress"), ("release", "release progress")):
            seen = []
            while s.boss_state == state:
                obs = env.observe()
                assert np.array_equal(obs[OBS["kind slam"] : OBS["kind lunge"] + 1], shown), "the kind changed"
                seen.append(obs[OBS[name]])
                g.update(s, 0, 0, False, False, False)
            assert np.allclose(seen, np.arange(len(seen)) / len(seen)), (state, seen)
            lengths.add((state, len(seen)))
    assert len(lengths) > 20, "the lengths must stay random"


def test_stale_values_are_zero():
    env = BossFightEnv()
    obs, _ = env.reset(seed=0)
    names = "kind slam,kind quake,kind lunge,crack left 1,crack right 2,target dx,aim x,release start dx,roll x,roll y"
    for name in names.split(","):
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
                (HEAL, lambda s, t: t.flasks < s.flasks),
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
