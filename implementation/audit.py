"""Is the full fight still a good benchmark? 17 checks that must pass TOGETHER. Run it after every change of a rule.

python audit.py [fights per player] [first seed] [processes]     (default 200, 500000, 6: about a minute)

Every player acts on the observation only, through the env. Seeds 600000+ are reserved for the final test.
"""

import math
import random
import sys
from collections import defaultdict
from multiprocessing import Pool

from balance import blind_roller, face_tank, roll_spammer
from boss_env import OBS
from common import ACTIONS, BossFightEnv, g

from expert import Expert, decode, move, room, slide

GOOD, NORMAL, SLOW = dict(react=12, noise=2), dict(react=15, noise=3), dict(react=20, noise=5)  # human limits (frames)


def always(kind):
    return lambda known, guess: kind


def swap(a, b):
    return lambda known, guess: b if known == a else known


def hide_cracks(policy):
    """It sees only the crack aimed at it, and steps out of that one."""
    aim = None

    def act(obs):
        nonlocal aim
        s, _, _ = decode(obs)
        if s.boss_kind == "quake" and s.boss_state in ("release", "attack"):
            bearing = math.atan2(s.py - s.by, s.px - s.bx)
            aim = bearing if aim is None else aim
            turn = ((aim - bearing + math.pi) % (2 * math.pi) - math.pi) / math.pi
            obs = obs.copy()
            for name in ("crack left 1", "crack left 2", "crack right 1", "crack right 2"):
                obs[OBS[name]] = turn
        else:
            aim = None
        return policy(obs)

    return act


def guess_kind(known, guess):
    return guess


PLAYERS = {
    "expert": {},
    "human good": GOOD,
    "human normal": NORMAL,
    "human slow": SLOW,
    "normal, no heal": NORMAL | dict(heal=False),
    "no walk": dict(walk=False),
    "no roll": dict(roll=False),
    "no attack": dict(attack=False),
    "greedy": dict(greedy=True),
    "no stamina kept": dict(reserve=False),
    "blind: guesses": dict(see=guess_kind),
    "does not read the cracks": {},  # play() hides them: it only steps out of the one aimed at it
}
for kind in ("slam", "quake", "lunge"):
    PLAYERS[f"blind: all {kind}"] = dict(see=always(kind))
    for other in ("slam", "quake", "lunge"):
        if other != kind:
            PLAYERS[f"{kind} as {other}"] = dict(see=swap(kind, other))
for frames in range(4, 25, 2):
    PLAYERS[f"fixed roll @{frames}"] = dict(roll_after=frames)


def make_random(seed):
    rng = random.Random(seed)
    return lambda obs: rng.randrange(len(ACTIONS))


def kiter(obs):
    """Only runs away, along the walls when it must."""
    s, _, _ = decode(obs)
    dx, dy = g.unit(s.px - s.bx, s.py - s.by)
    return move(dx, dy) if room(s, dx, dy) > 60 else move(-dy, dx)


def poker(obs):
    """Backs off during every attack, comes back to hit between them, never rolls."""
    s, _, _ = decode(obs)
    if s.boss_state in ("wind", "release"):
        return move(s.px - s.bx, s.py - s.by)
    if math.hypot(s.bx - s.px, s.by - s.py) < 100 and s.stamina >= g.ATTACK_COST:
        return 17
    return move(s.bx - s.px, s.by - s.py)


def roll_out(obs):
    """Rolls away from him as soon as an attack is released, otherwise goes in and hits."""
    s, _, _ = decode(obs)
    if s.boss_state == "release" and s.roll == 0 and s.stamina >= g.ROLL_COST:
        return slide(s.px - s.bx, s.py - s.by)
    if math.hypot(s.bx - s.px, s.by - s.py) < 100:
        return 17
    return move(s.bx - s.px, s.by - s.py)


EXPLOITS = {  # simple strategies that must never win: seed -> policy
    "random": make_random,
    "kiter": lambda seed: kiter,
    "poker": lambda seed: poker,
    "blind roller": lambda seed: blind_roller,
    "roll spammer": lambda seed: roll_spammer,
    "roll out": lambda seed: roll_out,
    "face-tank 0.45": lambda seed: face_tank(0.45),
    "face-tank 0.8": lambda seed: face_tank(0.8),
}


def play(job):
    """One fight. Returns (player, result, seconds, discounted returns at 0.99 and 0.997, actions played)."""
    name, seed, tape = job
    env = BossFightEnv()
    obs, info = env.reset(seed=seed)
    if name in PLAYERS:
        policy = Expert(**PLAYERS[name], seed=seed).act
        if name == "does not read the cracks":
            policy = hide_cracks(policy)
    elif name in EXPLOITS:
        policy = EXPLOITS[name](seed)
    elif name == "tape":
        actions = iter(tape)
        policy = lambda obs: next(actions, 0)  # noqa: E731
    else:
        policy = lambda obs: 0  # stands still  # noqa: E731
    played = []
    returns = {0.99: 0.0, 0.997: 0.0}
    done = False
    while not done:
        action = policy(obs)
        obs, reward, done, _, info = env.step(action)
        for gamma in returns:
            returns[gamma] += gamma ** len(played) * reward
        played.append(action)
    return name, info["result"], info["frame"] / g.FPS, returns, played if name == "expert" else None


def main(fights, first_seed, processes):
    names = list(PLAYERS) + list(EXPLOITS) + ["stands still"]
    jobs = [(name, first_seed + i, None) for name in names for i in range(fights)]
    random.Random(0).shuffle(jobs)  # long and short fights spread evenly over the processes
    runs = defaultdict(list)
    with Pool(processes) as pool:
        for run in pool.imap_unordered(play, jobs, chunksize=20):
            runs[run[0]].append(run)
        tapes = [run[4] for run in runs["expert"] if run[1] == "victory"][:10] or [[0]]
        replays = pool.map(play, [("tape", first_seed + 10_000 + i, tapes[i % len(tapes)]) for i in range(fights)])

    def share(name, result="victory"):
        return sum(run[1] == result for run in runs[name]) / fights

    def seconds(name):
        return sum(run[2] for run in runs[name]) / fights

    def won(name):
        times = [run[2] for run in runs[name] if run[1] == "victory"]
        return sum(times) / len(times) if times else math.inf

    def value(name, gamma):
        return sum(run[3][gamma] for run in runs[name]) / fights

    def best(prefix):
        return max(share(name) for name in names if name.startswith(prefix))

    ladder = ["expert", "human good", "human normal", "human slow", "no attack", "stands still"]
    ordered = all(value(a, gamma) > value(b, gamma) for gamma in (0.99, 0.997) for a, b in zip(ladder, ladder[1:]))
    good, normal, slow = (share("human " + skill) for skill in ("good", "normal", "slow"))
    mixed = {name: share(name) for name in names if " as " in name}
    worst_mix = max(mixed, key=mixed.get)
    exploit = max(EXPLOITS, key=share)
    slowest = max(names, key=lambda name: share(name, "timeout"))
    expert = share("expert")
    replayed = sum(run[1] == "victory" for run in replays) / fights
    checks = [
        ("expert wins >= 90 % (it sees what the agent sees)", expert >= 0.90, f"{expert:.1%} in {seconds('expert'):.0f} s"),
        ("humans ranked by skill, normal 30-75 %", good > normal > slow and 0.3 <= normal <= 0.75,
         f"{good:.0%} / {normal:.0%} / {slow:.0%}"),
        ("never walks <= 10 %", share("no walk") <= 0.1, f"{share('no walk'):.1%}"),
        ("never rolls <= 10 %", share("no roll") <= 0.1, f"{share('no roll'):.1%}"),
        ("never attacks = 0 %, dead before 40 s", share("no attack") == 0 and seconds("no attack") < 40,
         f"{share('no attack'):.1%}, {seconds('no attack'):.0f} s"),
        ("greedy attacks <= 15 %", share("greedy") <= 0.15, f"{share('greedy'):.1%}"),
        ("keeping no stamina to roll costs >= 25 points", expert - share("no stamina kept") >= 0.25,
         f"{share('no stamina kept'):.0%}"),
        ("won fights are short: expert <= 40 s, normal <= 50 s", won("expert") <= 40 and won("human normal") <= 50,
         f"{won('expert'):.0f} s, {won('human normal'):.0f} s"),
        ("healing worth >= 10 points", normal - share("normal, no heal") >= 0.1,
         f"{normal:.0%} against {share('normal, no heal'):.0%}"),
        ("ignoring the kind <= 5 %", best("blind:") <= 0.05, f"{best('blind:'):.1%}"),
        ("mixing up two kinds <= 15 %", mixed[worst_mix] <= 0.15, f"worst: {worst_mix} {mixed[worst_mix]:.1%}"),
        ("fixed-delay rolls cost >= 25 points", expert - best("fixed roll") >= 0.25, f"best {best('fixed roll'):.0%}"),
        ("not reading the cracks costs >= 25 points", expert - share("does not read the cracks") >= 0.25,
         f"{share('does not read the cracks'):.0%}"),
        ("replaying a won fight <= 1 %", replayed <= 0.01, f"{replayed:.1%}"),
        ("random, spam, running, tanking = 0 %", share(exploit) == 0, f"best: {exploit} {share(exploit):.1%}"),
        ("reward ranks the players right", ordered, " ".join(f"{value(name, 0.997):+.2f}" for name in ladder)),
        ("nobody reaches the 90 s stop (<= 2 %)", share(slowest, "timeout") <= 0.02,
         f"{slowest} {share(slowest, 'timeout'):.1%}"),
    ]
    print(f"{sum(ok for _, ok, _ in checks)}/{len(checks)} checks pass ({fights} fights per player from seed {first_seed})")
    for title, ok, detail in checks:
        print(f"  {'pass' if ok else 'FAIL'}  {title:53s} {detail}")
    return all(ok for _, ok, _ in checks)


if __name__ == "__main__":
    numbers = [int(a) for a in sys.argv[1:]]
    if not main(*(numbers + [200, 500_000, 6][len(numbers) :])):
        sys.exit(1)
