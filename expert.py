"""Rule-based expert: the hand-written reference player for the v1 boss fight.

    python expert.py [fights] [first_seed] [level]     win rate and fight stats (default 200 fights from seed 500000)
    python expert.py --watch [seed] [level]            watch it play

It gets exactly what an RL agent gets: the observation, one of the env's 19 actions every 4 frames, and the published
rule constants of game.py. It does not know his next attack or move, so it can fail like anyone else.

How it wins, one answer per attack:
1. Slam: walk out of the marked circle (a roll only if walking is too slow).
2. Quake: read the cracks and walk into the nearest gap (a roll into one only if walking is too slow).
3. Lunge: roll just before the hit, read from its progress.
4. Hit him whenever he is in reach and nothing has to be dodged right now, but always keep the stamina of one roll.
5. Rolling through a lunge stuns him: go back in and spend the stamina that will be back in time.
6. Low on HP: drink while he is stunned, far away, or busy with a slam or quake that is already avoided.

The switches of Expert remove one ability or add human limits; implementation/audit.py uses them to check that the
fight needs every action.
"""

import math
import random
import sys

import numpy as np

import game as g
from boss_env import BOSS_STATES, KIND_NAMES, OBS, BossFightEnv

ROLL_LEAD = 7.5  # roll when the lunge looks this many frames away: the middle of the i-frames
REACH = 100  # attack when he is this close (the spoon reaches 110, in every direction)
NEAR = 75  # walks up to this distance to punish him
CRACK_MARGIN = 6  # px it keeps from the edge of a crack
ROLL_LENGTH = g.ROLL_FRAMES * g.ROLL_SPEED * g.DT  # 182 px
WALK = g.MOVE_SPEED * g.DT * 0.98  # px per frame, with a small margin
SOONEST_LUNGE = round((g.RECOVER_MIN + g.LUNGE_TELL) * g.PHASE2_RATE) + 12  # frames from the end of a stun to the roll
IDLE, ATTACK, HEAL = 0, 17, 18
WAYS = [(math.cos(i * math.pi / 4), math.sin(i * math.pi / 4)) for i in range(8)]


def direction_index(dx, dy):
    """The closest of the env's 8 directions (0 = east, turning clockwise; screen y points down)."""
    return round(math.atan2(dy, dx) / (math.pi / 4)) % 8


def move(dx, dy):
    return 1 + direction_index(dx, dy)


def slide(dx, dy):
    return 9 + direction_index(dx, dy)


def room(s, dx, dy):
    """How far the player can slide in direction (dx, dy) before a wall."""
    dx, dy = g.unit(dx, dy)
    limits = []
    for pos, v, high in ((s.px, dx, g.W - g.PLAYER_MARGIN), (s.py, dy, g.H - g.PLAYER_MARGIN)):
        if v > 1e-6:
            limits.append((high - pos) / v)
        elif v < -1e-6:
            limits.append((pos - g.PLAYER_MARGIN) / -v)
    return min(limits) if limits else 1e9


def decode(obs):
    """What one observation shows, in game units. Returns (State with the visible fields, release progress 0-1,
    frames since the release or the opening began)."""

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
    s.boss_state = BOSS_STATES[int(np.argmax(obs[OBS["boss idle"] : OBS["boss stagger"] + 1]))]
    if s.boss_state in ("wind", "release", "attack"):
        s.boss_kind = KIND_NAMES[int(np.argmax(obs[OBS["kind slam"] : OBS["kind lunge"] + 1]))]
    s.tx, s.ty = s.px + o("target dx") * g.W, s.py + o("target dy") * g.H
    if s.boss_kind == "quake" and s.boss_state in ("release", "attack"):
        bearing = math.atan2(s.py - s.by, s.px - s.bx)
        s.cracks = tuple(bearing + o(f"crack {side} {i}") * math.pi for side in ("left", "right") for i in (1, 2))
    elapsed = round(o("release time") * g.LONGEST_RELEASE)
    if s.boss_state == "stagger":
        elapsed = round((1 - o("stagger left")) * g.STAGGER_FRAMES)
    return s, o("release progress"), elapsed


class Expert:
    def __init__(self, walk=True, roll=True, attack=True, heal=True, greedy=False, reserve=True, see=None,
                 roll_after=None, react=0, noise=0, seed=0):
        """walk, roll, attack, heal: False removes that ability. greedy: swings whenever he is near, before
        thinking of any dodge. reserve: keeps the stamina of one roll.
        see: function (shown kind, guessed kind) -> the kind it believes.
        roll_after: rolls a fixed number of frames after a lunge's release instead of judging it.
        react, noise: human limits, in frames (mean delay to notice something new, spread of the roll timing)."""
        self.walk, self.roll, self.attack, self.heal, self.greedy, self.reserve = walk, roll, attack, heal, greedy, reserve
        self.see, self.roll_after = see, roll_after
        self.react, self.noise = react, noise
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        self.frame = 0
        self.last_state = "idle"
        self.guess = "slam"  # a blind guess of the attack kind
        self.released_at = self.release_delay = 0  # frame of the last release, and how long it takes to notice it
        self.timing = 0.0

    def delay(self):
        return max(9, self.rng.gauss(self.react, 3)) if self.react else 0

    def act(self, obs):
        """Return the env action index (0-18) for one observation."""
        if obs[OBS["time left"]] == 1.0:  # first observation of a fight
            self.reset()
        s, progress, elapsed = decode(obs)
        action = self.decide(s, progress, elapsed)
        self.last_state = s.boss_state
        self.frame += 4
        return action

    def decide(self, s, progress, elapsed):
        dist = math.hypot(s.bx - s.px, s.by - s.py)
        free = s.drink == s.roll == s.attack == 0
        swing = self.attack and free and dist < REACH and s.stamina >= g.ATTACK_COST
        if self.greedy and swing:
            return ATTACK
        safe = s.boss_state == "stagger" or (s.boss_state == "idle" and dist > 240)  # enough time to drink
        if s.boss_state in ("wind", "release", "attack"):
            kind = self.recognise(s)
            noticed = s.boss_state != "wind" and self.frame - self.released_at >= self.release_delay
            if s.boss_state == "release" and kind == "lunge":
                return self.roll_through(s, dist, progress, elapsed, noticed)
            if noticed:
                dodge = self.leave_circle(s, elapsed) if kind == "slam" else self.find_gap(s, elapsed)
                if dodge != IDLE:
                    return dodge
                safe = kind != "lunge" and s.boss_state == "release"
                if not safe or dist > REACH:
                    swing = False
            # during the tell the target still follows the player, and the ground is not cracked: nothing to leave yet

        low = s.hp <= g.PLAYER_HP - g.HEAL_AMOUNT + 5
        if self.heal and low and s.flasks and free and safe:
            return HEAL
        keep = g.ROLL_COST if self.reserve else 0
        if s.boss_state == "stagger":  # nothing can hit the player: spend what comes back before his next lunge
            back = g.STAGGER_FRAMES - elapsed - g.ATTACK_FRAMES + SOONEST_LUNGE
            keep = max(0, keep - g.STAMINA_REGEN * g.DT * back)
        if swing and s.stamina >= g.ATTACK_COST + keep:
            return ATTACK
        if s.boss_state in ("release", "attack"):
            return IDLE  # out of danger: wait for the hit there
        return self.approach(s, NEAR)

    def recognise(self, s):
        """The kind it believes this attack is."""
        if s.boss_state == "wind" and self.last_state != "wind":
            self.guess = self.rng.choice(KIND_NAMES)
            self.timing = self.rng.gauss(0, 1)
        if s.boss_state == "release" and self.last_state == "wind":
            self.released_at, self.release_delay = self.frame, self.delay()
        return self.see(s.boss_kind, self.guess) if self.see else s.boss_kind

    # ---------- the three answers ----------
    def leave_circle(self, s, elapsed):
        from_center = math.hypot(s.px - s.tx, s.py - s.ty)
        if from_center >= g.SLAM_RADIUS + 13:
            return IDLE

        def value(way):  # the way out: enough room before a wall, and away from the center
            outward = (s.px - s.tx) * way[0] + (s.py - s.ty) * way[1]
            return min(room(s, *way), g.SLAM_RADIUS + 45) + 0.45 * outward

        way = max(WAYS, key=value)
        left = g.SLAM_RELEASE - elapsed if s.boss_state == "release" else 0
        too_slow = not self.walk or (g.SLAM_RADIUS + 1 - from_center) / WALK > left
        if too_slow and (left <= 17 or not self.walk) and self.can_roll(s):
            return slide(*way)
        return self.step(*way)

    def find_gap(self, s, elapsed):
        if not g.on_crack(s, s.px, s.py, CRACK_MARGIN):
            return IDLE
        left = g.QUAKE_RELEASE - elapsed if s.boss_state == "release" else 0
        walk = g.way_out(s, 60, CRACK_MARGIN) if self.walk else None
        if (walk is None or walk[0] > left) and left > g.ROLL_FRAMES and self.can_roll(s):
            for x, y in WAYS:
                if room(s, x, y) > ROLL_LENGTH and not g.on_crack(s, s.px + x * ROLL_LENGTH, s.py + y * ROLL_LENGTH):
                    return slide(x, y)
        return self.step(walk[1], walk[2]) if walk else IDLE

    def roll_through(self, s, dist, progress, elapsed, noticed):
        if s.boss_state == "release" and noticed:
            left = elapsed * (1 - progress) / progress if progress > 0 else 99  # frames to the hit
            lead = min(20, max(1.5, ROLL_LEAD if self.noise == 0 else 5.5 + self.noise * self.timing))
            now = left <= lead if self.roll_after is None else elapsed >= self.roll_after
            if now and self.can_roll(s):
                return slide(*max(WAYS, key=lambda way: min(room(s, *way), 190)))
        return IDLE if dist < 240 else self.approach(s, 200)

    # ---------- moving ----------
    def can_roll(self, s):
        return self.roll and s.roll == 0 and s.drink == 0 and s.stamina >= g.ROLL_COST

    def step(self, dx, dy):
        return move(dx, dy) if self.walk else IDLE

    def approach(self, s, goal):
        dx, dy = s.bx - s.px, s.by - s.py
        dist = math.hypot(dx, dy)
        if dist <= goal:
            return IDLE
        if not self.walk and s.stamina >= g.ROLL_COST * 2 and 100 < dist < ROLL_LENGTH + 80 and self.can_roll(s):
            return slide(dx, dy)  # without walking, rolling is the only way in
        return self.step(dx, dy)


def evaluate(fights, first_seed, level):
    env = BossFightEnv(level=level)
    player = Expert()
    wins = timeouts = hits = 0
    seconds, hp_left = [], []
    for i in range(fights):
        obs, info = env.reset(seed=first_seed + i)
        done = False
        while not done:
            hp = info["hp"]
            obs, _, done, _, info = env.step(player.act(obs))
            hits += hp - info["hp"] > 40  # a boss hit, not the burn
        timeouts += info["result"] == "timeout"
        if info["result"] == "victory":
            wins += 1
            seconds.append(info["frame"] / g.FPS)
            hp_left.append(info["hp"])
    rate = wins / fights
    z = 1.96  # 95 % Wilson interval
    centre = (rate + z * z / (2 * fights)) / (1 + z * z / fights)
    half = z * math.sqrt(rate * (1 - rate) / fights + z * z / (4 * fights * fights)) / (1 + z * z / fights)
    print(f"expert, level {level}, {fights} fights from seed {first_seed}")
    print(f"  wins        {rate:6.1%}   (95 % interval {centre - half:.1%} - {centre + half:.1%})")
    print(f"  timeouts    {timeouts / fights:6.1%}")
    if wins:
        print(f"  win time    {np.mean(seconds):6.1f} s, HP left {np.mean(hp_left):5.1f}")
    print(f"  hits taken  {hits / fights:6.1f} per fight")


def watch(seed, level):
    import pygame

    import render

    pygame.init()
    screen = pygame.display.set_mode((g.W, g.H))
    pygame.display.set_caption("Expert")
    clock = pygame.time.Clock()
    renderer = render.Renderer()

    def show(s):
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                raise SystemExit
        renderer.draw(s, screen)
        pygame.display.flip()
        clock.tick(g.FPS)

    real_update = g.update

    def update_and_show(s, *inputs):  # the env plays 4 frames per step: draw each of them
        real_update(s, *inputs)
        show(s)

    g.update = update_and_show
    env = BossFightEnv(level=level)
    obs, _ = env.reset(seed=seed)
    player = Expert()
    while not env.done:
        obs, _, _, _, _ = env.step(player.act(obs))
    for _ in range(120):  # let the end banner show
        show(env.s)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--watch":
        watch(int(args[1]) if len(args) > 1 else 500000, int(args[2]) if len(args) > 2 else g.FULL_FIGHT)
    else:
        numbers = [int(a) for a in args] + [200, 500000, g.FULL_FIGHT][len(args) :]
        evaluate(*numbers)
