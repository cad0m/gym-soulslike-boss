"""Rule-based expert: the hand-written reference player for the v1 boss fight.

    python expert.py [fights] [first_seed]     win rate and fight stats (default 200 fights from seed 500000)
    python expert.py --watch [seed]            watch it play

It plays under the same limits as the RL agents: the env's 19 actions (boss_env.ACTIONS), one decision every
FRAME_SKIP frames, buttons pressed on the first frame only. It reads only what the observation shows or what anyone
can learn from the rules:
- positions, HP, stamina, jugs, its own slide / attack / drink frames;
- the boss state, the attack kind, the tell progress, the release and stagger timers;
- the marker point (tx, ty) and the aim (ax, ay);
- the published rule constants in game.py (hitbox sizes, release lengths).
It never reads the hidden tell length (boss_hold, boss_release_at) or the random generator. Where the boss stood when
the release started is remembered from what it saw during the tell, not read from the State.

How it wins:
1. Never wastes a slide before the lock: the marker follows you, so it just stays close and hits him.
2. On the release, if it is in the red shape, it slides so its i-frames cover the hit (a perfect dodge: stagger, x2).
   It slides toward where it can punish: through him on a sweep, along the dash on a lunge, with room on a slam.
3. Hits him whenever he is in reach and it still has stamina for the next slide (a slide cancels its own hit).
4. Otherwise it keeps moving like a player: it circles him at punching distance and turns away from walls, so its
   slide always has room. (Walking can't dodge in v1, by design: it is for positioning only.)
5. Drinks only when it is safe: in a stagger, or far from him; it backs off slowly while drinking.
"""

import dataclasses
import math
import sys

import game as g
from boss_env import ACTIONS, FRAME_SKIP

ROLL_AT = 10  # slide when the hit is this many frames away or fewer: then the i-frames always cover it
REACH = 100  # attack when he is this close (the spoon reaches 110)
DRINK_BELOW = 55  # HP under which it drinks when it is safe
SAFE_DRINK_DISTANCE = 260
ATTACK_RESERVE = g.ROLL_COST + g.ATTACK_COST  # stamina it keeps: the next slide plus one hit (tuned: 95 -> 100 %)
STAGGER_RESERVE = 10  # stamina kept even while punishing a stagger: phase 2 attacks come back fast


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


class Expert:
    def __init__(self):
        self.tell_spot = None  # where the boss stood during the tell (he doesn't move then)
        self.side = 1  # which way it circles around him (1 or -1)

    def reset(self):
        self.tell_spot = None
        self.side = 1

    def act(self, s):
        """Return the env action index (0-18) for the current State."""
        dist = math.hypot(s.bx - s.px, s.by - s.py)
        if s.boss_state == "wind":
            self.tell_spot = (s.bx, s.by)

        # 1. the hit is coming: perfect dodge
        if s.boss_state == "release" and self.tell_spot is not None:
            locked = dataclasses.replace(s, sx=self.tell_spot[0], sy=self.tell_spot[1])
            if g.in_hitbox(locked, s.px, s.py):
                if s.boss_timer > ROLL_AT or s.roll > 0:
                    return self.circle(s, dist)  # wait for the moment, still moving (walking can't escape it)
                if s.stamina >= g.ROLL_COST and s.drink == 0:
                    return slide(*self.punish_way(locked))
                return self.circle(s, dist)

        # 2. he is dizzy: punish (or drink, if low: the drink ends before his next hit can land)
        if s.boss_state == "stagger":
            if s.hp < DRINK_BELOW and s.flasks and s.roll == 0 and s.attack == 0 and s.drink == 0:
                return 18
            return self.fight(s, dist, reserve=STAGGER_RESERVE)

        # 3. far from him and low: drink now (he must walk back first)
        if s.hp < DRINK_BELOW and s.flasks and s.drink == 0 and dist > SAFE_DRINK_DISTANCE:
            if s.boss_state in ("idle", "attack"):
                return 18

        # 4. otherwise: stay close and hit, keeping one slide of stamina
        return self.fight(s, dist, reserve=ATTACK_RESERVE)

    def fight(self, s, dist, reserve):
        if s.drink > 0:
            return move(s.px - s.bx, s.py - s.by)  # back off slowly while drinking
        if dist < REACH:
            if s.attack == 0 and s.roll == 0 and s.stamina >= g.ATTACK_COST + reserve:
                return 17
            if s.attack > 0:
                return 0  # finish the swing
            return self.circle(s, dist)
        dx, dy = s.bx - s.px, s.by - s.py
        cx, cy = g.W / 2 - s.px, g.H / 2 - s.py
        if min(s.px, s.py, g.W - s.px, g.H - s.py) < 90:  # don't get pinned on a wall
            dx, dy = dx + cx * 0.5, dy + cy * 0.5
        return move(dx, dy)

    def circle(self, s, dist):
        """Walk around him at about 80 px, turning back before a wall so the next slide has room."""
        dx, dy = g.unit(s.bx - s.px, s.by - s.py)
        side = (-dy * self.side, dx * self.side)
        if room(s, *side) < 120:
            self.side = -self.side
            side = (-side[0], -side[1])
        pull = (dist - 80) / 40  # closer than 80: step out a little; farther: step in
        return move(side[0] + dx * pull, side[1] + dy * pull)

    def punish_way(self, s):
        """Direction of the perfect-dodge slide: any way is safe (i-frames), so pick the one that ends near him."""
        if s.boss_kind == "sweep":
            ex, ey = g.release_end(s)  # through him: you come out right behind his swing
            way = (ex - s.px, ey - s.py)
        elif s.boss_kind == "lunge":
            way = (s.ax, s.ay)  # along the dash: he ends 40 px past the spot, you end closest to him
        else:
            way = (g.W / 2 - s.px, g.H / 2 - s.py)  # a slam lands on your spot: slide toward open space
        if room(s, *way) < 60:  # a wall right there: take the side with the most room instead
            dirs = [(math.cos(i * math.pi / 4), math.sin(i * math.pi / 4)) for i in range(8)]
            way = max(dirs, key=lambda v: room(s, *v))
        return way


def play_fight(seed, watch=None):
    """One fight, stepped exactly like BossFightEnv.step. Returns the final State and stats."""
    s = g.new_game(seed)
    expert = Expert()
    perfect = hits = 0
    limit = 90 * g.FPS
    while not s.result and s.frame < limit:
        move_x, move_y, roll, attack, heal = ACTIONS[expert.act(s)]
        for frame in range(FRAME_SKIP):
            before = s.boss_state
            if frame == 0:
                g.update(s, move_x, move_y, roll, attack, heal)
            else:
                g.update(s, move_x, move_y, False, False, False)
            perfect += before == "release" and s.boss_state == "stagger"
            hits += s.hurt == g.HURT_FLASH
            if watch is not None:
                watch(s)
            if s.result:
                break
    return s, perfect, hits


def evaluate(fights, first_seed):
    wins = timeouts = 0
    win_frames = perfect = hits = hp_left = 0
    for i in range(fights):
        s, p, h = play_fight(first_seed + i)
        perfect += p
        hits += h
        if s.result == "victory":
            wins += 1
            win_frames += s.frame
            hp_left += s.hp
        elif not s.result:
            timeouts += 1
    rate = wins / fights
    z = 1.96  # 95 % Wilson interval
    centre = (rate + z * z / (2 * fights)) / (1 + z * z / fights)
    half = z * math.sqrt(rate * (1 - rate) / fights + z * z / (4 * fights * fights)) / (1 + z * z / fights)
    print(f"expert, {fights} fights from seed {first_seed}")
    print(f"  wins        {rate:6.1%}   (95 % interval {centre - half:.1%} - {centre + half:.1%})")
    print(f"  timeouts    {timeouts / fights:6.1%}")
    if wins:
        print(f"  win time    {win_frames / wins / g.FPS:6.1f} s, HP left {hp_left / wins:5.1f}")
    print(f"  per fight   {perfect / fights:5.1f} perfect dodges, {hits / fights:4.1f} hits taken")


def watch(seed):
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

    s, _, _ = play_fight(seed, show)
    for _ in range(120):  # let the end banner show
        show(s)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--watch":
        watch(int(args[1]) if len(args) > 1 else 500000)
    else:
        evaluate(int(args[0]) if args else 200, int(args[1]) if len(args) > 1 else 500000)
