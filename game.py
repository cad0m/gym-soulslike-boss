"""Boss fight game logic: pure Python, fixed 60 FPS, frame-based timers, deterministic for a given seed."""

import math
import random
from dataclasses import dataclass

FPS = 60
DT = 1 / FPS
W, H = 960, 540  # arena size in pixels

# Player
PLAYER_HP = 100
MAX_STAMINA = 100
FLASKS = 2
HEAL_AMOUNT = 45  # lands at the end of the drink
DRINK_FRAMES = 36  # 0.6 s drinking from the jug: slow, no roll or attack; a boss hit spills it (flask lost)
DRINK_MOVE_FACTOR = 0.3
PLAYER_RADIUS = 16  # visual only, hits use center distances
PLAYER_MARGIN = 20  # the player stays this far from the arena border
MOVE_SPEED = 238  # px/s: walking a whole release (20 f) covers 79 px, inside every hitbox
ATTACK_MOVE_FACTOR = 0.3  # the player moves slower while attacking
STAMINA_REGEN = 35  # per second, while not rolling or attacking
ROLL_COST = 25
ROLL_FRAMES = 21  # 0.35 s
ROLL_IFRAMES = 10  # the first 0.17 s of a roll are invincible
ROLL_SPEED = 520  # px/s
ROLL_BUFFER = 8  # a roll pressed during a roll fires when it ends, if pressed in its last 8 frames
ATTACK_COST = 20
ATTACK_FRAMES = 18  # 0.30 s
ATTACK_HIT_FRAME = 6  # the hit lands 0.1 s after the press
ATTACK_RANGE = 110
ATTACK_DAMAGE = 12

# Boss
BOSS_HP = 120  # 10 spoon hits: one more than a face-tank can land before he kills it
BOSS_RADIUS = 45  # visual only
BOSS_MARGIN = 40
BODY_DISTANCE = 60  # bodies don't overlap (except while the player rolls or the boss lunges)
CHASE_SPEED = 110  # px/s, while idle
FIRST_IDLE = 72  # 1.2 s before the first attack
# Every attack: tell (kind shown, target follows the player) -> release (target locked, the boss moves) -> hit.
# The tell lasts its shortest length plus a hidden random extra (boss_hold, 0..SPREAD frames); the wind-up progress
# fills over the longest possible tell, so the moment of the release can't be read from it.
# Each kind has its own release speed: reading the kind tells you when to dodge.
SLAM_TELL, SLAM_SPREAD, SLAM_RELEASE = 22, 16, 18  # release 0.3 s
SWEEP_TELL, SWEEP_SPREAD, SWEEP_RELEASE = 16, 12, 15  # release 0.25 s, the fast one
LUNGE_TELL, LUNGE_SPREAD, LUNGE_RELEASE = 22, 16, 20  # release 0.33 s (walking 20 f < the 85 px half-width)
SLAM_RADIUS = 85  # around the locked spot
SLAM_LEAP_MAX = 250  # locked spot this close: the boss leaps onto it; farther: he throws a hot sfenj at it
SLAM_DAMAGE = 70
SWEEP_STEP_TO = 90  # during the release the boss slides until the locked spot is this far (forward or back)
SWEEP_RANGE = 175
SWEEP_INNER = 30  # closer than this to his body, the blade passes over you
SWEEP_HALF_ANGLE = math.radians(65)  # the sweep covers a 130 degree cone in front of the boss
SWEEP_COS = math.cos(SWEEP_HALF_ANGLE)
SWEEP_DAMAGE = 56
LUNGE_HIT_RADIUS = 85  # half-width of the lunge box
LUNGE_BACK = 45  # the box starts this far behind his starting point
LUNGE_OVERSHOOT = 200  # the hitbox reaches this far past the locked spot (his skimmer thrust) ...
LUNGE_CARRY = 40  # ... but his body only slides this far past it, so he stays punishable
LUNGE_DAMAGE = 60
DAMAGE = {"slam": SLAM_DAMAGE, "sweep": SWEEP_DAMAGE, "lunge": LUNGE_DAMAGE}
KINDS = {  # kind: (shortest tell, random extra, release)
    "slam": (SLAM_TELL, SLAM_SPREAD, SLAM_RELEASE),
    "sweep": (SWEEP_TELL, SWEEP_SPREAD, SWEEP_RELEASE),
    "lunge": (LUNGE_TELL, LUNGE_SPREAD, LUNGE_RELEASE),
}
BOSS_ATTACK_FRAMES = 16  # 0.27 s after the hit before he can move again
RECOVER_MIN = 25  # 0.4 s idle after an attack ...
RECOVER_MAX = 50  # ... up to 0.83 s
COMBO_CHANCE = 0.1  # chance that the next attack follows after only COMBO_GAP frames ...
COMBO_CHANCE_PHASE2 = 0.3  # ... and in phase 2
COMBO_GAP = 6  # 0.1 s
POISE_BREAK = 3  # perfect dodges (i-frames inside the hitbox on the hit frame) needed to break his poise;
# a boss hit on the player resets the count, so the stun is a rare earned break, not a loop
STAGGER_FRAMES = 48  # poise broken: he is dizzy 0.8 s ...
STAGGER_DAMAGE_MULT = 2  # ... and takes double damage
PERFECT_DODGE_DAMAGE = 6  # riposte: every perfect dodge also costs him this much HP (dodging alone makes progress)
DRINK_PUNISH_RANGE = 200  # an idle boss this close attacks at once if the player drinks
STRING_CHANCE = 0.4  # phase 2: a slam can start "three for a dirham", three slams in a row ...
STRING_LENGTH = 3
STRING_TELL = 12  # ... the 2nd and 3rd with a short fixed tell (their release is the normal slam release)
STRING_REST = 60  # after the 3rd slam he is out of breath (x phase-2 rate)
PHASE2_ROAR = 60  # 1 s: on reaching phase 2 his next rest becomes a roar (he can be hit)
PHASE2_RATE = 0.65  # phase 2 (boss HP <= 50%): tells and recoveries are shorter (the release is not)

HURT_FLASH = 12  # frames of red flash after a hit (visual only)


@dataclass(slots=True)
class State:
    rng: random.Random
    # player
    px: float = 180.0
    py: float = H / 2
    fx: float = 1.0  # facing direction (unit vector), rolls go this way
    fy: float = 0.0
    hp: int = PLAYER_HP
    stamina: float = MAX_STAMINA
    flasks: int = FLASKS
    roll: int = 0  # frames left in the current roll
    rx: float = 0.0  # roll direction
    ry: float = 0.0
    attack: int = 0  # frames left in the current attack
    drink: int = 0  # frames left in the current drink
    roll_queued: int = 0  # frames left for a roll pressed during a roll (fires when that roll ends)
    hurt: int = 0  # frames left of the red flash
    # boss
    bx: float = 760.0
    by: float = H / 2
    boss_hp: int = BOSS_HP
    boss_state: str = "idle"  # "idle" -> "wind" (tell) -> "release" -> "attack" (or "stagger") -> "idle"
    boss_kind: str = "slam"  # "slam", "lunge" or "sweep"
    boss_timer: int = FIRST_IDLE  # frames left in boss_state (in "wind": left in the longest possible tell)
    boss_timer_total: int = FIRST_IDLE  # length of the current boss_state (in "wind": the longest possible tell)
    boss_hit_done: bool = False  # each boss attack hits at most once
    boss_hold: int = 0  # hidden extra tell frames of this attack, beyond its shortest tell (set when the tell starts)
    boss_release_at: int = 0  # the release starts when boss_timer reaches this (hidden)
    tx: float = 0.0  # target: follows the player until the release, then locked
    ty: float = 0.0
    ax: float = 1.0  # aim: from the boss to the target (follows it, locked with it)
    ay: float = 0.0
    sx: float = 0.0  # where the boss stood when the release started
    sy: float = 0.0
    string_left: int = 0  # slams left in a phase-2 string, this one included (0 = no string)
    roared: bool = False  # the phase-2 roar has happened
    poise: int = 0  # perfect dodges since his last stagger or since the player was last hit
    boss_hurt: int = 0  # frames left of the white flash
    # match
    frame: int = 0
    result: str = ""  # "" while fighting, then "dead" or "victory"


def new_game(seed=None):
    """A new fight. The seed also picks where both fighters start (player on the left, boss on the right)."""
    s = State(rng=random.Random(seed))
    s.px, s.py = s.rng.uniform(120, 360), s.rng.uniform(100, H - 100)
    s.bx, s.by = s.rng.uniform(W - 360, W - 120), s.rng.uniform(100, H - 100)
    return s


def unit(dx, dy):
    """Unit vector along (dx, dy), or (1, 0) for a zero vector."""
    length = math.hypot(dx, dy)
    if length == 0:
        return 1.0, 0.0
    return dx / length, dy / length


def phase(s):
    if s.boss_hp > BOSS_HP / 2:
        return 1
    return 2


def invincible(s):
    return s.roll > ROLL_FRAMES - ROLL_IFRAMES


def clamp_boss(x, y):
    return min(max(x, BOSS_MARGIN), W - BOSS_MARGIN), min(max(y, BOSS_MARGIN), H - BOSS_MARGIN)


def release_start(s):
    """Where the boss starts his release move: where he stands during the tell, then where he stood when it locked."""
    if s.boss_state == "wind":
        return s.bx, s.by
    return s.sx, s.sy


def slam_leaps(s):
    """A slam on a close spot is a leap onto it; on a far spot he throws a hot sfenj at it and stays put."""
    x, y = release_start(s)
    return math.hypot(s.tx - x, s.ty - y) <= SLAM_LEAP_MAX


def release_end(s):
    """Where the boss stands on the hit frame (he moves there in a straight line during the release)."""
    x, y = release_start(s)
    if s.boss_kind == "slam" and not slam_leaps(s):
        return x, y
    if s.boss_kind == "sweep":
        return clamp_boss(s.tx - s.ax * SWEEP_STEP_TO, s.ty - s.ay * SWEEP_STEP_TO)
    return clamp_boss(s.tx, s.ty)  # leap or lunge: onto the spot (the lunge then carries on, see update)


def in_hitbox(s, px, py):
    """True if a player at (px, py) is inside the current attack's hitbox: exactly the red shape that is drawn."""
    if s.boss_kind == "slam":
        return math.hypot(px - s.tx, py - s.ty) < SLAM_RADIUS
    if s.boss_kind == "sweep":
        ex, ey = release_end(s)
        dx = px - ex
        dy = py - ey
        dist = math.hypot(dx, dy)
        return SWEEP_INNER <= dist < SWEEP_RANGE and dx * s.ax + dy * s.ay > SWEEP_COS * dist
    x, y = release_start(s)  # lunge: a box along the charge, from behind his start to past the spot
    along = (px - x) * s.ax + (py - y) * s.ay
    side = abs((py - y) * s.ax - (px - x) * s.ay)
    reach = math.hypot(s.tx - x, s.ty - y) + LUNGE_OVERSHOOT
    return -LUNGE_BACK <= along <= reach and side < LUNGE_HIT_RADIUS


def update(s, move_x, move_y, roll, attack, heal):
    """Advance the game by one frame (1/60 s).

    move_x, move_y: movement direction, length <= 1. (0, 0) means stand still.
    roll, attack, heal: True only on the frame the button is pressed.
    """
    if s.result:
        return
    s.frame += 1
    s.hurt = max(0, s.hurt - 1)
    s.boss_hurt = max(0, s.boss_hurt - 1)

    # ---------- player: movement ----------
    length = math.hypot(move_x, move_y)
    if length > 1:
        move_x = move_x / length
        move_y = move_y / length
    if length > 0.1:
        s.fx, s.fy = unit(move_x, move_y)

    busy = s.roll > 0 or s.attack > 0 or s.drink > 0
    if s.roll > 0:
        s.roll -= 1
        s.px += s.rx * ROLL_SPEED * DT
        s.py += s.ry * ROLL_SPEED * DT
    else:
        speed = MOVE_SPEED
        if s.attack > 0:
            speed = MOVE_SPEED * ATTACK_MOVE_FACTOR
        if s.drink > 0:
            speed = MOVE_SPEED * DRINK_MOVE_FACTOR
        s.px += move_x * speed * DT
        s.py += move_y * speed * DT
    if s.attack > 0:
        s.attack -= 1
    if s.drink > 0:
        s.drink -= 1
        if s.drink == 0:
            s.hp = min(PLAYER_HP, s.hp + HEAL_AMOUNT)  # the drink is finished: the heal lands now

    # ---------- player: actions (one per frame, roll has priority) ----------
    if roll and s.roll > 0:
        s.roll_queued = ROLL_BUFFER  # pressed during a roll: not lost, it fires when this roll ends
    wants_roll = roll or (s.roll_queued > 0 and s.roll == 0)
    s.roll_queued = max(0, s.roll_queued - 1)
    if wants_roll and s.roll == 0 and s.drink == 0 and s.stamina >= ROLL_COST:
        s.stamina -= ROLL_COST
        s.roll = ROLL_FRAMES
        s.rx, s.ry = s.fx, s.fy
        s.attack = 0  # rolling cancels the attack
        s.roll_queued = 0
    elif attack and not busy and s.stamina >= ATTACK_COST:
        s.stamina -= ATTACK_COST
        s.attack = ATTACK_FRAMES
    elif heal and not busy and s.flasks > 0 and s.hp < PLAYER_HP:
        s.flasks -= 1  # the jug is open: the heal lands after DRINK_FRAMES, if no boss hit spills it
        s.drink = DRINK_FRAMES

    if s.roll == 0 and s.attack == 0:
        s.stamina = min(MAX_STAMINA, s.stamina + STAMINA_REGEN * DT)

    s.px = min(max(s.px, PLAYER_MARGIN), W - PLAYER_MARGIN)
    s.py = min(max(s.py, PLAYER_MARGIN), H - PLAYER_MARGIN)

    if s.attack == ATTACK_FRAMES - ATTACK_HIT_FRAME:
        if math.hypot(s.bx - s.px, s.by - s.py) < ATTACK_RANGE:
            s.boss_hp -= ATTACK_DAMAGE * (STAGGER_DAMAGE_MULT if s.boss_state == "stagger" else 1)
            s.boss_hurt = 8

    # ---------- boss state machine ----------
    rate = 1.0
    if phase(s) == 2:
        rate = PHASE2_RATE
    s.boss_timer -= 1

    if s.boss_state == "idle" and phase(s) == 2 and not s.roared:
        s.roared = True  # the first rest in phase 2 becomes a roar
        s.boss_timer = s.boss_timer_total = PHASE2_ROAR

    if s.boss_state == "idle":
        if s.drink > 0 and math.hypot(s.px - s.bx, s.py - s.by) < DRINK_PUNISH_RANGE:
            s.boss_timer = min(s.boss_timer, 0)  # drinking in front of him: he attacks at once
        if math.hypot(s.px - s.bx, s.py - s.by) > BODY_DISTANCE + 8:
            dx, dy = unit(s.px - s.bx, s.py - s.by)
            s.bx += dx * CHASE_SPEED * DT
            s.by += dy * CHASE_SPEED * DT
        if s.boss_timer <= 0:
            if s.string_left > 0:  # next slam of a string: short fixed tell, no hidden extra
                s.boss_kind = "slam"
                tell, spread = STRING_TELL, 0
            else:
                s.boss_kind = s.rng.choice(("slam", "sweep", "lunge"))  # any attack at any distance: all reach
                tell, spread, _ = KINDS[s.boss_kind]
                tell = round(tell * rate)
                spread = round(spread * rate)
                if s.boss_kind == "slam" and rate < 1 and s.rng.random() < STRING_CHANCE:
                    s.string_left = STRING_LENGTH
            s.boss_state = "wind"
            s.boss_timer = s.boss_timer_total = tell + spread
            s.boss_hold = s.rng.randint(0, spread)
            s.boss_release_at = spread - s.boss_hold
            s.boss_hit_done = False

    elif s.boss_state == "wind":
        if s.boss_timer <= s.boss_release_at:
            s.boss_state = "release"  # target and aim lock at the end of this frame
            s.boss_timer = s.boss_timer_total = KINDS[s.boss_kind][2]

    elif s.boss_state == "release":
        done = 1 - max(0, s.boss_timer) / s.boss_timer_total
        ex, ey = release_end(s)
        s.bx = s.sx + (ex - s.sx) * done
        s.by = s.sy + (ey - s.sy) * done
        if s.boss_timer <= 0:
            s.boss_state = "attack"
            s.boss_timer = s.boss_timer_total = BOSS_ATTACK_FRAMES

    if s.boss_state == "attack":  # not elif: the hit lands on the same frame the release ends
        if not s.boss_hit_done:
            s.boss_hit_done = True  # every attack checks its hitbox once, on its first frame
            if in_hitbox(s, s.px, s.py) and invincible(s):
                s.poise += 1  # perfect dodge: rolled through the hit, his poise cracks ...
                s.boss_hp -= PERFECT_DODGE_DAMAGE  # ... and the riposte hurts him (a 0 here is a victory below)
                s.boss_hurt = 8
                if s.poise >= POISE_BREAK:
                    s.poise = 0
                    s.boss_state = "stagger"
                    s.boss_timer = s.boss_timer_total = STAGGER_FRAMES
                    s.string_left = 0  # a stagger breaks a string
            elif in_hitbox(s, s.px, s.py):
                s.hp -= DAMAGE[s.boss_kind]
                s.hurt = HURT_FLASH
                s.drink = 0  # the jug spills
                s.poise = 0
    if s.boss_state == "attack":
        if s.boss_kind == "lunge":  # he slides on a little past the spot
            step = LUNGE_CARRY / BOSS_ATTACK_FRAMES
            s.bx, s.by = clamp_boss(s.bx + s.ax * step, s.by + s.ay * step)
        if s.boss_timer <= 0 and s.string_left > 0:
            s.boss_state = "idle"
            s.string_left -= 1
            s.boss_timer = s.boss_timer_total = COMBO_GAP if s.string_left else round(STRING_REST * rate)
        elif s.boss_timer <= 0:
            s.boss_state = "idle"
            s.boss_timer = s.boss_timer_total = round(s.rng.randint(RECOVER_MIN, RECOVER_MAX) * rate)
            combo = COMBO_CHANCE if rate == 1 else COMBO_CHANCE_PHASE2
            if s.rng.random() < combo:
                s.boss_timer = s.boss_timer_total = COMBO_GAP
    elif s.boss_state == "stagger" and s.boss_timer <= 0:
        s.boss_state = "idle"  # back on his feet, a short rest and no combo
        s.boss_timer = s.boss_timer_total = round(RECOVER_MIN * rate)

    # ---------- bodies: push the player out of the boss ----------
    # no push while he leaps or charges through the player's spot
    passing = (s.boss_state == "release" and s.boss_kind != "sweep") or (
        s.boss_state == "attack" and s.boss_kind == "lunge"
    )
    if s.roll == 0 and not passing:
        dist = math.hypot(s.px - s.bx, s.py - s.by)
        if dist < BODY_DISTANCE:
            nx, ny = unit(s.px - s.bx, s.py - s.by)
            s.px = min(max(s.bx + nx * BODY_DISTANCE, PLAYER_MARGIN), W - PLAYER_MARGIN)
            s.py = min(max(s.by + ny * BODY_DISTANCE, PLAYER_MARGIN), H - PLAYER_MARGIN)

    # ---------- target: follows the player through the tell and the hold, locks on the first release frame ----------
    if s.boss_state == "wind" or (s.boss_state == "release" and s.boss_timer == s.boss_timer_total):
        s.tx, s.ty = s.px, s.py
        s.ax, s.ay = unit(s.tx - s.bx, s.ty - s.by)
        s.sx, s.sy = s.bx, s.by

    # ---------- end of the fight ----------
    if s.hp <= 0:
        s.hp = 0
        s.result = "dead"
    elif s.boss_hp <= 0:
        s.boss_hp = 0
        s.result = "victory"
