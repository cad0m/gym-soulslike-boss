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
HEAL_AMOUNT = 70  # lands at the end of the drink
DRINK_FRAMES = 36  # 0.6 s drinking from the jug: slow, no roll or attack; a boss hit spills it (flask lost)
DRINK_MOVE_FACTOR = 0.3
PLAYER_RADIUS = 16  # visual only, hits use center distances
PLAYER_MARGIN = 20  # the player stays this far from the arena border
MOVE_SPEED = 238  # px/s: enough to walk out of a slam or into a gap of a quake in time, never out of a lunge
ATTACK_MOVE_FACTOR = 0.3  # the player moves slower while attacking
STAMINA_REGEN = 25  # per second, while not rolling or attacking
ROLL_COST = 30
ROLL_FRAMES = 21  # 0.35 s
ROLL_IFRAMES = 10  # the first 0.17 s of a roll are invincible
ROLL_SPEED = 520  # px/s
ROLL_BUFFER = 8  # a roll pressed during a roll fires when it ends, if pressed in its last 8 frames
ATTACK_COST = 25
ATTACK_FRAMES = 18  # 0.30 s
ATTACK_HIT_FRAME = 6  # the hit lands 0.1 s after the press
ATTACK_RANGE = 110
ATTACK_DAMAGE = 12  # whenever the boss is in reach ...
STUN_DAMAGE = 24  # ... and double while he is stunned
BURN_AFTER = 480  # 8 s without hurting the boss: the player burns until the next spoon hit lands ...
BURN_EVERY = 5  # ... 1 HP every 5 frames (12 HP/s), so staying alive without fighting is impossible

# Boss
BOSS_HP = 300  # 25 spoon hits, fewer with stuns
BOSS_RADIUS = 45  # visual only
BOSS_MARGIN = 40
BODY_DISTANCE = 60  # bodies don't overlap (except while the player rolls or the boss lunges)
CHASE_SPEED = 110  # px/s, while idle and farther than the distance he wants ...
BACK_SPEED = 70  # ... he steps back while closer than it by more than KEEP_SLACK
KEEP_MIN, KEEP_MAX = 90, 240  # that distance is hidden and drawn again at every attack
KEEP_SLACK = 40
FIRST_IDLE = 72  # 1.2 s before the first attack
# Every attack: tell (kind shown, target follows the player) -> release (committed) -> hit. Each has its own answer:
#   slam:  walk OUT of the marked circle (it burns longer than the i-frames of a roll)
#   quake: read the cracks and WALK INTO A GAP (random every time, one always runs through the player; also longer than
#          the i-frames)
#   lunge: ROLL through the hit (it follows the player until the hit, so walking never escapes it)
# He can be hurt at any time. Walking out of an attack only avoids it; a roll THROUGH a lunge also stuns him.
# Nothing about the current attack is hidden or faked: the shown kind is the real one, and the progress of the tell and of
# the release reach 1 exactly when they end. Their lengths are random, so they must be read, not learned by heart:
# a tell lasts its shortest length plus 0..SPREAD frames, and LEVELS gives the release of a lunge.
SLAM_TELL, SLAM_SPREAD, SLAM_RELEASE = 16, 12, 48
QUAKE_TELL, QUAKE_SPREAD, QUAKE_RELEASE = 20, 12, 60
LONGEST_RELEASE = max(SLAM_RELEASE, QUAKE_RELEASE)  # scale of the time since the release in the observation
LUNGE_TELL, LUNGE_SPREAD = 22, 16  # the length of its release is random, see LEVELS
SLAM_RADIUS = 110  # around the locked spot
SLAM_LEAP_MAX = 250  # locked spot this close: the boss leaps onto it; farther: he throws a hot sfenj at it
QUAKE_CRACKS = 8  # cracks bursting out of him: the first at the player, the others at random angles
QUAKE_GAPS = 1.0, 2.5  # the angles between them are drawn in this proportion, then scaled to a full turn
QUAKE_CORE = 100  # the ground bursts everywhere this close to his center: no safe spot next to him
CRACK_HALF_WIDTH = 34  # at his center ...
CRACK_SPREAD = 0.08  # ... and this much wider per px of distance
QUAKE_WAY_OUT = 28  # he only makes patterns with a gap within this many frames of walking (of the 60 of the release)
LUNGE_HIT_RADIUS = 85  # half-width of the lunge box
LUNGE_BACK = 45  # the box starts this far behind his starting point
LUNGE_OVERSHOOT = 200  # the hitbox reaches this far past the target (his skimmer thrust) ...
LUNGE_CARRY = 40  # ... but his body only slides this far past it, so he stays punishable
HIT_FRAMES = {"slam": 14, "quake": 14, "lunge": 1}  # how long the hitbox stays active
DAMAGE = {"slam": 50, "quake": 50, "lunge": 80}
LUNGE_SHARE = 0.4  # of his attacks where he has it (levels 2 and 3): walking alone must not win by a lucky draw
KINDS = {  # kind: (shortest tell, random extra)
    "slam": (SLAM_TELL, SLAM_SPREAD),
    "quake": (QUAKE_TELL, QUAKE_SPREAD),
    "lunge": (LUNGE_TELL, LUNGE_SPREAD),
}
# Difficulty levels. Each: attacks used, frames of a lunge's release (min, max).
LEVELS = {
    1: (("slam", "quake"), (24, 24)),  # walking only
    2: (("slam", "quake", "lunge"), (24, 24)),  # + the roll, always with the same timing
    3: (("slam", "quake", "lunge"), (20, 34)),  # + random timing: the full fight
}
FULL_FIGHT = 3
BOSS_ATTACK_FRAMES = 16  # 0.27 s after the hit before he can move again
RECOVER_MIN = 25  # 0.4 s idle after an attack ...
RECOVER_MAX = 50  # ... up to 0.83 s
COMBO_CHANCE = 0.1  # chance that the next attack follows after only COMBO_GAP frames ...
COMBO_CHANCE_PHASE2 = 0.3  # ... and in phase 2
COMBO_GAP = 6  # 0.1 s
STAGGER_FRAMES = 75  # 1.25 s stunned after the player rolled through his lunge
DRINK_PUNISH_RANGE = 200  # an idle boss this close attacks at once if the player drinks
STRING_CHANCE = 0.4  # phase 2: a slam can start "three for a dirham", three slams in a row ...
STRING_LENGTH = 3
STRING_TELL = 12  # ... the 2nd and 3rd with a short fixed tell (their release is the normal slam release)
STRING_REST = 60  # after the 3rd slam he is out of breath (x phase-2 rate)
PHASE2_ROAR = 60  # 1 s: on reaching phase 2 his next rest becomes a roar
PHASE2_RATE = 0.65  # phase 2 (boss HP <= 50%): tells and recoveries are shorter (the release is not)

WALKS = [(math.cos(i * math.pi / 4), math.sin(i * math.pi / 4)) for i in range(8)]

HURT_FLASH = 12  # frames of red flash after a hit (visual only)


@dataclass(slots=True)
class State:
    rng: random.Random
    level: int = FULL_FIGHT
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
    hurt: int = 0  # frames left of the red flash (boss hits only, not the burn)
    calm: int = 0  # frames since the last spoon hit that hurt the boss (above BURN_AFTER: burning)
    # boss
    bx: float = 760.0
    by: float = H / 2
    boss_hp: int = BOSS_HP
    boss_state: str = "idle"  # "idle" -> "wind" (tell) -> "release" -> "attack" -> "stagger" (stunned, if the player rolled through a lunge) -> "idle"
    boss_kind: str = "slam"  # "slam", "lunge" or "quake"
    cracks: tuple = ()  # angles of the cracks of the current quake, set when its release starts
    boss_timer: int = FIRST_IDLE  # frames left in boss_state
    boss_timer_total: int = FIRST_IDLE  # length of the current boss_state
    boss_hit_done: bool = False  # this attack has hit or missed
    keep: float = 160.0  # distance he wants from the player while idle (hidden)
    tx: float = 0.0  # target: follows the player until the release (a lunge: until the hit), then locked
    ty: float = 0.0
    ax: float = 1.0  # aim: from the boss to the target (follows it, locked with it)
    ay: float = 0.0
    sx: float = 0.0  # where the boss stood when the release started
    sy: float = 0.0
    string_left: int = 0  # slams left in a phase-2 string, this one included (0 = no string)
    roared: bool = False  # the phase-2 roar has happened
    boss_hurt: int = 0  # frames left of the white flash
    # match
    frame: int = 0
    result: str = ""  # "" while fighting, then "dead" or "victory"


def new_game(seed=None, level=FULL_FIGHT):
    """A new fight. The seed also picks where both fighters start (player on the left, boss on the right)."""
    s = State(rng=random.Random(seed), level=level)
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


def release_progress(s):
    """How far the release is, 0 to 1. He hits at 1."""
    return 1 - max(0, s.boss_timer) / s.boss_timer_total


def slam_leaps(s):
    """A slam on a close spot is a leap onto it; on a far spot he throws a hot sfenj at it and stays put."""
    x, y = release_start(s)
    return math.hypot(s.tx - x, s.ty - y) <= SLAM_LEAP_MAX


def release_end(s):
    """Where the boss stands on the hit frame (he moves there in a straight line during the release)."""
    x, y = release_start(s)
    if s.boss_kind == "quake" or (s.boss_kind == "slam" and not slam_leaps(s)):
        return x, y
    return clamp_boss(s.tx, s.ty)  # leap or lunge: onto the spot (the lunge then carries on, see update)


def on_crack(s, px, py, margin=0):
    """True if (px, py) is hit by the quake, or closer than margin to one of its cracks."""
    dx, dy = px - s.bx, py - s.by
    if math.hypot(dx, dy) < QUAKE_CORE + margin:
        return True
    for angle in s.cracks:
        ux, uy = math.cos(angle), math.sin(angle)
        along = dx * ux + dy * uy
        if along > 0 and abs(dy * ux - dx * uy) < CRACK_HALF_WIDTH + CRACK_SPREAD * along + margin:
            return True
    return False


def way_out(s, max_frames, margin=0):
    """Shortest straight walk (in the 8 directions) that ends in a gap of the quake: (frames, x, y), or None."""
    for frames in range(4, max_frames + 1, 4):
        step = MOVE_SPEED * DT * frames
        for x, y in WALKS:
            px = min(max(s.px + x * step, PLAYER_MARGIN), W - PLAYER_MARGIN)
            py = min(max(s.py + y * step, PLAYER_MARGIN), H - PLAYER_MARGIN)
            if not on_crack(s, px, py, margin):
                return frames, x, y
    return None


def crack_the_ground(s):
    """Random cracks around him: one through the player, and at least one gap the player can reach in time."""
    aim = math.atan2(s.py - s.by, s.px - s.bx)
    for attempt in range(20 * QUAKE_CRACKS):  # a player stuck in a corner may need a pattern with fewer cracks
        gaps = [s.rng.uniform(*QUAKE_GAPS) for _ in range(QUAKE_CRACKS - attempt // 20)]
        angles, angle = [aim], aim
        for gap in gaps[:-1]:
            angle += gap * 2 * math.pi / sum(gaps)
            angles.append(angle)
        s.cracks = tuple(angles)
        if way_out(s, QUAKE_WAY_OUT):
            return


def in_hitbox(s, px, py):
    """True if a player at (px, py) is inside the current attack's hitbox: exactly the red shape that is drawn."""
    if s.boss_kind == "slam":
        return math.hypot(px - s.tx, py - s.ty) < SLAM_RADIUS
    if s.boss_kind == "quake":
        return on_crack(s, px, py)
    x, y = release_start(s)  # lunge: a box along the charge, from behind his start to past the target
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
    s.calm += 1
    if s.calm > BURN_AFTER and s.calm % BURN_EVERY == 0:
        s.hp -= 1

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
            s.boss_hp -= STUN_DAMAGE if s.boss_state == "stagger" else ATTACK_DAMAGE
            s.boss_hurt = 8
            s.calm = 0

    # ---------- boss state machine ----------
    kinds, lunge_release = LEVELS[s.level]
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
        gap = math.hypot(s.px - s.bx, s.py - s.by)
        if gap < s.keep - KEEP_SLACK:
            dx, dy = unit(s.bx - s.px, s.by - s.py)
            s.bx, s.by = clamp_boss(s.bx + dx * BACK_SPEED * DT, s.by + dy * BACK_SPEED * DT)
        elif gap > s.keep:
            dx, dy = unit(s.px - s.bx, s.py - s.by)
            s.bx += dx * CHASE_SPEED * DT
            s.by += dy * CHASE_SPEED * DT
        if s.boss_timer <= 0:
            if s.string_left > 0:  # next slam of a string: short fixed tell
                s.boss_kind = "slam"
                tell, spread = STRING_TELL, 0
            else:
                # any attack at any distance: all reach
                if "lunge" in kinds and s.rng.random() < LUNGE_SHARE:
                    s.boss_kind = "lunge"
                else:
                    s.boss_kind = s.rng.choice([k for k in kinds if k != "lunge"])
                tell, spread = KINDS[s.boss_kind]
                tell = round(tell * rate)
                spread = round(spread * rate)
                if s.boss_kind == "slam" and rate < 1 and s.rng.random() < STRING_CHANCE:
                    s.string_left = STRING_LENGTH
            s.boss_state = "wind"
            s.boss_timer = s.boss_timer_total = tell + s.rng.randint(0, spread)
            s.boss_hit_done = False
            s.keep = s.rng.uniform(KEEP_MIN, KEEP_MAX)

    elif s.boss_state == "wind":
        if s.boss_timer <= 0:
            s.boss_state = "release"  # target and aim lock at the end of this frame (except a lunge's)
            if s.boss_kind == "lunge":
                s.boss_timer = s.rng.randint(*lunge_release)
            else:
                s.boss_timer = SLAM_RELEASE if s.boss_kind == "slam" else QUAKE_RELEASE
            s.boss_timer_total = s.boss_timer

    elif s.boss_state == "release":
        done = release_progress(s)
        ex, ey = release_end(s)
        s.bx = s.sx + (ex - s.sx) * done
        s.by = s.sy + (ey - s.sy) * done
        if s.boss_timer <= 0:
            s.boss_state = "attack"
            s.boss_timer = s.boss_timer_total = BOSS_ATTACK_FRAMES

    if s.boss_state == "attack" and not s.boss_hit_done:  # not elif: the first hit frame is the last release frame
        if in_hitbox(s, s.px, s.py) and not invincible(s):
            s.boss_hit_done = True
            s.hp -= DAMAGE[s.boss_kind]
            s.hurt = HURT_FLASH
            s.drink = 0  # the jug spills
        elif BOSS_ATTACK_FRAMES - s.boss_timer + 1 >= HIT_FRAMES[s.boss_kind]:  # it missed
            s.boss_hit_done = True
            if s.boss_kind == "lunge" and in_hitbox(s, s.px, s.py):  # rolled through, not out of the way
                s.boss_state = "stagger"
                s.boss_timer = s.boss_timer_total = STAGGER_FRAMES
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
        s.boss_state = "idle"  # guard up again, a short rest and no combo
        s.boss_timer = s.boss_timer_total = round(RECOVER_MIN * rate)

    # ---------- bodies: push the player out of the boss ----------
    # no push while he leaps or charges through the player's spot
    passing = (s.boss_state == "release" and s.boss_kind != "quake") or (
        s.boss_state == "attack" and s.boss_kind == "lunge"
    )
    if s.roll == 0 and not passing:
        dist = math.hypot(s.px - s.bx, s.py - s.by)
        if dist < BODY_DISTANCE:
            nx, ny = unit(s.px - s.bx, s.py - s.by)
            s.px = min(max(s.bx + nx * BODY_DISTANCE, PLAYER_MARGIN), W - PLAYER_MARGIN)
            s.py = min(max(s.by + ny * BODY_DISTANCE, PLAYER_MARGIN), H - PLAYER_MARGIN)

    # ---------- target: follows the player through the tell, locks on the first release frame (a lunge never locks) ----------
    locking = s.boss_state == "wind" or (s.boss_state == "release" and s.boss_timer == s.boss_timer_total)
    if locking:
        s.sx, s.sy = s.bx, s.by
        if s.boss_state == "release" and s.boss_kind == "quake":
            crack_the_ground(s)
    if locking or (s.boss_state == "release" and s.boss_kind == "lunge"):
        s.tx, s.ty = s.px, s.py
        s.ax, s.ay = unit(s.tx - s.sx, s.ty - s.sy)

    # ---------- end of the fight ----------
    if s.hp <= 0:
        s.hp = 0
        s.result = "dead"
    elif s.boss_hp <= 0:
        s.boss_hp = 0
        s.result = "victory"
