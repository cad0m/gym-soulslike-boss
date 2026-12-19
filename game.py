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
HEAL_AMOUNT = 45
PLAYER_RADIUS = 16  # visual only, hits use center distances
PLAYER_MARGIN = 20  # the player stays this far from the arena border
MOVE_SPEED = 220  # px/s
ATTACK_MOVE_FACTOR = 0.3  # the player moves slower while attacking
STAMINA_REGEN = 35  # per second, while not rolling or attacking
ROLL_COST = 25
ROLL_FRAMES = 21  # 0.35 s
ROLL_IFRAMES = 10  # the first 0.17 s of a roll are invincible
ROLL_SPEED = 520  # px/s
ATTACK_COST = 20
ATTACK_FRAMES = 18  # 0.30 s
ATTACK_HIT_FRAME = 6  # the hit lands 0.1 s after the press
ATTACK_RANGE = 110
ATTACK_DAMAGE = 12

# Boss
BOSS_HP = 100
BOSS_RADIUS = 45  # visual only
BOSS_MARGIN = 40
BODY_DISTANCE = 60  # bodies don't overlap (except while the player rolls or the boss lunges)
CHASE_SPEED = 90  # px/s, while idle
FIRST_IDLE = 72  # 1.2 s before the first attack
SLAM_NEAR = 170  # player closer than this: slam or sweep (50/50)
SWEEP_CHANCE = 0.5
SLAM_CHANCE = 0.35  # player further: slam with this probability, else lunge
SLAM_WIND = 48  # 0.8 s
SLAM_RADIUS = 150
SLAM_DAMAGE = 70
LUNGE_WIND = 54  # 0.9 s
LUNGE_LOCK = 15  # the lunge target locks 0.25 s before the charge
LUNGE_SPEED = 650  # px/s
LUNGE_HIT_RADIUS = 55
LUNGE_DAMAGE = 60
SWEEP_WIND = 40  # 0.67 s, the direction is locked from the start
SWEEP_RANGE = 185
SWEEP_HALF_ANGLE = math.radians(65)  # the sweep covers a 130 degree cone in front of the boss
SWEEP_COS = math.cos(SWEEP_HALF_ANGLE)
SWEEP_DAMAGE = 56
BOSS_ATTACK_FRAMES = 21  # 0.35 s
RECOVER_MIN = 30  # 0.5 s idle after an attack ...
RECOVER_MAX = 60  # ... up to 1.0 s
PHASE2_RATE = 0.65  # phase 2 (boss HP <= 50%): wind-ups and recoveries are shorter
COMBO_CHANCE = 0.25  # phase 2: chance to chain the next attack immediately
COMBO_GAP = 6  # 0.1 s
DELAY_CHANCE = 0.4  # chance that a full telegraph is held a bit longer (not in the observation)
DELAY_MIN = 6  # 0.1 s
DELAY_MAX = 30  # 0.5 s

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
    hurt: int = 0  # frames left of the red flash
    # boss
    bx: float = 760.0
    by: float = H / 2
    boss_hp: int = BOSS_HP
    boss_state: str = "idle"  # "idle" -> "wind" -> "attack" -> "idle"
    boss_kind: str = "slam"  # "slam", "lunge" or "sweep"
    boss_timer: int = FIRST_IDLE  # frames left in boss_state
    boss_timer_total: int = FIRST_IDLE  # length of the current boss_state
    boss_hit_done: bool = False  # each boss attack hits at most once
    boss_hold: int = 0  # extra frames of a delayed attack, spent after the wind-up timer reaches 0
    tx: float = 0.0  # lunge target
    ty: float = 0.0
    ax: float = 1.0  # aim: direction of the lunge charge or of the sweep
    ay: float = 0.0
    boss_hurt: int = 0  # frames left of the white flash
    # match
    frame: int = 0
    result: str = ""  # "" while fighting, then "dead" or "victory"


def new_game(seed=None):
    return State(rng=random.Random(seed))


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

    busy = s.roll > 0 or s.attack > 0
    if s.roll > 0:
        s.roll -= 1
        s.px += s.rx * ROLL_SPEED * DT
        s.py += s.ry * ROLL_SPEED * DT
    else:
        speed = MOVE_SPEED
        if s.attack > 0:
            speed = MOVE_SPEED * ATTACK_MOVE_FACTOR
        s.px += move_x * speed * DT
        s.py += move_y * speed * DT
    if s.attack > 0:
        s.attack -= 1

    # ---------- player: actions (one per frame, roll has priority) ----------
    if roll and s.roll == 0 and s.stamina >= ROLL_COST:
        s.stamina -= ROLL_COST
        s.roll = ROLL_FRAMES
        s.rx, s.ry = s.fx, s.fy
        s.attack = 0  # rolling cancels the attack
    elif attack and not busy and s.stamina >= ATTACK_COST:
        s.stamina -= ATTACK_COST
        s.attack = ATTACK_FRAMES
    elif heal and not busy and s.flasks > 0 and s.hp < PLAYER_HP:
        s.flasks -= 1
        s.hp = min(PLAYER_HP, s.hp + HEAL_AMOUNT)

    if s.roll == 0 and s.attack == 0:
        s.stamina = min(MAX_STAMINA, s.stamina + STAMINA_REGEN * DT)

    s.px = min(max(s.px, PLAYER_MARGIN), W - PLAYER_MARGIN)
    s.py = min(max(s.py, PLAYER_MARGIN), H - PLAYER_MARGIN)

    if s.attack == ATTACK_FRAMES - ATTACK_HIT_FRAME:
        if math.hypot(s.bx - s.px, s.by - s.py) < ATTACK_RANGE:
            s.boss_hp -= ATTACK_DAMAGE
            s.boss_hurt = 8

    # ---------- boss state machine ----------
    rate = 1.0
    if phase(s) == 2:
        rate = PHASE2_RATE
    s.boss_timer -= 1

    if s.boss_state == "idle":
        if math.hypot(s.px - s.bx, s.py - s.by) > BODY_DISTANCE + 8:
            dx, dy = unit(s.px - s.bx, s.py - s.by)
            s.bx += dx * CHASE_SPEED * DT
            s.by += dy * CHASE_SPEED * DT
        if s.boss_timer <= 0:
            dist = math.hypot(s.px - s.bx, s.py - s.by)
            if dist < SLAM_NEAR:
                if s.rng.random() < SWEEP_CHANCE:
                    s.boss_kind = "sweep"
                    wind = SWEEP_WIND
                else:
                    s.boss_kind = "slam"
                    wind = SLAM_WIND
            elif s.rng.random() < SLAM_CHANCE:
                s.boss_kind = "slam"
                wind = SLAM_WIND
            else:
                s.boss_kind = "lunge"
                wind = LUNGE_WIND
            s.boss_state = "wind"
            s.boss_timer = s.boss_timer_total = round(wind * rate)
            s.boss_hit_done = False
            s.boss_hold = 0
            if s.rng.random() < DELAY_CHANCE:
                s.boss_hold = s.rng.randint(DELAY_MIN, DELAY_MAX)
            s.tx, s.ty = s.px, s.py
            s.ax, s.ay = unit(s.px - s.bx, s.py - s.by)

    elif s.boss_state == "wind":
        if s.boss_kind == "lunge" and s.boss_timer >= LUNGE_LOCK:
            s.tx, s.ty = s.px, s.py  # track the player until the lock
        if s.boss_timer <= 0 and s.boss_hold > 0:
            s.boss_hold -= 1  # delayed attack: telegraph full, the hit waits
        elif s.boss_timer <= 0:
            s.boss_state = "attack"
            s.boss_timer = s.boss_timer_total = BOSS_ATTACK_FRAMES
            if s.boss_kind == "lunge":
                s.ax, s.ay = unit(s.tx - s.bx, s.ty - s.by)

    elif s.boss_state == "attack":
        if s.boss_kind == "slam" and not s.boss_hit_done:
            s.boss_hit_done = True  # the slam only hits on its first frame
            dist = math.hypot(s.px - s.bx, s.py - s.by)
            if dist < SLAM_RADIUS and not invincible(s):
                s.hp -= SLAM_DAMAGE
                s.hurt = HURT_FLASH
        if s.boss_kind == "sweep" and not s.boss_hit_done:
            s.boss_hit_done = True  # the sweep also hits on its first frame only
            dx = s.px - s.bx
            dy = s.py - s.by
            dist = math.hypot(dx, dy)
            in_cone = dist < 1 or (dx * s.ax + dy * s.ay) / dist > SWEEP_COS
            if dist < SWEEP_RANGE and in_cone and not invincible(s):
                s.hp -= SWEEP_DAMAGE
                s.hurt = HURT_FLASH
        if s.boss_kind == "lunge":
            s.bx += s.ax * LUNGE_SPEED * DT
            s.by += s.ay * LUNGE_SPEED * DT
            s.bx = min(max(s.bx, BOSS_MARGIN), W - BOSS_MARGIN)
            s.by = min(max(s.by, BOSS_MARGIN), H - BOSS_MARGIN)
            dist = math.hypot(s.px - s.bx, s.py - s.by)
            if not s.boss_hit_done and dist < LUNGE_HIT_RADIUS and not invincible(s):
                s.boss_hit_done = True
                s.hp -= LUNGE_DAMAGE
                s.hurt = HURT_FLASH
        if s.boss_timer <= 0:
            s.boss_state = "idle"
            recover = round(s.rng.randint(RECOVER_MIN, RECOVER_MAX) * rate)
            if rate < 1 and s.rng.random() < COMBO_CHANCE:
                recover = COMBO_GAP
            s.boss_timer = s.boss_timer_total = recover

    # ---------- bodies: push the player out of the boss ----------
    lunging = s.boss_state == "attack" and s.boss_kind == "lunge"
    if s.roll == 0 and not lunging:
        dist = math.hypot(s.px - s.bx, s.py - s.by)
        if dist < BODY_DISTANCE:
            nx, ny = unit(s.px - s.bx, s.py - s.by)
            s.px = min(max(s.bx + nx * BODY_DISTANCE, PLAYER_MARGIN), W - PLAYER_MARGIN)
            s.py = min(max(s.by + ny * BODY_DISTANCE, PLAYER_MARGIN), H - PLAYER_MARGIN)

    # ---------- end of the fight ----------
    if s.hp <= 0:
        s.hp = 0
        s.result = "dead"
    elif s.boss_hp <= 0:
        s.boss_hp = 0
        s.result = "victory"
