"""Drawing the boss fight with pygame: used for human play and GIFs, never during training."""

import dataclasses
import math
import random
from pathlib import Path

import arabic_reshaper
import art
import pygame
import pygame.gfxdraw as gfx
from bidi.algorithm import get_display

import config
import game as g

pygame.font.init()


ARABIC_FONT_FILE = Path(__file__).parent / "assets" / "fonts" / "DejaVuSansCondensed-Bold.ttf"


def arabic_font(name, size, bold=True):
    """A font that has Arabic letters. Uses the copy in assets/fonts (same look on Linux and Windows),
    else the installed font, else pygame's default font."""
    path = ARABIC_FONT_FILE if ARABIC_FONT_FILE.exists() else pygame.font.match_font(name, bold=bold)
    return pygame.font.Font(path, size)


def ar(text):
    """Arabic text ready for pygame: letters joined and ordered right to left."""
    return get_display(arabic_reshaper.reshape(text))


# DejaVu Sans has the joined Arabic letter forms that arabic_reshaper produces (Noto Arabic shows empty boxes)
FONT_AR_TITLE = arabic_font("dejavusans", 52)
FONT_AR = arabic_font("dejavusans", 25)
FONT_AR_SMALL = arabic_font("dejavusans", 20)
FONT_AR_ANNOUNCE = arabic_font("dejavusans", 36)


def shadowed(font, text, color):
    """Arabic text with a dark drop shadow, readable on any background."""
    img = font.render(ar(text), True, color)
    shadow = font.render(ar(text), True, (8, 6, 12))
    surf = pygame.Surface((img.get_width() + 3, img.get_height() + 3), pygame.SRCALPHA)
    surf.blit(shadow, (3, 3))
    surf.blit(img, (0, 0))
    return surf


# Linux names first, then the Windows equivalents (Times New Roman, Segoe UI, Consolas)
FONT_TITLE = pygame.font.SysFont("liberationserif,dejavuserif,notoserif,timesnewroman,serif", 92)
FONT_BOSS = pygame.font.SysFont("liberationserif,dejavuserif,notoserif,timesnewroman,serif", 23)
FONT_UI = pygame.font.SysFont("ubuntu,notosans,dejavusans,segoeui,arial,sans", 17, bold=True)
FONT_SMALL = pygame.font.SysFont("ubuntumono,dejavusansmono,liberationmono,consolas,monospace", 15)

WHITE = (255, 255, 255)
DUST = [(120, 118, 128), (96, 94, 106), (140, 136, 140)]
VIGNETTE_RED = art.make_vignette((150, 10, 24), 1.4)


# ---------- small helpers ----------
def local(cx, cy, fx, fy, x, y):
    """Screen position of the point x pixels forward and y pixels right of (cx, cy), facing (fx, fy)."""
    return (cx + fx * x - fy * y, cy + fy * x + fx * y)


def ease_out(t):
    return 1 - (1 - t) * (1 - t)


def smooth(t):
    return t * t * (3 - 2 * t)


def boss_progress(s):
    """How far the boss is into its current state, from 0 to 1."""
    if s.boss_state == "release":
        return g.release_progress(s)
    if s.boss_timer_total <= 0:
        return 1.0
    return 1 - max(0, s.boss_timer) / s.boss_timer_total


def blit_rotated(dest, img, x, y, angle, scale=1.0):
    """Draw img centered on (x, y), rotated to face the angle (radians, screen coordinates)."""
    rotated = pygame.transform.rotozoom(img, -math.degrees(angle), scale)
    dest.blit(rotated, rotated.get_rect(center=(round(x), round(y))))
    return rotated


def tinted(img, color):
    """Copy of img with color added to every pixel (for hit flashes).
    Blitting a solid surface is ~15x faster than fill() with a blend flag."""
    solid = pygame.Surface(img.get_size())
    solid.fill(color)
    copy = img.copy()
    copy.blit(solid, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    return copy


def add_light(dest, x, y, radius, color):
    light = art.glow(radius, color)
    size = light.get_width()
    dest.blit(light, (round(x) - size // 2, round(y) - size // 2), special_flags=pygame.BLEND_RGB_ADD)


def ring(surf, x, y, radius, width, color):
    for i in range(width):
        if radius - i > 0:
            gfx.aacircle(surf, round(x), round(y), round(radius) - i, color)


def fill_circle(surf, x, y, radius, color):
    if radius >= 1:
        gfx.filled_circle(surf, round(x), round(y), round(radius), color)
        gfx.aacircle(surf, round(x), round(y), round(radius), color)


def fill_poly(surf, points, color):
    gfx.filled_polygon(surf, points, color)
    gfx.aapolygon(surf, points, color)


def arc_band(cx, cy, start, end, r_out, r_in, taper=False):
    """Polygon of a ring segment from angle start to end. With taper, the band is thin at the start."""
    outer = []
    inner = []
    for i in range(17):
        t = i / 16
        angle = start + (end - start) * t
        width = r_out - r_in
        if taper:
            width = (r_out - r_in) * (0.15 + 0.85 * t)
        outer.append((cx + math.cos(angle) * r_out, cy + math.sin(angle) * r_out))
        inner.append((cx + math.cos(angle) * (r_out - width), cy + math.sin(angle) * (r_out - width)))
    inner.reverse()
    return outer + inner


def dashed(surf, points, color, width, offset, dash=14):
    """Closed outline drawn as dashes that crawl along it (offset in pixels): the "still tracking" look."""
    walked = offset % (2 * dash)
    for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]):
        length = math.hypot(x1 - x0, y1 - y0)
        t = 0.0
        while t < length:
            step = min(dash - walked % dash, length - t)
            if int(walked // dash) % 2 == 0:
                a = t / length
                b = (t + step) / length
                start = (x0 + (x1 - x0) * a, y0 + (y1 - y0) * a)
                pygame.draw.line(surf, color, start, (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b), width)
            t += step
            walked += step


CRACK_REACH = 1150  # px: longer than the arena


def crack_shape(s, angle):
    """Outline of one crack of the quake, exactly as wide as in game.on_crack."""
    ux, uy = math.cos(angle), math.sin(angle)
    near, far = g.CRACK_HALF_WIDTH, g.CRACK_HALF_WIDTH + g.CRACK_SPREAD * CRACK_REACH
    corners = [(0, near), (CRACK_REACH, far), (CRACK_REACH, -far), (0, -near)]
    return [local(s.bx, s.by, ux, uy, x, y) for x, y in corners]


def crack_line(s, angle, reach):
    """The jagged fissure in the middle of a crack, from him to reach (visual only)."""
    ux, uy = math.cos(angle), math.sin(angle)
    steps = max(1, int(reach // 28))
    return [local(s.bx, s.by, ux, uy, k * 28, 9 * math.sin(k * 2.4 + angle * 40)) for k in range(steps + 1)]


def star4(surf, x, y, size, color):
    """A four-point sparkle (the release glint)."""
    thin = size * 0.22
    points = []
    for i in range(8):
        r = size if i % 2 == 0 else thin
        angle = math.pi / 4 * i
        points.append((x + math.cos(angle) * r, y + math.sin(angle) * r))
    fill_poly(surf, points, color)


def text(surf, msg, font, color, center):
    img = font.render(msg, True, color)
    surf.blit(img, img.get_rect(center=center))


class Renderer:
    def __init__(self):
        self.world = pygame.Surface((g.W, g.H))
        self.flash_layer = pygame.Surface((g.W, g.H))
        self.quake_layer = pygame.Surface((g.W, g.H), pygame.SRCALPHA)
        self.rng = random.Random()
        self.reset()

    def reset(self):
        self.prev = None
        self.last_frame = 0
        self.particles = []  # [x, y, vx, vy, life, max_life, size, color, buoyancy]
        self.ghosts = []  # afterimages: [image, x, y, life, max_life]
        self.decals = []  # scorch marks: [x, y, radius, life, max_life]
        self.oil = []  # olive oil puddles: [x, y, radius, life, max_life]
        self.callouts = []  # floating texts: [image, x, y, life, max_life]
        self.announcement = None  # [image, life, max_life]
        self.money = 0  # damage counter in dirhams
        self.intro_done = False
        self.shake = 0.0
        self.flash = 0.0
        self.red = 0.0
        self.heal_glow = 0.0
        self.freeze = 0  # hit-stop: play.py skips game updates while this is > 0
        self.hp_lag = g.PLAYER_HP
        self.hp_lag_wait = 0
        self.boss_lag = g.BOSS_HP
        self.boss_lag_wait = 0
        self.damage_timer = 0
        self.walk = 0.0
        self.moving = False
        self.boss_angle = math.pi
        self.weapon_head = (0.0, 0.0)
        self.glint = 0  # frames left of the release glint
        self.phase2_time = 0
        self.end_time = 0

    # ---------- particles ----------
    def burst(self, x, y, count, speed, life, size, colors, buoyancy=0.0, direction=None, spread=math.pi, shape="dot"):
        for _ in range(count):
            angle = self.rng.uniform(0, 2 * math.pi)
            if direction is not None:
                angle = direction + self.rng.uniform(-spread, spread)
            v = self.rng.uniform(speed * 0.3, speed)
            frames = self.rng.randint(life // 2, life)
            self.particles.append(
                [
                    x,
                    y,
                    math.cos(angle) * v,
                    math.sin(angle) * v,
                    frames,
                    frames,
                    self.rng.uniform(size * 0.5, size),
                    self.rng.choice(colors),
                    buoyancy,
                    shape,
                ]
            )

    def callout(self, text, x, y, color, font=None, life=60):
        """Floating text above the boss."""
        if font is None:
            font = FONT_AR
        self.callouts.append([shadowed(font, text, color), x, y, life, life])

    def announce(self, text, color, life=90):
        """Big text in the middle-top of the screen."""
        self.announcement = [shadowed(FONT_AR_ANNOUNCE, text, color), life, life]

    # ---------- reacting to what happened since the last draw ----------
    def events(self, s, p):
        if s.boss_hp < p.boss_hp:
            if self.damage_timer == 0:
                self.money = 0
            hits = max(1, round((p.boss_hp - s.boss_hp) / g.ATTACK_DAMAGE))
            self.money += hits * config.MONEY_PER_HIT
            self.damage_timer = 100
            self.boss_lag_wait = 35
            direction = math.atan2(s.by - s.py, s.bx - s.px)
            hit_x = s.bx - math.cos(direction) * 30
            hit_y = s.by - math.sin(direction) * 30
            self.burst(hit_x, hit_y, 16, 420, 24, 4, [WHITE, art.GOLD, art.EMBER_HOT], direction=direction, spread=0.9)
            self.burst(hit_x, hit_y, 3, 300, 40, 4, [(214, 36, 44)], direction=direction, spread=1.0, shape="apple")
            self.burst(hit_x, hit_y, 3, 300, 40, 5, [(196, 140, 60)], direction=direction, spread=1.0, shape="sfenj")
            self.shake = max(self.shake, 5)
            self.freeze = max(self.freeze, 4)

        hit = s.hurt > p.hurt  # a boss hit (the burn also costs HP, but without the red flash)
        if s.calm > g.BURN_AFTER >= p.calm:
            self.callout(config.BURN, s.px, s.py - 60, art.EMBER_HOT, FONT_AR_ANNOUNCE, 70)

        if hit:
            self.hp_lag_wait = 35
            self.burst(s.px, s.py, 26, 340, 28, 4, [art.HP_RED, art.HP_RED_LIGHT, (255, 210, 210)])
            self.shake = max(self.shake, 11)
            self.freeze = max(self.freeze, 6)
            self.red = 1.0

        if s.flasks < p.flasks:  # opens the jug: a few drops while drinking
            self.burst(s.px, s.py - 10, 6, 60, 30, 3, [art.OIL, art.OIL_LIGHT], buoyancy=-60)
        if s.hp > p.hp:  # the drink is finished
            self.burst(s.px, s.py, 30, 110, 50, 4, [(150, 255, 170), (255, 232, 150), WHITE], buoyancy=-260)
            self.heal_glow = 1.0
            self.callout(config.DRINK_DONE, s.px, s.py - 50, (170, 255, 180), FONT_AR_SMALL, 50)
        if p.drink > 0 and s.drink == 0 and hit:  # hit while drinking: the jug spills
            self.oil.append([s.px, s.py, 30, 300, 300])
            self.burst(s.px, s.py, 24, 260, 30, 5, [art.OIL, art.OIL_LIGHT, art.OIL_DARK])
            self.callout(config.DRINK_SPILLED, s.px, s.py - 50, art.OIL_LIGHT)
        if p.boss_state == "idle" and s.boss_state == "wind" and s.drink > 0:
            self.callout(config.DRINK_PUNISH, s.bx, s.by - 110, (255, 120, 110))

        if s.boss_state == "stagger" and p.boss_state != "stagger":  # rolled through his lunge
            self.callout(config.PERFECT, s.px, s.py - 60, art.GOLD, FONT_AR_ANNOUNCE, 40)
            for i in range(20):
                angle = i / 20 * 2 * math.pi
                self.burst(s.bx + math.cos(angle) * 40, s.by + math.sin(angle) * 40, 1, 300, 26, 4, [art.GOLD, WHITE],
                           direction=angle, spread=0.05)
            self.freeze = max(self.freeze, 4)
            self.callout(config.STAGGER, s.bx, s.by - 90, (190, 220, 255))

        if s.roll > 0 and p.roll == 0:
            back = math.atan2(-s.ry, -s.rx)
            if art.SLIDE:  # splash of olive oil where the slide starts
                self.oil.append([s.px, s.py, 24, 300, 300])
                self.burst(s.px, s.py, 18, 260, 26, 5, [art.OIL, art.OIL_LIGHT, art.OIL_DARK])
            else:
                self.burst(s.px - s.rx * 10, s.py - s.ry * 10, 10, 160, 22, 6, DUST, direction=back, spread=0.9)

        if p.boss_state == "wind" and s.boss_state == "release":
            self.glint = 10

        if p.boss_state == "release" and s.boss_state in ("attack", "stagger"):
            if s.boss_kind == "slam":  # lands on the locked spot (the boss, or his thrown sfenj)
                self.callout(config.SLAM, s.tx, s.ty - 80, WHITE, FONT_AR_TITLE, 45)
                self.burst(s.tx, s.ty, 46, 520, 34, 7, DUST)
                self.burst(s.tx, s.ty, 20, 380, 40, 4, [art.EMBER, art.EMBER_HOT], buoyancy=-120)
                self.decals.append([s.tx, s.ty, g.SLAM_RADIUS - 7, 240, 240])
                self.shake = max(self.shake, 15)
                self.flash = max(self.flash, 0.35)
            if s.boss_kind == "quake":
                self.burst(s.bx, s.by, 30, 420, 30, 7, DUST)
                for angle in s.cracks:
                    for x, y in crack_line(s, angle, 700)[3::3]:
                        self.burst(x, y, 2, 160, 34, 5, [art.EMBER, art.EMBER_HOT] + DUST, buoyancy=-160)
                self.shake = max(self.shake, 15)
                self.flash = max(self.flash, 0.3)
            if s.boss_kind == "lunge":
                back = math.atan2(-s.ay, -s.ax)
                self.burst(s.bx, s.by, 18, 300, 26, 7, DUST, direction=back, spread=0.7)
                self.shake = max(self.shake, 5)

        if s.boss_state == "wind" != p.boss_state and not s.string_left:
            line, color = {
                "slam": (config.SLAM_TELL, (255, 200, 150)),
                "quake": (config.QUAKE, (255, 190, 110)),
                "lunge": (config.LUNGE, (255, 120, 110)),
            }[s.boss_kind]
            self.callout(line, s.bx, s.by - 80, color)
        if p.boss_state == "stagger" and s.boss_state == "idle" and s.boss_timer_total > g.COMBO_GAP and not s.result:
            self.callout(config.RECOVER, s.bx + 40, s.by - 60, (190, 220, 255), FONT_AR_SMALL, 50)
            self.burst(s.bx + 30, s.by - 40, 1, 20, 40, 5, [(150, 200, 255)], buoyancy=200)  # sweat drop

        if p.boss_state == "idle" and s.boss_state == "wind" and s.string_left == g.STRING_LENGTH:
            self.callout(config.STRING, s.bx, s.by - 120, art.EMBER_HOT, FONT_AR_ANNOUNCE, 70)
        if s.roared and not p.roared and not s.result:  # the roar: a shockwave ring (it does no damage)
            for i in range(40):
                angle = i / 40 * 2 * math.pi
                self.burst(s.bx, s.by, 1, 520, 40, 6, [art.EMBER, art.EMBER_HOT, WHITE], direction=angle, spread=0.04)
            self.shake = max(self.shake, 12)

        if g.phase(p) == 1 and g.phase(s) == 2 and self.phase2_time == 0 and not s.result:
            self.announce(config.PHASE2, art.EMBER_HOT)
            self.burst(s.bx, s.by, 80, 460, 60, 5, [art.EMBER, art.EMBER_HOT, (255, 240, 200)], buoyancy=-80)
            self.shake = max(self.shake, 16)
            self.flash = max(self.flash, 0.8)
            self.freeze = max(self.freeze, 14)

        if s.result == "victory" and not p.result:
            for _ in range(260):
                angle = self.rng.uniform(0, 2 * math.pi)
                r = self.rng.uniform(0, 48)
                self.burst(
                    s.bx + math.cos(angle) * r,
                    s.by + math.sin(angle) * r,
                    1,
                    160,
                    120,
                    5,
                    [art.EMBER, art.EMBER_HOT, art.BOSS_BODY, art.BOSS_LIGHT, art.BONE],
                    buoyancy=-90,
                )
            self.shake = max(self.shake, 16)
            self.flash = 1.0
            self.freeze = max(self.freeze, 24)
        if s.result == "dead" and not p.result:
            self.burst(s.px, s.py, 60, 260, 70, 5, [art.ARMOR, art.ARMOR_LIGHT, art.STEEL, art.CAPE])
            self.shake = max(self.shake, 14)
            self.red = 1.0
            self.freeze = max(self.freeze, 20)

    # ---------- one game frame of visual simulation ----------
    def tick(self, s):
        alive = []
        for p in self.particles:
            p[0] += p[2] * g.DT
            p[1] += p[3] * g.DT
            p[2] *= 0.92
            p[3] = p[3] * 0.92 + p[8] * g.DT
            p[4] -= 1
            if p[4] > 0:
                alive.append(p)
        self.particles = alive

        alive = []
        for ghost in self.ghosts:
            ghost[3] -= 1
            if ghost[3] > 0:
                alive.append(ghost)
        self.ghosts = alive

        alive = []
        for decal in self.decals:
            decal[3] -= 1
            if decal[3] > 0:
                alive.append(decal)
        self.decals = alive

        alive = []
        for callout in self.callouts:
            callout[2] -= 0.5
            callout[3] -= 1
            if callout[3] > 0:
                alive.append(callout)
        self.callouts = alive
        if self.announcement is not None:
            self.announcement[1] -= 1
            if self.announcement[1] <= 0:
                self.announcement = None

        alive = []
        for puddle in self.oil:
            puddle[3] -= 1
            if puddle[3] > 0:
                alive.append(puddle)
        self.oil = alive
        if art.SLIDE and s.roll > 0 and not s.result:  # oil trail and drops behind the slide
            self.oil.append([s.px - s.rx * 6, s.py - s.ry * 6, 12, 240, 240])
            if self.rng.random() < 0.6:
                back = math.atan2(-s.ry, -s.rx)
                self.burst(s.px, s.py, 1, 200, 20, 4, [art.OIL, art.OIL_LIGHT], direction=back, spread=0.8)

        # embers from the boss in phase 2, sparks from the torches, dust behind a lunge
        if g.phase(s) == 2 and not s.result:
            self.phase2_time += 1
            if self.rng.random() < 0.6:
                self.burst(
                    s.bx + self.rng.uniform(-34, 34),
                    s.by + self.rng.uniform(-34, 34),
                    1,
                    40,
                    60,
                    3.5,
                    [art.EMBER, art.EMBER_HOT, (255, 70, 30), (90, 86, 84)],
                    buoyancy=-260,
                )  # charcoal sparks + ash
        if s.calm > g.BURN_AFTER and not s.result:
            self.red = max(self.red, 0.35)
            self.burst(s.px, s.py, 2, 50, 34, 4, [art.EMBER, art.EMBER_HOT, (255, 70, 30)], buoyancy=-260)
        for x, y in art.TORCHES:
            if self.rng.random() < 0.06:
                self.burst(x, y, 1, 30, 50, 2.5, [art.EMBER_HOT, art.EMBER], buoyancy=-200)
        if s.boss_state in ("release", "attack") and s.boss_kind == "lunge":
            self.burst(s.bx - s.ax * 30, s.by - s.ay * 30, 2, 90, 22, 6, DUST)

        # HP bars: the pale part waits a moment, then drains (like in Souls games)
        if s.hp > self.hp_lag:
            self.hp_lag = s.hp
        if self.hp_lag_wait > 0:
            self.hp_lag_wait -= 1
        else:
            self.hp_lag = max(s.hp, self.hp_lag - 0.7)
        if self.boss_lag_wait > 0:
            self.boss_lag_wait -= 1
        else:
            self.boss_lag = max(s.boss_hp, self.boss_lag - 0.5)
        if self.damage_timer > 0:
            self.damage_timer -= 1
        if self.glint > 0:
            self.glint -= 1
        self.heal_glow *= 0.95

    # ---------- main entry ----------
    def draw(self, s, screen):
        """Paint the game state s on screen (any pygame Surface of size W x H)."""
        if self.prev is None or s.frame < self.last_frame:
            self.reset()
            self.prev = dataclasses.replace(s)
            self.last_frame = s.frame
        steps = s.frame - self.last_frame
        if s.result:
            steps = 1  # the game is frozen after the fight, but particles keep moving

        if not self.intro_done:
            self.announce(config.INTRO, art.TEXT, 90)
            self.intro_done = True
        self.events(s, self.prev)
        for _ in range(steps):
            self.tick(s)
        moved = math.hypot(s.px - self.prev.px, s.py - self.prev.py)
        if steps > 0:
            self.moving = moved > 0.3 and s.roll == 0
        if self.moving:
            self.walk += moved
        self.turn_boss(s, steps)

        world = self.world
        world.blit(art.BACKGROUND, (0, 0))
        if self.phase2_time > 0:
            pulse = 0.75 + 0.25 * math.sin(s.frame * 0.08)
            art.RUNES_GLOW.set_alpha(int(255 * min(1.0, self.phase2_time / 60) * pulse))
            world.blit(art.RUNES_GLOW, (0, 0))
        for x, y, radius, life, max_life in self.decals:
            fade = life / max_life
            fill_circle(world, x, y, radius, (10, 8, 10, int(110 * fade)))
            ring(world, x, y, radius * 0.7, 2, (*art.EMBER, int(140 * fade * fade)))
        for x, y, radius, life, max_life in self.oil:
            fade = min(1.0, life / max_life * 1.6)
            fill_circle(world, x, y, radius, (*art.OIL_DARK, int(70 * fade)))
            if radius > 15:  # only the big puddle gets a shine, so the trail reads as one streak
                fill_circle(
                    world, x - radius * 0.25, y - radius * 0.25, radius * 0.35, (*art.OIL_LIGHT, int(110 * fade))
                )
        self.draw_torches(s)
        self.draw_telegraph(s)

        world.blit(art.SHADOW_BOSS, art.SHADOW_BOSS.get_rect(center=(round(s.bx) + 6, round(s.by) + 12)))
        if s.result != "dead":
            world.blit(art.SHADOW_KNIGHT, art.SHADOW_KNIGHT.get_rect(center=(round(s.px) + 3, round(s.py) + 7)))
        for image, x, y, life, max_life in self.ghosts:
            image.set_alpha(int(120 * life / max_life))
            world.blit(image, image.get_rect(center=(round(x), round(y))))

        boss_img = self.draw_boss(s)
        knight_img = self.draw_player(s)
        if steps > 0 and s.frame % 2 == 0:
            if s.roll > 0 and knight_img is not None:
                ghost_tint = (40, 70, 130)
                if art.SLIDE:
                    ghost_tint = (90, 70, 0)
                self.ghosts.append([tinted(knight_img, ghost_tint), s.px, s.py, 12, 12])
            dashing = s.boss_state == "release" and (s.boss_kind == "lunge" or s.boss_kind == "slam" and g.slam_leaps(s))
            if (dashing or (s.boss_state == "attack" and s.boss_kind == "lunge")) and boss_img is not None:
                self.ghosts.append([tinted(boss_img, (60, 10, 0)), s.bx, s.by, 14, 14])

        self.draw_effects(s)
        for x, y, vx, vy, life, max_life, size, color, buoyancy, shape in self.particles:
            fade = life / max_life
            if shape == "apple":
                fill_circle(world, x, y, size * 1.3, (*color, int(255 * fade)))
                fill_circle(world, x + size * 0.5, y - size * 1.2, size * 0.45, (70, 160, 60, int(255 * fade)))
            elif shape == "sfenj" and art.SFENJ is not None:
                art.SFENJ.set_alpha(int(255 * fade))
                world.blit(art.SFENJ, art.SFENJ.get_rect(center=(round(x), round(y))))
            elif shape == "sfenj":
                ring(world, x, y, size * 1.5, 3, (*color, int(255 * fade)))
            else:
                fill_circle(world, x, y, size * (0.4 + 0.6 * fade), (*color, int(255 * fade)))
        for img, x, y, life, max_life in self.callouts:
            img.set_alpha(int(255 * min(1.0, life / max_life * 3)))
            world.blit(img, img.get_rect(center=(round(x), round(y))))
        self.draw_lights(s)

        world.blit(art.VIGNETTE, (0, 0))
        if self.red > 0.02:
            VIGNETTE_RED.set_alpha(int(255 * self.red))
            world.blit(VIGNETTE_RED, (0, 0))
        if self.flash > 0.02:
            v = int(150 * self.flash)
            self.flash_layer.fill((v, v, v))
            world.blit(self.flash_layer, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

        offset_x = 0
        offset_y = 0
        if self.shake > 0.3:
            offset_x = round(self.rng.uniform(-1, 1) * self.shake)
            offset_y = round(self.rng.uniform(-1, 1) * self.shake)
        screen.fill(art.DEEP)
        screen.blit(world, (offset_x, offset_y))
        self.draw_hud(s, screen)
        if s.result:
            self.end_time += 1
            self.draw_banner(s, screen)

        self.shake *= 0.86
        self.flash *= 0.86
        self.red *= 0.93
        self.prev = dataclasses.replace(s)
        self.last_frame = s.frame

    # ---------- world ----------
    def turn_boss(self, s, steps):
        """The boss turns smoothly towards where it looks (visual only)."""
        if s.boss_state == "stagger":
            return
        if s.boss_kind in ("quake", "lunge") and s.boss_state in ("wind", "release", "attack"):
            self.boss_angle = math.atan2(s.ay, s.ax)  # faces the target, which follows the player until the release
            return
        if s.boss_kind == "slam" and s.boss_state in ("release", "attack"):
            return
        target = math.atan2(s.py - s.by, s.px - s.bx)
        diff = (target - self.boss_angle + math.pi) % (2 * math.pi) - math.pi
        max_turn = 0.09 * steps
        self.boss_angle += max(-max_turn, min(max_turn, diff))

    def draw_torches(self, s):
        """Flickering candle inside each brass lantern."""
        for i, (x, y) in enumerate(art.TORCHES):
            flicker = math.sin(s.frame * 0.31 + i * 1.9) + math.sin(s.frame * 0.53 + i) * 0.5
            fill_circle(self.world, x, y, 6.5 + flicker, (*art.EMBER, 230))
            fill_circle(self.world, x, y, 3.5 + flicker * 0.5, (255, 238, 190, 255))

    def danger_shape(self, s, scale, r_slam=None):
        """Outline of the hitbox of a slam or a lunge (scale 1), drawn where the hit will be (quake: draw_quake).
        It uses the same helpers as game.in_hitbox, so the drawing is the hitbox. Smaller scales show progress."""
        if s.boss_kind == "slam":
            r = (r_slam or g.SLAM_RADIUS) * scale
            return [(s.tx + math.cos(i * math.pi / 24) * r, s.ty + math.sin(i * math.pi / 24) * r) for i in range(48)]
        x, y = g.release_start(s)
        reach = math.hypot(s.tx - x, s.ty - y) + g.LUNGE_OVERSHOOT
        far = -g.LUNGE_BACK + (reach + g.LUNGE_BACK) * scale
        r = g.LUNGE_HIT_RADIUS
        corners = [(-g.LUNGE_BACK, r), (far, r), (far, -r), (-g.LUNGE_BACK, -r)]
        return [local(x, y, s.ax, s.ay, cx, cy) for cx, cy in corners]

    def draw_quake(self, s, color, alpha, progress):
        """The burst around him and the cracks: everything painted is hit, the bare ground between them is safe.
        Lava runs along the cracks and reaches the end on the hit (progress 1)."""
        layer = self.quake_layer
        layer.fill((0, 0, 0, 0))
        center = round(s.bx), round(s.by)
        cracks = s.cracks if s.boss_state != "wind" else ()
        for angle in cracks:
            pygame.draw.polygon(layer, (*color, alpha), crack_shape(s, angle))
        pygame.draw.circle(layer, (*color, alpha), center, g.QUAKE_CORE)
        self.world.blit(layer, (0, 0))
        for angle in cracks:
            line = crack_line(s, angle, CRACK_REACH)
            pygame.draw.lines(self.world, (40, 12, 8), False, line, 7)
            lava = crack_line(s, angle, 60 + (CRACK_REACH - 60) * progress)
            pygame.draw.lines(self.world, art.EMBER_HOT if s.boss_state == "attack" else art.EMBER, False, lava, 4)
        circle = [local(s.bx, s.by, math.cos(k * math.pi / 24), math.sin(k * math.pi / 24), g.QUAKE_CORE, 0) for k in range(48)]
        dashed(self.world, circle, color, 3, s.frame * 0.8)

    def draw_telegraph(self, s):
        """Tell: thin crawling orange dashes, the shape follows the player (nothing to dodge yet).
        Release: red. A slam is locked and its fill reaches the edge on the hit; a lunge still follows the player (red
        dashes); a quake shows its cracks, the ground between them is safe. Bright red: the hitbox is active right now."""
        if s.result:
            return
        world = self.world
        if s.boss_state == "attack" and not s.boss_hit_done:
            if s.boss_kind == "quake":
                self.draw_quake(s, art.DANGER, 150, 1.0)
            elif s.boss_kind == "slam":
                fill_poly(world, self.danger_shape(s, 1.0), (*art.DANGER, 150))
            return
        if s.boss_state not in ("wind", "release"):
            return
        progress = boss_progress(s)
        if s.boss_kind == "quake":
            if s.boss_state == "wind":  # only the burst around him is known: the cracks come with the release
                self.draw_quake(s, art.TRACKING, 40, 0)
            else:
                self.draw_quake(s, art.DANGER, 75, progress)
            return
        outline = self.danger_shape(s, 1.0)
        if s.boss_state == "wind":
            fill_poly(world, outline, (*art.TRACKING, 22))
            if progress > 0.05:
                fill_poly(world, self.danger_shape(s, smooth(progress)), (*art.TRACKING, 30))  # the tell filling up
            dashed(world, outline, art.TRACKING, 3, s.frame * 0.8)
            if s.boss_kind == "slam":  # the sfenj ring: a hole in the middle
                dashed(world, self.danger_shape(s, 1.0, 34), art.TRACKING, 2, -s.frame * 0.8, dash=10)
        else:
            fill_poly(world, outline, (*art.DANGER, 45))
            if progress > 0.05:
                fill_poly(world, self.danger_shape(s, progress), (*art.DANGER, 70))
            if s.boss_kind == "lunge":
                dashed(world, outline, art.DANGER, 5, s.frame * 3)
            else:
                edge = art.DANGER
                if s.boss_timer_total - s.boss_timer < 4:
                    edge = (255, 245, 235)  # it just locked
                pygame.draw.lines(world, edge, True, outline, 5)
                pygame.draw.lines(world, edge, True, self.danger_shape(s, 1.0, 34), 3)

        if s.boss_kind == "lunge":
            color = art.TRACKING if s.boss_state == "wind" else art.DANGER
            x0, y0 = g.release_start(s)
            reach = math.hypot(s.tx - x0, s.ty - y0) + g.LUNGE_OVERSHOOT
            offset = (s.frame * 3) % 46
            for k in range(int(reach // 46)):
                x = 56 + k * 46 + offset
                if x > reach - 20:
                    continue
                chevron = [(x, -20), (x + 15, 0), (x, 20), (x - 8, 20), (x + 7, 0), (x - 8, -20)]
                fill_poly(world, [local(x0, y0, s.ax, s.ay, cx, cy) for cx, cy in chevron], (*color, 170))

    def draw_boss(self, s):
        if s.result == "victory":
            return None
        world = self.world
        progress = boss_progress(s)
        fx = math.cos(self.boss_angle)
        fy = math.sin(self.boss_angle)

        scale = 1 + 0.015 * math.sin(s.frame * 0.08)
        lean = 0.0
        hammer_angle = 0.6  # radians, positive = towards the boss's right side
        hammer_scale = 1.0
        hammer_behind = False
        if s.boss_state in ("wind", "release"):
            e = smooth(progress)
            if s.boss_state == "release":
                e = 1.0  # fully wound up and committed
            if s.boss_kind == "slam":  # lift the hammer high (bigger = closer to the camera)
                hammer_angle = 0.6 + 2.3 * e
                hammer_scale = 1 + 0.45 * e
                scale += 0.06 * e
            if s.boss_kind == "quake":  # wind up to the right, before smashing the ground
                hammer_angle = 0.6 + 1.5 * e
                hammer_scale = 1 + 0.3 * e
                lean = -5 * e
            if s.boss_kind == "lunge":  # lean back, hammer dragged behind
                hammer_angle = 2.7
                hammer_behind = True
                lean = -9 * e
        if s.boss_state == "attack":
            t = boss_progress(s)
            if s.boss_kind == "slam":
                hammer_angle = 0.05
                hammer_scale = 1.25 - 0.2 * min(1.0, t * 4)
                scale = 0.95 + 0.05 * min(1.0, t * 3)
            if s.boss_kind == "quake":
                hammer_angle = 0.05
                hammer_scale = 1.3 - 0.25 * min(1.0, t * 4)
                lean = 8
            if s.boss_kind == "lunge":
                hammer_angle = 2.9
                hammer_behind = True
                lean = 8

        cx = s.bx + fx * lean
        cy = s.by + fy * lean
        if s.boss_state == "release" and s.boss_kind == "slam" and g.slam_leaps(s):
            lift = math.sin(math.pi * progress)  # in the air: bigger and higher, his shadow stays on the ground
            scale *= 1 + 0.35 * lift
            cy -= 40 * lift
        body = art.BOSS
        if g.phase(s) == 2:
            body = art.BOSS_PHASE2
        hammer = art.HAMMER
        if s.boss_hurt > 0:
            body = tinted(body, (150, 150, 150))
            hammer = tinted(hammer, (150, 150, 150))
        elif s.boss_state == "wind":
            body = tinted(body, (int(80 * progress), int(28 * progress), 0))
        elif s.boss_state == "release":
            body = tinted(body, (110, 40, 0))
        elif s.boss_state == "stagger":  # stunned: pale blue, swaying
            body = tinted(body, (40, 70, 120))
            cx += math.sin(s.frame * 0.25) * 4

        hand_x, hand_y = local(cx, cy, fx, fy, art.BOSS_HAND[0] * scale, art.BOSS_HAND[1] * scale)
        weapon_angle = self.boss_angle + hammer_angle
        reach = art.WEAPON_HEAD * hammer_scale
        self.weapon_head = (hand_x + math.cos(weapon_angle) * reach, hand_y + math.sin(weapon_angle) * reach)
        if hammer_behind:
            blit_rotated(world, hammer, hand_x, hand_y, self.boss_angle + hammer_angle, hammer_scale)
        rotated = blit_rotated(world, body, cx, cy, self.boss_angle, scale)
        if not hammer_behind:
            blit_rotated(world, hammer, hand_x, hand_y, self.boss_angle + hammer_angle, hammer_scale)
        return rotated

    def draw_player(self, s):
        if s.result == "dead":
            return None
        if s.roll > 0 and art.SLIDE:
            img = art.KNIGHT_WALK[0]  # sliding on the oil: same pose, wobbling to keep balance
            t = g.ROLL_FRAMES - s.roll
            angle = math.atan2(s.ry, s.rx) + 0.45 * math.sin(t * 0.8) * (s.roll / g.ROLL_FRAMES)
        elif s.roll > 0:
            img = art.KNIGHT_BALL[(g.ROLL_FRAMES - s.roll) // 3 % 3]
            angle = math.atan2(s.ry, s.rx)
        else:
            img = art.KNIGHT_WALK[0]
            if self.moving:
                img = art.KNIGHT_WALK[int(self.walk / 11) % 4]
            angle = math.atan2(s.fy, s.fx)
            if s.attack > 0:
                t = min(1.0, (g.ATTACK_FRAMES - s.attack) / (g.ATTACK_HIT_FRAME + 3))
                angle += 2 * math.pi * ease_out(t)
        if s.hurt > 0:
            img = tinted(img, (170, 30, 30))
        elif g.invincible(s) and art.SLIDE:
            img = tinted(img, (90, 76, 10))  # oily golden shine during the i-frames
        elif g.invincible(s):
            img = tinted(img, (110, 110, 120))
        return blit_rotated(self.world, img, s.px, s.py, angle)

    def draw_effects(self, s):
        world = self.world
        if s.result:
            return

        if s.boss_state == "stagger":  # stunned: a gold ring drains with the time left, three sfenj circle his head
            left = max(0, s.boss_timer) / s.boss_timer_total
            if left > 0.05:
                points = [(s.bx + math.cos(-math.pi / 2 + 2 * math.pi * left * i / 32) * 62,
                           s.by + math.sin(-math.pi / 2 + 2 * math.pi * left * i / 32) * 62) for i in range(33)]
                pygame.draw.lines(world, art.GOLD, False, points, 5)
            for i in range(3):
                angle = s.frame * 0.12 + i * 2 * math.pi / 3
                x = s.bx + math.cos(angle) * 30
                y = s.by - 20 + math.sin(angle) * 12
                if art.SFENJ is not None:
                    blit_rotated(world, art.SFENJ, x, y, angle, 1.3)
                else:
                    ring(world, x, y, 8, 3, art.GOLD)

        if s.drink > 0:  # the jug is up: a green ring fills until the heal lands
            done = 1 - s.drink / g.DRINK_FRAMES
            ring(world, s.px, s.py, 30, 3, (60, 70, 60, 160))
            points = [(s.px + math.cos(-math.pi / 2 + 2 * math.pi * done * i / 24) * 30,
                       s.py + math.sin(-math.pi / 2 + 2 * math.pi * done * i / 24) * 30) for i in range(25)]
            pygame.draw.lines(world, (130, 255, 150), False, points, 4)
            world.blit(art.FLASK_FULL, art.FLASK_FULL.get_rect(center=(round(s.px), round(s.py) - 34)))

        # player spin slash: a wave that grows to the attack range, then a ring at the hit
        if s.attack > 0:
            elapsed = g.ATTACK_FRAMES - s.attack
            if elapsed < g.ATTACK_HIT_FRAME:
                t = (elapsed + 1) / g.ATTACK_HIT_FRAME
                radius = 30 + (g.ATTACK_RANGE - 30) * t
                end = math.atan2(s.fy, s.fx) + 2 * math.pi * ease_out(t)
                band = arc_band(s.px, s.py, end - 2.0, end, radius, radius - 18, taper=True)
                fill_poly(world, band, (235, 245, 255, 220))
            else:
                fade = s.attack / (g.ATTACK_FRAMES - g.ATTACK_HIT_FRAME)
                fill_circle(world, s.px, s.py, g.ATTACK_RANGE, (255, 248, 225, int(40 * fade)))
                ring(world, s.px, s.py, g.ATTACK_RANGE, 3, (255, 248, 225, int(235 * fade)))

        if self.glint > 0 and s.boss_state == "release":  # the release glint on the weapon
            t = self.glint / 10
            x, y = self.weapon_head
            star4(world, x, y, 8 + 22 * t, (255, 255, 255, int(255 * min(1.0, t * 2))))

        if s.boss_state == "release" and s.boss_kind == "slam" and not g.slam_leaps(s):  # the thrown hot sfenj
            t = boss_progress(s)
            x = s.sx + (s.tx - s.sx) * t
            y = s.sy + (s.ty - s.sy) * t
            height = 140 * math.sin(math.pi * t)
            fill_circle(world, x, y, 11 - 4 * math.sin(math.pi * t), (0, 0, 0, 100))  # its shadow on the ground
            if art.SFENJ is not None:
                blit_rotated(world, art.SFENJ, x, y - height, s.frame * 0.5, 2.5)
            else:
                ring(world, x, y - height, 18, 6, art.EMBER)

        if s.boss_state == "attack":
            t = boss_progress(s)
            fade = 1 - t
            if s.boss_kind == "slam":
                radius = g.SLAM_RADIUS * (0.7 + 0.45 * ease_out(t))
                ring(world, s.tx, s.ty, radius, 7, (255, 210, 140, int(240 * fade)))
                ring(world, s.tx, s.ty, radius * 0.75, 3, (255, 150, 80, int(160 * fade)))
            if s.boss_kind == "quake":
                radius = g.QUAKE_CORE * (0.7 + 0.45 * ease_out(t))
                ring(world, s.bx, s.by, radius, 8, (255, 225, 190, int(230 * fade)))
                ring(world, s.bx, s.by, radius * 0.8, 3, (255, 150, 80, int(160 * fade)))

    def draw_lights(self, s):
        world = self.world
        for i, (x, y) in enumerate(art.TORCHES):
            flicker = math.sin(s.frame * 0.31 + i * 1.9)
            add_light(world, x, y - 10, 70 + flicker * 5, (95, 52, 16))
        if s.result != "victory":
            fx = math.cos(self.boss_angle)
            fy = math.sin(self.boss_angle)
            eye_x, eye_y = local(s.bx, s.by, fx, fy, 32, 0)
            eye_color = (70, 54, 14)
            if g.phase(s) == 2:
                eye_color = (110, 46, 10)
            add_light(world, eye_x, eye_y, 26, eye_color)
            if s.boss_state == "wind":
                p = boss_progress(s)
                add_light(world, s.bx, s.by, 60 + 70 * p, (int(110 * p), int(40 * p), 0))
            if s.boss_state == "release":
                add_light(world, s.bx, s.by, 140, (140, 30, 10))
                if self.glint > 0:
                    x, y = self.weapon_head
                    add_light(world, x, y, 50, (int(12 * self.glint), int(12 * self.glint), int(12 * self.glint)))
            if g.phase(s) == 2:
                pulse = 0.8 + 0.2 * math.sin(s.frame * 0.12)
                add_light(world, s.bx, s.by, 110, (int(70 * pulse), int(24 * pulse), 4))
            if s.boss_state == "attack" and s.boss_kind == "slam" and not s.result:
                fade = 1 - boss_progress(s)
                add_light(world, s.tx, s.ty, 210, (int(170 * fade), int(90 * fade), int(30 * fade)))
        if self.heal_glow > 0.03:
            v = self.heal_glow
            add_light(world, s.px, s.py, 80, (int(60 * v), int(120 * v), int(60 * v)))
        if g.invincible(s):
            add_light(world, s.px, s.py, 40, (30, 40, 60))

    # ---------- HUD ----------
    def bar(self, surf, x, y, w, h, frac, lag_frac, color, light):
        pygame.draw.rect(surf, art.BAR_FRAME, (x - 3, y - 3, w + 6, h + 6), border_radius=4)
        pygame.draw.rect(surf, art.BAR_BG, (x - 2, y - 2, w + 4, h + 4), border_radius=3)
        if lag_frac > frac:
            pygame.draw.rect(surf, art.LAG, (x + int(w * frac), y, int(w * (lag_frac - frac)) + 1, h))
        if frac > 0:
            pygame.draw.rect(surf, color, (x, y, max(2, int(w * frac)), h))
            pygame.draw.rect(surf, light, (x, y, max(2, int(w * frac)), max(1, h // 3)))

    def draw_hud(self, s, screen):
        x = 30
        y = 28
        self.bar(screen, x, y, 300, 12, s.hp / g.PLAYER_HP, self.hp_lag / g.PLAYER_HP, art.HP_RED, art.HP_RED_LIGHT)
        color = art.STAMINA
        light = art.STAMINA_LIGHT
        if s.stamina < g.ATTACK_COST:
            color = art.STAMINA_LOW
            light = art.STAMINA_LOW
        self.bar(screen, x, y + 21, 230, 7, s.stamina / g.MAX_STAMINA, 0, color, light)
        for i in range(g.FLASKS):
            img = art.FLASK_EMPTY
            if i < s.flasks:
                img = art.FLASK_FULL
            screen.blit(img, (x - 4 + i * 24, y + 36))

        w = 640
        x = (g.W - w) // 2
        y = g.H - 34
        name = FONT_AR.render(ar(config.BOSS_NAME), True, art.TEXT)
        screen.blit(name, (x + w - name.get_width(), y - 44))  # Arabic: aligned to the right
        if self.damage_timer > 0:
            img = FONT_BOSS.render(f"-{self.money} {config.CURRENCY}", True, art.GOLD)
            img.set_alpha(min(255, self.damage_timer * 8))
            screen.blit(img, (x, y - 30))
        if self.announcement is not None:
            img, life, max_life = self.announcement
            img.set_alpha(int(255 * min(1.0, life / 20, (max_life - life + 1) / 10)))
            screen.blit(img, img.get_rect(center=(g.W // 2, 110)))
        color = art.HP_RED
        light = art.HP_RED_LIGHT
        if g.phase(s) == 2:
            color = art.PHASE2_RED
            light = art.EMBER_HOT
        self.bar(screen, x, y, w, 9, s.boss_hp / g.BOSS_HP, self.boss_lag / g.BOSS_HP, color, light)
        mx = x + w // 2
        my = y + 4
        pygame.draw.polygon(screen, art.GOLD, [(mx, my - 9), (mx + 5, my), (mx, my + 9), (mx - 5, my)])
        # time since the last hit on him: when this bar is full, the player burns
        calm = min(1.0, s.calm / g.BURN_AFTER)
        if calm > 0.35:
            color = art.EMBER_HOT if calm == 1 and s.frame % 16 < 8 else art.EMBER
            self.bar(screen, mx - 80, y - 18, 160, 5, calm, 0, color, color)

    def draw_banner(self, s, screen):
        t = min(1.0, self.end_time / 70)
        e = smooth(t)
        band = pygame.Surface((g.W, 150), pygame.SRCALPHA)
        band.fill((8, 6, 12, int(200 * e)))
        screen.blit(band, (0, g.H // 2 - 75))
        title = config.VICTORY
        color = art.GOLD
        if s.result == "dead":
            title = config.DEATH
            color = (196, 30, 38)
        if s.result == "victory":
            add_light(screen, g.W // 2, g.H // 2, 300, (int(60 * e), int(42 * e), int(12 * e)))
        text_img = FONT_AR_TITLE.render(ar(title), True, color)
        fit = min(1.0, (g.W - 80) / text_img.get_width())  # long sentences are shrunk to fit
        img = pygame.transform.rotozoom(text_img, 0, fit * (0.9 + 0.1 * e))
        img.set_alpha(int(255 * e))
        screen.blit(img, img.get_rect(center=(g.W // 2, g.H // 2)))
        half = int(270 * e)
        pygame.draw.line(screen, color, (g.W // 2 - half, g.H // 2 - 62), (g.W // 2 + half, g.H // 2 - 62), 2)
        pygame.draw.line(screen, color, (g.W // 2 - half, g.H // 2 + 62), (g.W // 2 + half, g.H // 2 + 62), 2)

    def draw_debug(self, s, screen):
        """Internal state in the top-right corner (toggle with Tab in play.py)."""
        dist = math.hypot(s.px - s.bx, s.py - s.by)
        lines = [
            f"frame   {s.frame}  ({s.frame / g.FPS:.1f} s)",
            f"boss    {s.boss_state} / {s.boss_kind}",
            f"timer   {max(0, s.boss_timer)} / {s.boss_timer_total}",
            f"phase   {g.phase(s)}   level {s.level}",
            f"calm    {s.calm} / {g.BURN_AFTER}",
            f"dist    {dist:.0f}",
            f"roll    {s.roll}   attack {s.attack}",
            f"iframes {g.invincible(s)}",
            f"stamina {s.stamina:.0f}",
            f"drink   {s.drink}   queued roll {s.roll_queued}",
        ]
        x = g.W - 250
        panel = pygame.Surface((236, len(lines) * 18 + 12), pygame.SRCALPHA)
        panel.fill((8, 6, 12, 200))
        screen.blit(panel, (x - 10, 16))
        for i, line in enumerate(lines):
            screen.blit(FONT_SMALL.render(line, True, art.TEXT), (x, 22 + i * 18))
