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

LUNGE_LENGTH = g.LUNGE_SPEED * g.BOSS_ATTACK_FRAMES * g.DT  # how far a lunge travels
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
    if s.boss_timer_total <= 0:
        return 1.0
    return 1 - max(0, s.boss_timer) / s.boss_timer_total  # stays at 1 while the boss holds a delayed attack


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


def text(surf, msg, font, color, center):
    img = font.render(msg, True, color)
    surf.blit(img, img.get_rect(center=center))


class Renderer:
    def __init__(self):
        self.world = pygame.Surface((g.W, g.H))
        self.flash_layer = pygame.Surface((g.W, g.H))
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

        if s.hp < p.hp:
            self.hp_lag_wait = 35
            self.burst(s.px, s.py, 26, 340, 28, 4, [art.HP_RED, art.HP_RED_LIGHT, (255, 210, 210)])
            self.shake = max(self.shake, 11)
            self.freeze = max(self.freeze, 6)
            self.red = 1.0

        if s.flasks < p.flasks:
            self.burst(s.px, s.py, 30, 110, 50, 4, [(150, 255, 170), (255, 232, 150), WHITE], buoyancy=-260)
            self.heal_glow = 1.0

        if s.roll > 0 and p.roll == 0:
            back = math.atan2(-s.ry, -s.rx)
            if art.SLIDE:  # splash of olive oil where the slide starts
                self.oil.append([s.px, s.py, 24, 300, 300])
                self.burst(s.px, s.py, 18, 260, 26, 5, [art.OIL, art.OIL_LIGHT, art.OIL_DARK])
            else:
                self.burst(s.px - s.rx * 10, s.py - s.ry * 10, 10, 160, 22, 6, DUST, direction=back, spread=0.9)

        if p.boss_state == "wind" and s.boss_state == "attack":
            if s.boss_kind == "slam":
                self.callout(config.SLAM, s.bx, s.by - 80, WHITE, FONT_AR_TITLE, 45)
                self.burst(s.bx, s.by, 46, 520, 34, 7, DUST)
                self.burst(s.bx, s.by, 20, 380, 40, 4, [art.EMBER, art.EMBER_HOT], buoyancy=-120)
                self.decals.append([s.bx, s.by, 78, 240, 240])
                self.shake = max(self.shake, 15)
                self.flash = max(self.flash, 0.35)
            if s.boss_kind == "sweep":
                aim = math.atan2(s.ay, s.ax)
                self.burst(
                    s.bx + s.ax * 90,
                    s.by + s.ay * 90,
                    30,
                    420,
                    26,
                    5,
                    [WHITE, art.EMBER_HOT] + DUST,
                    direction=aim,
                    spread=1.1,
                )
                self.shake = max(self.shake, 8)
            if s.boss_kind == "lunge":
                back = math.atan2(-s.ay, -s.ax)
                self.burst(s.bx, s.by, 18, 300, 26, 7, DUST, direction=back, spread=0.7)
                self.shake = max(self.shake, 5)

        if p.boss_state == "idle" and s.boss_state == "wind" and s.boss_kind == "sweep":
            self.callout(config.SWEEP, s.bx, s.by - 80, (255, 220, 200))
        if s.boss_state == "wind" and s.boss_kind == "lunge" and p.boss_timer >= g.LUNGE_LOCK > s.boss_timer:
            self.callout(config.LUNGE_LOCK, s.bx, s.by - 80, (255, 120, 110))
        if p.boss_state == "attack" and s.boss_state == "idle" and not s.result:
            if s.boss_timer_total == g.COMBO_GAP:
                self.callout(config.COMBO, s.bx, s.by - 80, (255, 90, 60))
            else:
                self.callout(config.RECOVER, s.bx + 40, s.by - 60, (190, 220, 255), FONT_AR_SMALL, 50)
                self.burst(s.bx + 30, s.by - 40, 1, 20, 40, 5, [(150, 200, 255)], buoyancy=200)  # sweat drop

        if g.phase(p) == 1 and g.phase(s) == 2 and not s.result:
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
        for x, y in art.TORCHES:
            if self.rng.random() < 0.06:
                self.burst(x, y, 1, 30, 50, 2.5, [art.EMBER_HOT, art.EMBER], buoyancy=-200)
        if s.boss_state == "attack" and s.boss_kind == "lunge":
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
            if s.boss_state == "attack" and s.boss_kind == "lunge" and boss_img is not None:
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
        if s.boss_kind in ("sweep", "lunge") and s.boss_state == "attack":
            self.boss_angle = math.atan2(s.ay, s.ax)
            return
        if s.boss_kind == "sweep" and s.boss_state == "wind":
            self.boss_angle = math.atan2(s.ay, s.ax)
            return
        if s.boss_kind == "slam" and s.boss_state == "attack":
            return
        target = math.atan2(s.py - s.by, s.px - s.bx)
        if s.boss_kind == "lunge" and s.boss_state == "wind":
            target = math.atan2(s.ty - s.by, s.tx - s.bx)
        diff = (target - self.boss_angle + math.pi) % (2 * math.pi) - math.pi
        max_turn = 0.09 * steps
        self.boss_angle += max(-max_turn, min(max_turn, diff))

    def draw_torches(self, s):
        """Flickering candle inside each brass lantern."""
        for i, (x, y) in enumerate(art.TORCHES):
            flicker = math.sin(s.frame * 0.31 + i * 1.9) + math.sin(s.frame * 0.53 + i) * 0.5
            fill_circle(self.world, x, y, 6.5 + flicker, (*art.EMBER, 230))
            fill_circle(self.world, x, y, 3.5 + flicker * 0.5, (255, 238, 190, 255))

    def draw_telegraph(self, s):
        world = self.world
        progress = boss_progress(s)
        if s.boss_state != "wind" or s.result:
            return
        danger = art.DANGER
        edge = (*art.DANGER, 235)
        if s.boss_timer < 8 and s.frame % 4 < 2:
            edge = (255, 235, 225, 255)  # flashes white just before the hit

        if s.boss_kind == "slam":
            fill_circle(world, s.bx, s.by, g.SLAM_RADIUS, (*danger, 34))
            fill_circle(world, s.bx, s.by, g.SLAM_RADIUS * smooth(progress), (*danger, 60))
            ring(world, s.bx, s.by, g.SLAM_RADIUS, 3, edge)

        if s.boss_kind == "sweep":
            aim = math.atan2(s.ay, s.ax)
            half = g.SWEEP_HALF_ANGLE
            cone = arc_band(s.bx, s.by, aim - half, aim + half, g.SWEEP_RANGE, 0)
            fill_poly(world, cone, (*danger, 34))
            inner = arc_band(s.bx, s.by, aim - half, aim + half, g.SWEEP_RANGE * smooth(progress), 0)
            if progress > 0.05:
                fill_poly(world, inner, (*danger, 60))
            gfx.aapolygon(world, cone, edge)
            pygame.draw.lines(world, edge[:3], True, cone, 2)

        if s.boss_kind == "lunge":
            fx, fy = g.unit(s.tx - s.bx, s.ty - s.by)
            r = g.LUNGE_HIT_RADIUS
            color = art.TRACKING
            alpha = 40
            if s.boss_timer < g.LUNGE_LOCK:
                color = danger
                alpha = 70
            corridor = [local(s.bx, s.by, fx, fy, 0, r), local(s.bx, s.by, fx, fy, 0, -r)]
            for i in range(13):  # rounded end
                angle = -math.pi / 2 + math.pi * i / 12
                corridor.append(local(s.bx, s.by, fx, fy, LUNGE_LENGTH + math.cos(angle) * r, math.sin(angle) * r))
            fill_poly(world, corridor, (*color, alpha))
            line_color = edge
            if s.boss_timer >= g.LUNGE_LOCK:
                line_color = (*color, 235)
            for side in (-1, 1):
                start = local(s.bx, s.by, fx, fy, 0, r * side)
                end = local(s.bx, s.by, fx, fy, LUNGE_LENGTH, r * side)
                pygame.draw.line(world, line_color[:3], start, end, 3)
            offset = (s.frame * 3) % 46
            for k in range(4):
                x = 56 + k * 46 + offset
                if x > LUNGE_LENGTH - 10:
                    continue
                chevron = [(x, -20), (x + 15, 0), (x, 20), (x - 8, 20), (x + 7, 0), (x - 8, -20)]
                points = []
                for cx, cy in chevron:
                    points.append(local(s.bx, s.by, fx, fy, cx, cy))
                fill_poly(world, points, (*color, 170))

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
        if s.boss_state == "wind":
            e = smooth(progress)
            if s.boss_kind == "slam":  # lift the hammer high (bigger = closer to the camera)
                hammer_angle = 0.6 + 2.3 * e
                hammer_scale = 1 + 0.45 * e
                scale += 0.06 * e
            if s.boss_kind == "sweep":  # wind up to the right
                hammer_angle = 0.6 + 1.5 * e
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
            if s.boss_kind == "sweep":
                hammer_angle = 2.1 - 4.2 * ease_out(min(1.0, t * 1.8))
                lean = 6
            if s.boss_kind == "lunge":
                hammer_angle = 2.9
                hammer_behind = True
                lean = 8

        cx = s.bx + fx * lean
        cy = s.by + fy * lean
        body = art.BOSS
        if g.phase(s) == 2:
            body = art.BOSS_PHASE2
        hammer = art.HAMMER
        if s.boss_hurt > 0:
            body = tinted(body, (150, 150, 150))
            hammer = tinted(hammer, (150, 150, 150))
        elif s.boss_state == "wind":
            body = tinted(body, (int(80 * progress), int(28 * progress), 0))

        hand_x, hand_y = local(cx, cy, fx, fy, art.BOSS_HAND[0] * scale, art.BOSS_HAND[1] * scale)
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

        if s.boss_state == "attack":
            t = boss_progress(s)
            fade = 1 - t
            if s.boss_kind == "slam":
                radius = g.SLAM_RADIUS * (0.7 + 0.45 * ease_out(t))
                ring(world, s.bx, s.by, radius, 7, (255, 210, 140, int(240 * fade)))
                ring(world, s.bx, s.by, radius * 0.75, 3, (255, 150, 80, int(160 * fade)))
            if s.boss_kind == "sweep":
                aim = math.atan2(s.ay, s.ax)
                swing = ease_out(min(1.0, t * 1.8))
                start = aim + g.SWEEP_HALF_ANGLE
                end = start - 2 * g.SWEEP_HALF_ANGLE * swing
                if swing > 0.05:
                    band = arc_band(s.bx, s.by, start, end, g.SWEEP_RANGE, 50, taper=True)
                    fill_poly(world, band, (255, 225, 190, int(150 * fade)))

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
            if g.phase(s) == 2:
                pulse = 0.8 + 0.2 * math.sin(s.frame * 0.12)
                add_light(world, s.bx, s.by, 110, (int(70 * pulse), int(24 * pulse), 4))
            if s.boss_state == "attack" and s.boss_kind == "slam" and not s.result:
                fade = 1 - boss_progress(s)
                add_light(world, s.bx, s.by, 210, (int(170 * fade), int(90 * fade), int(30 * fade)))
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
            f"timer   {s.boss_timer} / {s.boss_timer_total}",
            f"phase   {g.phase(s)}",
            f"dist    {dist:.0f}",
            f"roll    {s.roll}   attack {s.attack}",
            f"iframes {g.invincible(s)}",
            f"stamina {s.stamina:.0f}",
        ]
        x = g.W - 250
        panel = pygame.Surface((236, len(lines) * 18 + 12), pygame.SRCALPHA)
        panel.fill((8, 6, 12, 200))
        screen.blit(panel, (x - 10, 16))
        for i, line in enumerate(lines):
            screen.blit(FONT_SMALL.render(line, True, art.TEXT), (x, 22 + i * 18))
