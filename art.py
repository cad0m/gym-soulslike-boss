"""Static art generated at import: palette, arena, character sprites, lights."""

import math
import os
import random

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

import game as g

SS = 4  # supersampling factor

# ---------- palette ----------
INK = (16, 14, 22)
DEEP = (14, 15, 22)
STONES = [(46, 49, 62), (50, 53, 67), (43, 46, 58), (53, 55, 70)]
MORTAR = (27, 28, 38)
ENGRAVE = (68, 72, 92)
WALL = (24, 24, 34)
WALL_TOP = (40, 41, 56)
BONE = (226, 214, 186)
BONE_DIM = (120, 112, 100)

STEEL = (214, 222, 236)
STEEL_DARK = (140, 150, 170)
ARMOR = (70, 128, 214)
ARMOR_LIGHT = (112, 166, 238)
ARMOR_DARK = (44, 84, 156)
CAPE = (36, 52, 104)
CAPE_LIGHT = (52, 72, 134)
PLUME = (226, 70, 78)
GOLD = (238, 192, 92)
LEATHER = (92, 62, 48)
WOOD = (150, 98, 58)

BOSS_BODY = (138, 32, 48)
BOSS_LIGHT = (172, 56, 64)
BOSS_DARK = (78, 18, 32)
IRON = (74, 76, 92)
IRON_LIGHT = (112, 116, 136)
HANDLE = (104, 70, 46)
EYE = (255, 222, 110)
EMBER = (255, 118, 42)
EMBER_HOT = (255, 196, 96)

DANGER = (255, 66, 58)
TRACKING = (255, 150, 60)
TEXT = (236, 228, 212)
TEXT_DIM = (150, 144, 136)
HP_RED = (204, 44, 56)
HP_RED_LIGHT = (236, 84, 90)
PHASE2_RED = (232, 96, 36)
LAG = (244, 214, 150)
STAMINA = (84, 186, 112)
STAMINA_LIGHT = (130, 220, 150)
STAMINA_LOW = (80, 100, 88)
BAR_BG = (16, 15, 22)
BAR_FRAME = (96, 88, 74)
FLASK = (246, 168, 48)


class Pen:
    """Draws on a 4x surface using normal pixel units. (0, 0) is the center of the image."""

    def __init__(self, w, h=None):
        if h is None:
            h = w
        self.w = w
        self.h = h
        self.surf = pygame.Surface((w * SS, h * SS), pygame.SRCALPHA)

    def p(self, x, y):
        return ((x + self.w / 2) * SS, (y + self.h / 2) * SS)

    def poly(self, color, points, outline=INK, width=2.0):
        scaled = []
        for x, y in points:
            scaled.append(self.p(x, y))
        pygame.draw.polygon(self.surf, color, scaled)
        if outline:
            pygame.draw.polygon(self.surf, outline, scaled, round(width * SS))

    def circle(self, color, x, y, r, outline=INK, width=2.0):
        pygame.draw.circle(self.surf, color, self.p(x, y), r * SS)
        if outline:
            pygame.draw.circle(self.surf, outline, self.p(x, y), r * SS, round(width * SS))

    def ellipse(self, color, x, y, rx, ry, outline=INK, width=2.0):
        left, top = self.p(x - rx, y - ry)
        rect = pygame.Rect(left, top, 2 * rx * SS, 2 * ry * SS)
        pygame.draw.ellipse(self.surf, color, rect)
        if outline:
            pygame.draw.ellipse(self.surf, outline, rect, round(width * SS))

    def line(self, color, x1, y1, x2, y2, width=2.0):
        pygame.draw.line(self.surf, color, self.p(x1, y1), self.p(x2, y2), round(width * SS))

    def done(self):
        return pygame.transform.smoothscale(self.surf, (self.w, self.h))


def radial(size, power):
    """Square image, white in the middle fading to black at the edge, computed per pixel."""
    small = pygame.Surface((64, 64))
    for y in range(64):
        for x in range(64):
            d = math.hypot(x - 31.5, y - 31.5) / 32
            v = int(255 * max(0.0, 1 - d) ** power)
            small.set_at((x, y), (v, v, v))
    return pygame.transform.smoothscale(small, (size, size))


GLOW_BASE = radial(128, 2.0)
_glow_cache = {}


def glow(radius, color):
    """Soft round light, meant to be blitted with special_flags=pygame.BLEND_RGB_ADD."""
    radius = max(4, int(radius) // 4 * 4)
    key = (radius, color)
    if key not in _glow_cache:
        img = pygame.transform.smoothscale(GLOW_BASE, (radius * 2, radius * 2))
        img.fill(color, special_flags=pygame.BLEND_RGB_MULT)
        _glow_cache[key] = img
    return _glow_cache[key]


def soft_shadow(w, h, alpha):
    """Blurry dark ellipse for under the characters."""
    small = pygame.Surface((32, 32), pygame.SRCALPHA)
    for y in range(32):
        for x in range(32):
            d = math.hypot(x - 15.5, y - 15.5) / 16
            a = int(alpha * min(1.0, max(0.0, (1 - d) * 2.2)))
            small.set_at((x, y), (0, 0, 0, a))
    return pygame.transform.smoothscale(small, (w, h))


# ---------- characters ----------
def make_knight(step):
    """Top-down knight. step in -1..1 moves the feet for the walk cycle."""
    pen = Pen(104)
    pen.ellipse(LEATHER, 7 * step, -8, 6, 4)
    pen.ellipse(LEATHER, -7 * step, 8, 6, 4)
    pen.poly(CAPE, [(-2, -16), (-2, 16), (-21, 19), (-29, 8), (-28, -8), (-21, -19)])
    pen.poly(CAPE_LIGHT, [(-6, -9), (-6, 9), (-22, 11), (-25, 0), (-22, -11)], outline=None)
    pen.poly(STEEL, [(9, 13.5), (42, 14.5), (50, 17), (42, 19.5), (9, 20.5)])
    pen.line(STEEL_DARK, 13, 17, 40, 17, 1.5)
    pen.poly(GOLD, [(5, 9.5), (10, 9.5), (10, 24.5), (5, 24.5)])
    pen.circle(GOLD, 1, 17, 3)
    pen.ellipse(ARMOR, 0, 0, 12, 18)
    pen.ellipse(ARMOR_LIGHT, 3, -4, 6, 9, outline=None)
    pen.circle(ARMOR_DARK, -1, 14, 6.5)
    pen.circle(ARMOR_DARK, -1, -14, 6.5)
    pen.circle(LEATHER, 5, 17, 4.5)
    pen.ellipse(WOOD, 6, -19, 6.5, 12)
    pen.ellipse(GOLD, 6, -19, 3, 7, outline=None)
    pen.circle(STEEL, 1, 0, 10)
    pen.ellipse(PLUME, -3, 0, 10, 3.2, width=1.5)
    pen.line(INK, 8, -5.5, 8, 5.5, 2.5)
    return pen.done()


def make_knight_ball(offset):
    """The knight tucked into a roll. offset moves the cape stripe to animate the tumble."""
    pen = Pen(48)
    pen.circle(ARMOR, 0, 0, 15, outline=None)
    half = math.sqrt(15 * 15 - (abs(offset) + 4) ** 2)  # the stripe stays inside the ball
    pen.poly(CAPE, [(offset - 4, -half), (offset + 4, -half), (offset + 4, half), (offset - 4, half)], outline=None)
    pen.circle(ARMOR_LIGHT, 5, -6, 3.5, outline=None)
    pygame.draw.circle(pen.surf, INK, pen.p(0, 0), 15 * SS, 2 * SS)
    return pen.done()


def make_boss(phase2):
    """Top-down horned brute. The hammer is a separate sprite."""
    pen = Pen(136)
    for side in (-1, 1):
        pen.poly(BONE, [(-18, 38 * side), (2, 40 * side), (-15, 62 * side)])
    pen.ellipse(BOSS_BODY, -8, 0, 28, 42)
    pen.ellipse(BOSS_LIGHT, -14, 0, 15, 26)
    for x in (-26, -15, -4):
        pen.poly(BONE, [(x - 4, 0), (x + 1, -4), (x + 6, 0), (x + 1, 4)], width=1.5)
    if phase2:
        pen.line(EMBER, -30, -14, -20, -6, 3)
        pen.line(EMBER, -20, -6, -24, 6, 3)
        pen.line(EMBER, -24, 6, -12, 16, 3)
        pen.line(EMBER, 0, -28, -8, -20, 3)
        pen.line(EMBER, -2, 26, -12, 32, 3)
    for side in (-1, 1):
        pen.circle(IRON, -6, 33 * side, 15)
        pen.circle(IRON_LIGHT, -3, 30 * side, 5, outline=None)
    pen.circle(BOSS_DARK, 18, -30, 9)
    pen.circle(BOSS_DARK, 7, 35, 9)
    for side in (-1, 1):
        pen.poly(BONE, [(18, 8 * side), (28, 15 * side), (56, 33 * side), (41, 13 * side), (30, 4 * side)])
        pen.line(BONE_DIM, 32, 13 * side, 44, 22 * side, 1.5)
    pen.circle(IRON, 22, 0, 17)
    pen.circle(IRON_LIGHT, 18, -5, 5, outline=None)
    eye = EYE
    if phase2:
        eye = EMBER_HOT
    for side in (-1, 1):
        pen.line(eye, 30, 4 * side, 35, 10 * side, 3.5)
    return pen.done()


def make_hammer():
    """The hammer, drawn so the hand (pivot) is the center of the image."""
    pen = Pen(170)
    pen.poly(HANDLE, [(0, -3), (66, -3), (66, 3), (0, 3)])
    pen.poly(IRON, [(56, -21), (80, -21), (80, 21), (56, 21)])
    pen.poly(IRON_LIGHT, [(56, -4), (80, -4), (80, 4), (56, 4)], width=1.5)
    pen.poly(IRON_LIGHT, [(60, -17), (66, -17), (66, -9), (60, -9)], outline=None)
    return pen.done()


def make_flask(full):
    pen = Pen(22, 30)
    color = FLASK
    if not full:
        color = (64, 62, 74)
    pen.poly((92, 86, 104), [(-3, -13), (3, -13), (3, -6), (-3, -6)], width=1.5)
    pen.circle(color, 0, 4, 9, width=1.5)
    if full:
        pen.circle((255, 236, 180), -3, 1, 2.2, outline=None)
    return pen.done()


# ---------- arena: a Moroccan riad courtyard at night ----------
TORCHES = [(26, 140), (26, 400), (g.W - 26, 140), (g.W - 26, 400)]  # brass lanterns on the walls

GROUT = (34, 30, 30)
CREAM = (150, 138, 114)
TEAL = (30, 98, 104)
COBALT = (38, 58, 112)
TERRA = (150, 72, 50)
GREEN = (40, 96, 70)
NIGHT_BLUE = (26, 36, 70)
BRICKS = [(108, 56, 40), (120, 64, 44), (98, 50, 36)]
PLASTER = (118, 104, 86)
BRASS = (200, 152, 70)
LEAF = (34, 88, 56)
LEAF_LIGHT = (62, 128, 78)


def star(cx, cy, r, points, k, inner=0.765, turn=0.0):
    """Star polygon (8 points = the classic zellige khatam), scaled by k for supersampling."""
    result = []
    for i in range(points * 2):
        angle = i * math.pi / points + turn
        rr = r
        if i % 2 == 1:
            rr = r * inner
        result.append(((cx + math.cos(angle) * rr) * k, (cy + math.sin(angle) * rr) * k))
    return result


def make_background():
    """Zellige floor, a big rosette in the middle, brick gallery, plaster walls, lanterns and palms."""
    k = 2  # supersampling
    big = pygame.Surface((g.W * k, g.H * k))
    big.fill(GROUT)
    rng = random.Random(4)

    # zellige: a grid of 8-point stars, alternating teal and cobalt, with green diamonds between them
    t = 54
    for row in range(-1, g.H // t + 2):
        for col in range(-1, g.W // t + 2):
            x = col * t + 3
            y = row * t
            pygame.draw.rect(big, CREAM, ((x - t / 2 + 1) * k, (y - t / 2 + 1) * k, (t - 2) * k, (t - 2) * k))
            color = TEAL
            if (row + col) % 2 == 1:
                color = COBALT
            if rng.random() < 0.05:  # a few old, faded tiles
                color = (color[0] + 30, color[1] + 24, color[2] + 10)
            pygame.draw.polygon(big, color, star(x, y, t * 0.43, 8, k, turn=math.pi / 8))
            pygame.draw.polygon(big, GROUT, star(x, y, t * 0.43, 8, k, turn=math.pi / 8), k)
            pygame.draw.polygon(big, TERRA, star(x, y, t * 0.18, 8, k, turn=math.pi / 8))
            cx = (x + t / 2) * k
            cy = (y + t / 2) * k
            d = 7 * k
            pygame.draw.polygon(big, GREEN, [(cx, cy - d), (cx + d, cy), (cx, cy + d), (cx - d, cy)])

    # central rosette (the ring is where the phase 2 glow appears)
    cx = g.W // 2
    cy = g.H // 2
    pygame.draw.circle(big, GROUT, (cx * k, cy * k), 266 * k)
    pygame.draw.circle(big, TERRA, (cx * k, cy * k), 261 * k)
    pygame.draw.circle(big, GROUT, (cx * k, cy * k), 234 * k)
    pygame.draw.circle(big, NIGHT_BLUE, (cx * k, cy * k), 231 * k)
    for i in range(16):
        angle = i * math.pi / 8
        x = cx + math.cos(angle) * 247
        y = cy + math.sin(angle) * 247
        d = 7
        pygame.draw.polygon(
            big, CREAM, [(x * k, (y - d) * k), ((x + d) * k, y * k), (x * k, (y + d) * k), ((x - d) * k, y * k)]
        )
    pygame.draw.polygon(big, (96, 90, 82), star(cx, cy, 205, 16, k, inner=0.82))
    pygame.draw.polygon(big, GROUT, star(cx, cy, 205, 16, k, inner=0.82), k)
    for i in range(16):
        angle = i * math.pi / 8
        pygame.draw.line(
            big, GROUT, (cx * k, cy * k), ((cx + math.cos(angle) * 205) * k, (cy + math.sin(angle) * 205) * k), k
        )
    pygame.draw.polygon(big, (26, 78, 86), star(cx, cy, 150, 16, k, inner=0.8, turn=math.pi / 16))
    pygame.draw.polygon(big, GROUT, star(cx, cy, 150, 16, k, inner=0.8, turn=math.pi / 16), k)
    pygame.draw.polygon(big, COBALT, star(cx, cy, 104, 8, k))
    pygame.draw.polygon(big, GROUT, star(cx, cy, 104, 8, k), k)
    pygame.draw.polygon(big, TERRA, star(cx, cy, 58, 8, k, turn=math.pi / 8))
    pygame.draw.circle(big, CREAM, (cx * k, cy * k), 22 * k)
    pygame.draw.circle(big, TEAL, (cx * k, cy * k), 9 * k)

    # brick gallery around the courtyard, then the plaster wall
    strip = 34
    for y in range(0, g.H, 11):
        for x in range(-((y // 11) % 2) * 12, g.W, 24):
            if strip < x < g.W - strip - 24 and strip < y < g.H - strip - 11:
                continue
            pygame.draw.rect(big, rng.choice(BRICKS), ((x + 1) * k, (y + 1) * k, 22 * k, 9 * k))
    pygame.draw.rect(big, GROUT, (strip * k, strip * k, (g.W - 2 * strip) * k, (g.H - 2 * strip) * k), 2 * k)
    pygame.draw.rect(big, PLASTER, (0, 0, g.W * k, g.H * k), 10 * k)
    for x in range(0, g.W, 16):  # carved zigzag in the plaster
        pygame.draw.line(big, GROUT, (x * k, 3 * k), ((x + 8) * k, 7 * k), k)
        pygame.draw.line(big, GROUT, ((x + 8) * k, 7 * k), ((x + 16) * k, 3 * k), k)
        pygame.draw.line(big, GROUT, (x * k, (g.H - 3) * k), ((x + 8) * k, (g.H - 7) * k), k)
        pygame.draw.line(big, GROUT, ((x + 8) * k, (g.H - 7) * k), ((x + 16) * k, (g.H - 3) * k), k)
    pygame.draw.rect(big, INK, (10 * k, 10 * k, (g.W - 20) * k, (g.H - 20) * k), 2 * k)

    # potted palms in three corners (the top-left one would sit under the HUD)
    for px, py in [(g.W - 56, 56), (56, g.H - 56), (g.W - 56, g.H - 56)]:
        for i in range(11):
            angle = i * 2 * math.pi / 11 + rng.uniform(-0.15, 0.15)
            length = rng.uniform(50, 64)
            fx = math.cos(angle)
            fy = math.sin(angle)
            leaf = []
            for along, width in [(0, 2), (0.35, 10), (0.7, 7), (1.0, 0)]:
                leaf.append(((px + fx * length * along - fy * width) * k, (py + fy * length * along + fx * width) * k))
            for along, width in [(0.7, -7), (0.35, -10)]:
                leaf.append(((px + fx * length * along - fy * width) * k, (py + fy * length * along + fx * width) * k))
            color = LEAF
            if i % 2 == 0:
                color = LEAF_LIGHT
            pygame.draw.polygon(big, color, leaf)
            pygame.draw.polygon(big, INK, leaf, k)
            pygame.draw.line(big, INK, (px * k, py * k), ((px + fx * length) * k, (py + fy * length) * k), k)
        pygame.draw.circle(big, TERRA, (px * k, py * k), 20 * k)
        pygame.draw.circle(big, INK, (px * k, py * k), 20 * k, 2 * k)
        pygame.draw.circle(big, (52, 36, 28), (px * k, py * k), 14 * k)

    # brass lanterns
    for x, y in TORCHES:
        pygame.draw.polygon(big, BRASS, star(x, y, 14, 8, k, inner=0.92))
        pygame.draw.polygon(big, INK, star(x, y, 14, 8, k, inner=0.92), 2 * k)
        pygame.draw.circle(big, (60, 36, 16), (x * k, y * k), 8 * k)

    floor = pygame.transform.smoothscale(big, (g.W, g.H))

    # night lighting: darken, cool moonlight in the middle, warm lantern light with its star pattern
    floor.fill((120, 122, 140), special_flags=pygame.BLEND_RGB_MULT)
    light = glow(400, (22, 30, 52))
    floor.blit(light, (g.W // 2 - 400, g.H // 2 - 400), special_flags=pygame.BLEND_RGB_ADD)
    for x, y in TORCHES:
        light = glow(210, (90, 56, 18))
        floor.blit(light, (x - 210, y - 210), special_flags=pygame.BLEND_RGB_ADD)
        for i in range(14):  # light shining through the lantern's holes
            angle = i * 2 * math.pi / 14
            for r in (46, 80):
                dot = glow(8 + r // 20, (70, 46, 14))
                size = dot.get_width() // 2
                floor.blit(
                    dot,
                    (x + math.cos(angle) * r - size, y + math.sin(angle) * r - size),
                    special_flags=pygame.BLEND_RGB_ADD,
                )
    return floor


def make_runes_glow():
    """Ember glow of the rosette ring, faded in during phase 2."""
    surf = pygame.Surface((g.W, g.H), pygame.SRCALPHA)
    cx = g.W // 2
    cy = g.H // 2
    pygame.draw.circle(surf, (255, 200, 80, 170), (cx, cy), 262, 4)
    pygame.draw.circle(surf, (210, 30, 50, 150), (cx, cy), 233, 3)
    for i in range(16):
        angle = i * math.pi / 8
        x = cx + math.cos(angle) * 247
        y = cy + math.sin(angle) * 247
        pygame.draw.polygon(surf, (255, 214, 110, 220), [(x, y - 6), (x + 6, y), (x, y + 6), (x - 6, y)])
    big = pygame.transform.smoothscale(surf, (g.W // 4, g.H // 4))  # blur by down/up scaling
    blurred = pygame.transform.smoothscale(big, (g.W, g.H))
    blurred.blit(surf, (0, 0))
    return blurred


def make_vignette(color, power):
    """Transparent in the middle, color towards the edges."""
    small = pygame.Surface((48, 27), pygame.SRCALPHA)
    for y in range(27):
        for x in range(48):
            dx = (x - 23.5) / 24
            dy = (y - 13) / 13.5
            d = math.hypot(dx, dy) / math.sqrt(2)
            small.set_at((x, y), (*color, int(235 * d**power)))
    return pygame.transform.smoothscale(small, (g.W, g.H))


BACKGROUND = make_background()
RUNES_GLOW = make_runes_glow()
VIGNETTE = make_vignette((4, 2, 10), 2.2)
KNIGHT_WALK = [make_knight(0), make_knight(1), make_knight(0), make_knight(-1)]
KNIGHT_BALL = [make_knight_ball(-8), make_knight_ball(0), make_knight_ball(8)]


# ---------- custom sprites from assets/ (optional, the drawn knight is used if a file is missing) ----------
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
PLAYER_SCALE = 0.09  # assets are drawn ~13x bigger than the game size


def load_sprite(name, pivot=None, size=None):
    """Load assets/name, crop it around pivot (the point the game rotates around) and scale it down.
    pivot=None uses the middle of the visible pixels. size = final width in pixels (default: PLAYER_SCALE).
    The image must face right, seen from above, on a transparent background."""
    path = os.path.join(ASSETS, name)
    if not os.path.exists(path):
        return None
    img = pygame.image.load(path)
    rect = img.get_bounding_rect(min_alpha=100)  # ignore faint stray pixels
    if pivot is None:
        pivot = rect.center
    if pivot == "image center":
        pivot = (img.get_width() // 2, img.get_height() // 2)
    px, py = pivot
    half = max(px - rect.left, rect.right - px, py - rect.top, rect.bottom - py)
    canvas = pygame.Surface((2 * half, 2 * half), pygame.SRCALPHA)
    canvas.blit(img, (half - px, half - py))
    if size is None:
        size = round(2 * half * PLAYER_SCALE)
    return pygame.transform.smoothscale(canvas, (size, size))


custom_player = load_sprite("player.png", (567, 616))  # pivot = center of the head
SLIDE = custom_player is not None  # with the custom hero, the roll is a slide on spilled olive oil
if SLIDE:
    KNIGHT_WALK = [custom_player, custom_player, custom_player, custom_player]

OIL = (214, 178, 40)
OIL_LIGHT = (252, 228, 112)
OIL_DARK = (150, 118, 22)
BOSS = make_boss(False)
BOSS_PHASE2 = make_boss(True)
HAMMER = make_hammer()
WEAPON_HEAD = 68  # distance from the hand to the head of the weapon (where the release glint shines)

# optional custom boss: assets/boss.png (body, empty fists) and assets/boss_weapon.png (handle on the left)
BOSS_HAND = (7, 35)  # where the boss holds its weapon, in pixels (forward, right) from its center
custom_boss = load_sprite("boss.png", pivot=(600, 610), size=140)  # pivot = center of the head
if custom_boss is not None:
    BOSS = custom_boss
    BOSS_PHASE2 = custom_boss.copy()
    BOSS_PHASE2.fill((40, 12, 0), special_flags=pygame.BLEND_RGB_ADD)  # warmer, "hot coals" look
    scale = 140 / (2 * 494)  # 494 = farthest visible pixel from the pivot
    BOSS_HAND = (250 * scale, 320 * scale)  # his right fist in the image is at (850, 930)
custom_weapon = load_sprite("boss_weapon.png", pivot=(120, 648), size=180)  # pivot = where the hand grips
if custom_weapon is not None:
    HAMMER = custom_weapon
    WEAPON_HEAD = 72  # the skimmer's center is at x = 1030 in the image, the grip at 120
SFENJ = load_sprite("sfenj.png", size=16)  # hit particle (None = draw a ring)
FLASK_FULL = make_flask(True)
FLASK_EMPTY = make_flask(False)
SHADOW_BOSS = soft_shadow(116, 100, 120)
SHADOW_KNIGHT = soft_shadow(44, 40, 120)
