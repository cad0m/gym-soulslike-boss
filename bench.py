"""How fast does the game run? Logic only (what training uses) and drawing (what GIF recording uses)."""

import math
import random
import time

import game as g

SECONDS = 5

# 1000 random inputs (move most of the time, sometimes press a button), replayed in a loop
rng = random.Random(0)
inputs = []
for _ in range(1000):
    angle = rng.uniform(0, 2 * math.pi)
    speed = 0.0
    if rng.random() < 0.8:
        speed = 1.0
    roll = rng.random() < 0.05
    attack = rng.random() < 0.05
    heal = rng.random() < 0.01
    inputs.append((speed * math.cos(angle), speed * math.sin(angle), roll, attack, heal))

# ---- logic only, headless ----
s = g.new_game(0)
frames = 0
fights = 0
start = time.perf_counter()
while time.perf_counter() - start < SECONDS:
    for move_x, move_y, roll, attack, heal in inputs:
        g.update(s, move_x, move_y, roll, attack, heal)
        frames += 1
        if s.result:
            fights += 1
            s = g.new_game(fights)
elapsed = time.perf_counter() - start
fps = frames / elapsed
print(f"logic:   {fps:10,.0f} frames/s  = {fps / g.FPS:,.0f}x real time   ({fights} fights finished)")
print(f"         with 4 frames per agent step: about {fps / 4:,.0f} agent steps/s on one core")

# ---- drawing on an off-screen surface (no window) ----
import render
import pygame

surface = pygame.Surface((g.W, g.H))
renderer = render.Renderer()
s = g.new_game(0)
frames = 0
start = time.perf_counter()
while time.perf_counter() - start < 3:
    g.update(s, *inputs[frames % len(inputs)])
    renderer.draw(s, surface)
    frames += 1
    if s.result:
        s = g.new_game(frames)
print(f"drawing: {frames / (time.perf_counter() - start):10,.0f} frames/s")
