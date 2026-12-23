"""Play the boss fight yourself: python play.py [seed] [--level 1-3] [--gray]

Levels: 1 walking only (slam, quake), 2 all three attacks with fixed timing, 3 random timing (the full
fight, default).

--gray draws the game in grayscale, to check the telegraphs are readable without color.
Every fight is saved in playtests/: its seed and every input frame by frame (game.py is deterministic, so this replays
the fight exactly), plus one summary line in playtests/fights.csv. Without a seed, each fight gets a new random seed.
Keyboard: WASD move, Shift roll, K attack, L heal, R restart, Tab debug info, Esc quit.
DualSense: left stick, Circle roll, Square / R1 attack, Triangle heal, Cross restart.
"""

import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import render
import pygame

import game as g

LOG_DIR = Path(__file__).parent / "playtests"
GAME_HASH = hashlib.sha256(Path(g.__file__).read_bytes()).hexdigest()[:16]  # which rules the fight was played on


def save_fight(seed, inputs, s, how):
    """Save one fight: the seed and every input are enough to replay it exactly.
    how: why it ended if the game didn't end it ("restart" or "quit")."""
    if not inputs:
        return
    LOG_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    result = s.result or how
    name = f"{stamp}_seed{seed}_{result}.json"
    record = {"seed": seed, "level": s.level, "game_sha256": GAME_HASH, "result": result, "frames": s.frame, "player_hp": s.hp,
              "boss_hp": s.boss_hp, "jugs_left": s.flasks, "inputs": inputs}  # inputs: [move_x, move_y, roll, attack, heal]
    (LOG_DIR / name).write_text(json.dumps(record))
    summary = LOG_DIR / "fights.csv"
    new = not summary.exists()
    with summary.open("a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["time", "seed", "result", "seconds", "player_hp", "boss_hp", "jugs_used", "file"])
        writer.writerow([stamp, seed, result, round(s.frame / g.FPS, 1), s.hp, s.boss_hp, g.FLASKS - s.flasks, name])
    print(f"saved {name}: {result}, {s.frame / g.FPS:.1f} s, your HP {s.hp}, boss HP {s.boss_hp}")


def main():
    args = sys.argv[1:]
    gray = "--gray" in args
    level = g.FULL_FIGHT
    if "--level" in args:
        i = args.index("--level")
        level = int(args[i + 1])
        del args[i : i + 2]
    numbers = [a for a in args if a != "--gray"]
    seed = None
    if numbers:
        seed = int(numbers[0])

    pygame.init()
    screen = pygame.display.set_mode((g.W, g.H))
    pygame.display.set_caption("Boss Fight")
    clock = pygame.time.Clock()
    pad = None
    if pygame.joystick.get_count() > 0:
        pad = pygame.joystick.Joystick(0)

    fight_seed = seed if seed is not None else random.randrange(10**9)
    s = g.new_game(fight_seed, level)
    inputs = []
    saved = False
    renderer = render.Renderer()
    debug = False
    roll = attack = heal = False
    while True:
        restart = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                if not saved:
                    save_fight(fight_seed, inputs, s, "quit")
                return
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_LSHIFT, pygame.K_RSHIFT):
                    roll = True
                if event.key == pygame.K_k:
                    attack = True
                if event.key == pygame.K_l:
                    heal = True
                if event.key == pygame.K_r:
                    restart = True
                if event.key == pygame.K_TAB:
                    debug = not debug
            if event.type == pygame.JOYBUTTONDOWN:
                if event.button == 1:
                    roll = True
                if event.button in (2, 10):
                    attack = True
                if event.button == 3:
                    heal = True
                if event.button == 0:
                    restart = True

        keys = pygame.key.get_pressed()
        move_x = keys[pygame.K_d] - keys[pygame.K_a]
        move_y = keys[pygame.K_s] - keys[pygame.K_w]
        if pad is not None:
            stick_x = pad.get_axis(0)
            stick_y = pad.get_axis(1)
            if stick_x * stick_x + stick_y * stick_y > 0.25 * 0.25:
                move_x = stick_x
                move_y = stick_y

        if restart:
            if not saved:
                save_fight(fight_seed, inputs, s, "restart")
            fight_seed = seed if seed is not None else random.randrange(10**9)
            s = g.new_game(fight_seed, level)
            inputs = []
            saved = False
            renderer.reset()
            roll = attack = heal = False
        if renderer.freeze > 0:
            renderer.freeze -= 1  # hit-stop: the game pauses for a few frames on big hits
        else:
            if not s.result:
                inputs.append([move_x, move_y, int(roll), int(attack), int(heal)])
            g.update(s, move_x, move_y, roll, attack, heal)
            roll = attack = heal = False
            if s.result and not saved:
                save_fight(fight_seed, inputs, s, "")
                saved = True

        renderer.draw(s, screen)
        if debug:
            renderer.draw_debug(s, screen)
        if s.result and renderer.end_time > 60:
            render.text(screen, "press R to retry", render.FONT_UI, render.art.TEXT_DIM, (g.W // 2, g.H // 2 + 100))
        if gray:
            screen.blit(pygame.transform.grayscale(screen), (0, 0))
        pygame.display.flip()
        clock.tick(g.FPS)


if __name__ == "__main__":
    main()
