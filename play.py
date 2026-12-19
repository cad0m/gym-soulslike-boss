"""Play the boss fight yourself: python play.py [seed]

Keyboard: WASD move, Shift roll, K attack, L heal, R restart, Tab debug info, Esc quit.
DualSense: left stick, Circle roll, Square / R1 attack, Triangle heal, Cross restart.
"""

import sys

import render
import pygame

import game as g


def main():
    seed = None
    if len(sys.argv) > 1:
        seed = int(sys.argv[1])

    pygame.init()
    screen = pygame.display.set_mode((g.W, g.H))
    pygame.display.set_caption("Boss Fight")
    clock = pygame.time.Clock()
    pad = None
    if pygame.joystick.get_count() > 0:
        pad = pygame.joystick.Joystick(0)

    s = g.new_game(seed)
    renderer = render.Renderer()
    debug = False
    roll = attack = heal = False
    while True:
        restart = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return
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
            s = g.new_game(seed)
            renderer.reset()
            roll = attack = heal = False
        if renderer.freeze > 0:
            renderer.freeze -= 1  # hit-stop: the game pauses for a few frames on big hits
        else:
            g.update(s, move_x, move_y, roll, attack, heal)
            roll = attack = heal = False

        renderer.draw(s, screen)
        if debug:
            renderer.draw_debug(s, screen)
        if s.result and renderer.end_time > 60:
            render.text(screen, "press R to retry", render.FONT_UI, render.art.TEXT_DIM, (g.W // 2, g.H // 2 + 100))
        pygame.display.flip()
        clock.tick(g.FPS)


if __name__ == "__main__":
    main()
