"""Gymnasium environment around game.py: 19 discrete actions, 29 observations in [-1, 1], 4 game frames per step."""

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import game as g

FRAME_SKIP = 4
MAX_SECONDS = 90
DIAGONAL = math.hypot(g.W, g.H)

# 8 directions, starting right and turning clockwise (screen y points down)
DIRECTIONS = []
for i in range(8):
    angle = i * math.pi / 4
    DIRECTIONS.append((round(math.cos(angle), 4), round(math.sin(angle), 4)))

# action table: (move_x, move_y, roll, attack, heal)
ACTIONS = [(0.0, 0.0, False, False, False)]  # 0: idle
for dx, dy in DIRECTIONS:
    ACTIONS.append((dx, dy, False, False, False))  # 1-8: move
for dx, dy in DIRECTIONS:
    ACTIONS.append((dx, dy, True, False, False))  # 9-16: roll in that direction
ACTIONS.append((0.0, 0.0, False, True, False))  # 17: attack
ACTIONS.append((0.0, 0.0, False, False, True))  # 18: heal

ACTION_NAMES = ["idle"]
for name in ["E", "SE", "S", "SW", "W", "NW", "N", "NE"]:
    ACTION_NAMES.append("move " + name)
for name in ["E", "SE", "S", "SW", "W", "NW", "N", "NE"]:
    ACTION_NAMES.append("roll " + name)
ACTION_NAMES.append("attack")
ACTION_NAMES.append("heal")

OBS_NAMES = [
    "player x",
    "player y",
    "boss x",
    "boss y",
    "boss dx",
    "boss dy",
    "distance",
    "player hp",
    "stamina",
    "flasks",
    "boss hp",
    "boss idle",
    "boss wind",
    "boss attack",
    "kind slam",
    "kind lunge",
    "kind sweep",
    "boss state left (fraction)",
    "boss state left (seconds)",
    "aim x",
    "aim y",
    "lunge target dx",
    "lunge target dy",
    "phase 2",
    "rolling (fraction left)",
    "invincible",
    "attacking (fraction left)",
    "facing x",
    "facing y",
]


class BossFightEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": g.FPS // FRAME_SKIP}

    # time_penalty: subtracted from the reward at every step
    def __init__(self, render_mode=None, time_penalty=0.001):
        self.render_mode = render_mode
        self.time_penalty = time_penalty
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(len(OBS_NAMES),), dtype=np.float32)
        self.max_steps = MAX_SECONDS * g.FPS // FRAME_SKIP
        self.s = None
        self.steps = 0
        self.renderer = None
        self.screen = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        game_seed = int(self.np_random.integers(0, 2**31 - 1))
        self.s = g.new_game(game_seed)
        self.steps = 0
        if self.renderer is not None:
            self.renderer.reset()
        if self.render_mode == "human":
            self.render()
        return self.observe(), self.info()

    def step(self, action):
        s = self.s
        move_x, move_y, roll, attack, heal = ACTIONS[int(action)]
        hp_before = s.hp
        boss_before = s.boss_hp

        for frame in range(FRAME_SKIP):
            if frame == 0:
                g.update(s, move_x, move_y, roll, attack, heal)
            else:
                g.update(s, move_x, move_y, False, False, False)
            if s.result:
                break
        self.steps += 1

        damage_dealt = boss_before - s.boss_hp
        damage_taken = hp_before - s.hp
        reward = (damage_dealt - damage_taken) / 100 - self.time_penalty
        if s.result == "victory":
            reward += 1.0
        if s.result == "dead":
            reward -= 1.0

        terminated = s.result != ""
        truncated = not terminated and self.steps >= self.max_steps
        if self.render_mode == "human":
            self.render()
        return self.observe(), reward, terminated, truncated, self.info()

    def observe(self):
        s = self.s
        dx = s.bx - s.px
        dy = s.by - s.py
        state = [0.0, 0.0, 0.0]
        state[["idle", "wind", "attack"].index(s.boss_state)] = 1.0
        kind = [0.0, 0.0, 0.0]
        kind[["slam", "lunge", "sweep"].index(s.boss_kind)] = 1.0
        left_fraction = 0.0
        left_seconds = 0.0
        if s.boss_timer_total > 0:
            left_fraction = max(0, s.boss_timer) / s.boss_timer_total
            left_seconds = min(1.0, max(0, s.boss_timer) / g.FPS)
        phase2 = 0.0
        if g.phase(s) == 2:
            phase2 = 1.0
        invincible = 0.0
        if g.invincible(s):
            invincible = 1.0

        obs = [
            s.px / g.W,
            s.py / g.H,
            s.bx / g.W,
            s.by / g.H,
            dx / g.W,
            dy / g.H,
            math.hypot(dx, dy) / DIAGONAL,
            s.hp / g.PLAYER_HP,
            s.stamina / g.MAX_STAMINA,
            s.flasks / g.FLASKS,
            s.boss_hp / g.BOSS_HP,
            state[0],
            state[1],
            state[2],
            kind[0],
            kind[1],
            kind[2],
            left_fraction,
            left_seconds,
            s.ax,
            s.ay,
            (s.tx - s.px) / g.W,
            (s.ty - s.py) / g.H,
            phase2,
            s.roll / g.ROLL_FRAMES,
            invincible,
            s.attack / g.ATTACK_FRAMES,
            s.fx,
            s.fy,
        ]
        return np.clip(np.array(obs, dtype=np.float32), -1.0, 1.0)

    def info(self):
        return {"result": self.s.result, "hp": self.s.hp, "boss_hp": self.s.boss_hp, "frame": self.s.frame}

    def render(self):
        import pygame
        import render

        if self.renderer is None:
            self.renderer = render.Renderer()
        if self.render_mode == "human":
            if self.screen is None:
                pygame.display.init()
                self.screen = pygame.display.set_mode((g.W, g.H))
                pygame.display.set_caption("Boss Fight - agent")
                self.clock = pygame.time.Clock()
            pygame.event.pump()
            self.renderer.draw(self.s, self.screen)
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
            return None
        if self.screen is None:
            self.screen = pygame.Surface((g.W, g.H))
        self.renderer.draw(self.s, self.screen)
        frame = pygame.surfarray.array3d(self.screen)  # (W, H, 3)
        return np.transpose(frame, (1, 0, 2))  # (H, W, 3) for imageio / matplotlib

    def close(self):
        if self.screen is not None and self.render_mode == "human":
            import pygame

            pygame.display.quit()
        self.screen = None


if __name__ == "__main__":
    import time

    from gymnasium.utils.env_checker import check_env
    from tqdm import tqdm

    check_env(BossFightEnv())
    print("check_env: OK")
    print(f"actions: {len(ACTIONS)}   observation: {len(OBS_NAMES)} floats   max steps: {BossFightEnv().max_steps}")

    env = BossFightEnv()
    rng = np.random.default_rng(0)
    episodes = 300
    wins = 0
    returns = []
    lengths = []
    start = time.perf_counter()
    total_steps = 0
    for episode in tqdm(range(episodes), desc="random agent"):
        obs, info = env.reset(seed=episode)
        done = False
        episode_return = 0.0
        while not done:
            obs, reward, terminated, truncated, info = env.step(rng.integers(len(ACTIONS)))
            episode_return += reward
            total_steps += 1
            done = terminated or truncated
        wins += info["result"] == "victory"
        returns.append(episode_return)
        lengths.append(env.steps)
    elapsed = time.perf_counter() - start
    print(
        f"random agent: win rate {wins / episodes:.1%}   mean return {np.mean(returns):+.3f}   "
        f"mean length {np.mean(lengths):.0f} steps"
    )
    print(f"speed: {total_steps / elapsed:,.0f} env steps/s on one core")
