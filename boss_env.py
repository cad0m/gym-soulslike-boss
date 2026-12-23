"""Gymnasium environment around game.py (v1): 19 discrete actions, 44 observations in [-1, 1], 4 game frames per step.

Reward: the share of the boss's HP removed in the step, +1 for a win, -1 for a death
or the 90 s limit, minus time_penalty per step. Every fight end is terminated=True; truncated is never
used. The 90 s limit is only a safety stop: a player who does not hurt the boss burns to death long before (game.py).
The observation shows the real kind of the attack and its real progress; only his next choices are unknown.
level: 1-3 (game.LEVELS), 3 = the full fight.
"""

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import game as g

FRAME_SKIP = 4
MAX_SECONDS = 90
GAMMA = 0.997  # recommended discount: a fight lasts about 650 steps, 0.99 hardly sees its end
TIME_PENALTY = 0.001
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
ACTIONS.append((0.0, 0.0, False, False, True))  # 18: heal (starts a drink)

ACTION_NAMES = ["idle"]
for name in ["E", "SE", "S", "SW", "W", "NW", "N", "NE"]:
    ACTION_NAMES.append("move " + name)
for name in ["E", "SE", "S", "SW", "W", "NW", "N", "NE"]:
    ACTION_NAMES.append("roll " + name)
ACTION_NAMES.append("attack")
ACTION_NAMES.append("heal")

BOSS_STATES = ["idle", "wind", "release", "attack", "stagger"]
KIND_NAMES = ["slam", "quake", "lunge"]

OBS_NAMES = [
    "player x",
    "player y",
    "player hp",
    "stamina",
    "flasks",
    "rolling (fraction left)",
    "invincible",
    "roll x",
    "roll y",
    "roll queued",
    "attacking (fraction left)",
    "drinking (fraction left)",
    "facing x",
    "facing y",
    "boss dx",
    "boss dy",
    "distance",
    "boss hp",
    "phase 2",
    "boss idle",
    "boss wind",
    "boss release",
    "boss attack",
    "boss stagger",
    "kind slam",
    "kind quake",
    "kind lunge",
    "wind progress",
    "release progress",
    "release time",
    "stagger left",
    "target dx",
    "target dy",
    "aim x",
    "aim y",
    "release start dx",
    "release start dy",
    "crack left 1",
    "crack left 2",
    "crack right 1",
    "crack right 2",
    "string left",
    "calm",
    "time left",
]
OBS = {name: i for i, name in enumerate(OBS_NAMES)}  # observation index by name


def nearest_cracks(s):
    """The two nearest cracks of a quake on each side of the player: signed angles around the boss, over pi."""
    if s.boss_kind != "quake" or s.boss_state not in ("release", "attack"):
        return [0.0] * 4
    bearing = math.atan2(s.py - s.by, s.px - s.bx)
    turns = sorted((angle - bearing + math.pi) % (2 * math.pi) - math.pi for angle in s.cracks)
    left = [t / math.pi for t in turns if t >= 0] + [1.0, 1.0]
    right = [t / math.pi for t in reversed(turns) if t < 0] + [-1.0, -1.0]
    return left[:2] + right[:2]


def action_mask(s):
    """For each action: does pressing it do what its name says right now (moves always do)."""
    busy = s.roll > 0 or s.attack > 0 or s.drink > 0
    # game.update counts the roll and the drink down before reading the press: a press during a roll that goes on is
    # queued, and a roll or drink ending on this frame frees the roll
    roll_next, drink_next = max(0, s.roll - 1), max(0, s.drink - 1)
    can_roll = roll_next > 0 or (drink_next == 0 and s.stamina >= g.ROLL_COST)
    can_attack = not busy and s.stamina >= g.ATTACK_COST
    burns = s.calm >= g.BURN_AFTER and (s.calm + 1) % g.BURN_EVERY == 0  # counted before the drink press is read
    can_heal = not busy and s.flasks > 0 and s.hp - burns < g.PLAYER_HP
    return [True] * 9 + [can_roll] * 8 + [can_attack, can_heal]


class BossFightEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": g.FPS // FRAME_SKIP}
    version = "v1"

    def __init__(self, render_mode=None, level=g.FULL_FIGHT, time_penalty=TIME_PENALTY):
        if level not in g.LEVELS:
            raise ValueError(f"level must be one of {list(g.LEVELS)}, got {level!r}")
        self.render_mode = render_mode
        self.level = level
        self.time_penalty = time_penalty
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(len(OBS_NAMES),), dtype=np.float32)
        self.max_steps = MAX_SECONDS * g.FPS // FRAME_SKIP
        self.s = None
        self.steps = 0
        self.done = False
        self.renderer = None
        self.screen = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        game_seed = int(self.np_random.integers(0, 2**31 - 1))
        self.s = g.new_game(game_seed, self.level)
        self.steps = 0
        self.done = False
        if self.renderer is not None:
            self.renderer.reset()
        if self.render_mode == "human":
            self.render()
        return self.observe(), self.info()

    def step(self, action):
        if self.s is None:
            raise RuntimeError("call reset() before step()")
        if self.done:
            raise RuntimeError("the fight is over: call reset()")
        if not (isinstance(action, (int, np.integer)) or (isinstance(action, np.ndarray) and action.shape == ())):
            raise ValueError(f"action must be an integer, got {action!r}")
        action = int(action)
        if not 0 <= action < len(ACTIONS):
            raise ValueError(f"action must be in 0-{len(ACTIONS) - 1}, got {action}")
        s = self.s
        move_x, move_y, roll, attack, heal = ACTIONS[action]
        boss_hp = s.boss_hp

        for frame in range(FRAME_SKIP):
            if frame == 0:
                g.update(s, move_x, move_y, roll, attack, heal)
            else:
                g.update(s, move_x, move_y, False, False, False)
            if s.result:
                break
        self.steps += 1

        timeout = not s.result and self.steps >= self.max_steps
        terminated = bool(s.result) or timeout
        reward = (boss_hp - s.boss_hp) / g.BOSS_HP - self.time_penalty
        if terminated:
            reward += 1.0 if s.result == "victory" else -1.0
        self.done = terminated
        if self.render_mode == "human":
            self.render()
        return self.observe(), float(reward), terminated, False, self.info()

    def observe(self):
        s = self.s
        dx = s.bx - s.px
        dy = s.by - s.py
        state = [0.0] * len(BOSS_STATES)
        state[BOSS_STATES.index(s.boss_state)] = 1.0
        kind = [0.0] * len(KIND_NAMES)
        attacking = s.boss_state in ("wind", "release", "attack")  # kind, target and aim belong to an attack
        if attacking:
            kind[KIND_NAMES.index(s.boss_kind)] = 1.0
        timer = max(0, s.boss_timer) / s.boss_timer_total if s.boss_timer_total > 0 else 0.0
        rolling = s.roll > 0
        released = s.boss_state == "release"

        obs = [
            s.px / g.W,
            s.py / g.H,
            s.hp / g.PLAYER_HP,
            s.stamina / g.MAX_STAMINA,
            s.flasks / g.FLASKS,
            s.roll / g.ROLL_FRAMES,
            1.0 if g.invincible(s) else 0.0,
            s.rx if rolling else 0.0,
            s.ry if rolling else 0.0,
            s.roll_queued / g.ROLL_BUFFER,
            s.attack / g.ATTACK_FRAMES,
            s.drink / g.DRINK_FRAMES,
            s.fx,
            s.fy,
            dx / g.W,
            dy / g.H,
            math.hypot(dx, dy) / DIAGONAL,
            s.boss_hp / g.BOSS_HP,
            1.0 if g.phase(s) == 2 else 0.0,
            *state,
            *kind,
            1 - timer if s.boss_state == "wind" else 0.0,  # 1 = the release starts
            g.release_progress(s) if released else 0.0,  # 1 = the hit
            (s.boss_timer_total - s.boss_timer) / g.LONGEST_RELEASE if released else 0.0,  # time since the release began
            timer if s.boss_state == "stagger" else 0.0,
            (s.tx - s.px) / g.W if attacking else 0.0,
            (s.ty - s.py) / g.H if attacking else 0.0,
            s.ax if attacking else 0.0,
            s.ay if attacking else 0.0,
            (s.sx - s.px) / g.W if attacking else 0.0,
            (s.sy - s.py) / g.H if attacking else 0.0,
            *nearest_cracks(s),
            s.string_left / g.STRING_LENGTH,
            s.calm / g.BURN_AFTER,  # 1 = burning until the next hit on him
            1 - self.steps / self.max_steps,
        ]
        return np.clip(np.array(obs, dtype=np.float32), -1.0, 1.0)

    def info(self):
        s = self.s
        result = s.result or ("timeout" if self.done else "")
        return {
            "result": result,
            "hp": s.hp,
            "boss_hp": s.boss_hp,
            "frame": s.frame,
            "time_left": 1 - self.steps / self.max_steps,
            "action_mask": np.array(action_mask(s)),
        }

    def render(self):
        if self.s is None:
            raise RuntimeError("call reset() before render()")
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


gym.register(id="BossFight-v1", entry_point="boss_env:BossFightEnv")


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
    results = {"victory": 0, "dead": 0, "timeout": 0}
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
        results[info["result"]] += 1
        returns.append(episode_return)
        lengths.append(env.steps)
    elapsed = time.perf_counter() - start
    print(f"random agent: {results}   mean return {np.mean(returns):+.3f}   mean length {np.mean(lengths):.0f} steps")
    print(f"speed: {total_steps / elapsed:,.0f} env steps/s on one core")
