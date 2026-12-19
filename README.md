# gym-soulslike-boss

A 2D Souls-like boss fight as a Gymnasium environment for reinforcement learning, with DQN, Double DQN, A2C and PPO
implemented from scratch in PyTorch. Reinforcement Learning course project (ENSAM Casablanca), presented at AIMCE 2026:
*Learning to Fight: Value-Based and Actor-Critic Agents in a Souls-like Boss-Fight Environment*
(A. Erraouy, H. El Kaoui, B. Hirchoua).

![PPO dodging and winning](report/figures/ppo_dodges_and_wins.gif)

## Files

| File | Used by RL? | What |
|---|---|---|
| `game.py` | **yes** | The rules of the fight. Pure Python, no pygame, fast. |
| `boss_env.py` | **yes** | Gymnasium environment around `game.py`: actions, observation, reward. |
| `render.py` | only for GIFs | Draws a game state: particles, shake, HUD, texts. |
| `art.py` | only for GIFs | All images: riad background, sprites from `assets/`, lights. |
| `config.py` | only for GIFs | All the texts shown in the game (Darija). |
| `play.py` | no | Play it yourself. |
| `bench.py` | no | Speed test. |

Training only imports `game.py` and `boss_env.py`: the visual files never slow it down.

```
        agent (DQN / A2C / PPO)
           │ action (0..18)          ▲ observation (29 floats), reward
           ▼                         │
        boss_env.py  ──────────────────  translates between the agent and the game
           │ update(s, move, roll, attack, heal) x4 frames
           ▼
        game.py  ─────────────────────  the rules: State + update()
           │ (only when recording)
           ▼
        render.py + art.py  ──────────  pictures for GIFs / human play
```

---

## `game.py`: the rules

The game runs at a **fixed 60 FPS**: one call to `update()` is exactly 1/60 s of game time.
All timers count **frames** (integers), so the same seed and the same inputs always give the exact same fight.

### Constants (top of the file)
All the numbers of the fight: HP, damage, speeds, timers, ranges. Example: `ROLL_IFRAMES = 10` (0.17 s of invincibility),
`SLAM_RADIUS = 150`, `PHASE2_RATE = 0.65`. **In RL:** these define how hard the task is. Changing them = changing the
environment, so keep them fixed during an experiment (or use them on purpose, e.g. a curriculum with a weaker boss).

### `class State`
Everything about one fight at one moment: player position / facing / HP / stamina / flasks / roll and attack timers,
boss position / HP / current state (`idle`, `wind`, `attack`) / attack kind (`slam`, `lunge`, `sweep`) / timer / aim,
the frame counter and the `result` (`""`, `"dead"` or `"victory"`).
It also holds its own random generator `rng`, so several fights can run side by side without sharing randomness.
**In RL:** this is the true (full) state of the MDP. The agent never sees it directly, only the observation built from it.

### `new_game(seed=None) -> State`
Creates a fresh fight. Same seed = same boss decisions.
**In RL:** called by `env.reset()`; the seed makes experiments reproducible.

### `update(s, move_x, move_y, roll, attack, heal)`
Advances the game by **one frame**. In order:
1. **Player movement**: walk (220 px/s, slower while attacking) or continue the current roll/slide.
2. **Player action** (one per frame, priority roll > attack > heal): pay stamina, start the roll / attack, or drink a flask.
3. **Stamina regen**, arena borders, and the **player hit** (lands 6 frames after the attack press, 12 damage in a 110 px circle).
4. **Boss state machine**: `idle` (walk to the player, then choose an attack) → `wind` (telegraph, the lunge tracks the
   player until the lock) → `attack` (slam / sweep hit on their first frame, the lunge charges) → back to `idle` (recovery,
   or a fast combo in phase 2).
5. **Bodies**: the player is pushed out of the boss (except while rolling or during a lunge).
6. **End**: sets `s.result` to `"dead"` or `"victory"`.

**In RL:** this is the **transition function** P(s' | s, a) of the MDP. The randomness comes only from the boss
choosing its attacks and recovery times.

### Small helpers
| Function | What | In RL |
|---|---|---|
| `unit(dx, dy)` | unit vector (direction) | used for directions in the logic |
| `phase(s)` | 1, or 2 when boss HP ≤ 50 | becomes the "phase 2" feature of the observation |
| `invincible(s)` | True during the first 10 frames of a roll | becomes the "invincible" feature |

---

## `boss_env.py`: the Gymnasium environment

```python
from boss_env import BossFightEnv

env = BossFightEnv()  # render_mode="human" or "rgb_array" for viewing / GIFs
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(action)
```

### Module-level tables
| Name | What |
|---|---|
| `FRAME_SKIP = 4` | one agent decision every 4 game frames (15 decisions per second) |
| `MAX_SECONDS = 90` | a fight is cut after 90 s = 1350 steps |
| `ACTIONS` | the 19 actions, each one is `(move_x, move_y, roll, attack, heal)` |
| `ACTION_NAMES`, `OBS_NAMES` | human-readable names, for plots and debugging |

### Actions: `Discrete(19)`
| id | action |
|---|---|
| 0 | idle |
| 1–8 | move E, SE, S, SW, W, NW, N, NE |
| 9–16 | roll / slide in those 8 directions |
| 17 | attack |
| 18 | heal |

Directional rolls (instead of one "roll forward" action) let the agent dodge in one decision, without turning first.

### `__init__(render_mode=None, time_penalty=0.001)`
Defines `action_space` and `observation_space`. `time_penalty` subtracts a small amount each step so hiding until
the time limit does not pay (default 0.001 since 19 Dec 2026, when agents learned to stall; it was 0 before).

### `reset(seed=None) -> obs, info`
Starts a new fight (`game.new_game` with a seed drawn from the env's random generator) and returns the first observation.

### `step(action) -> obs, reward, terminated, truncated, info`
1. Looks up the action in `ACTIONS`.
2. Calls `game.update()` **4 times**. The movement is held on every frame, but roll / attack / heal are pressed only on
   the **first** frame, like a real key press (otherwise one "heal" step could drink two flasks).
3. Computes the **reward**:
   ```
   reward = (boss HP lost - player HP lost) / 100    # dense: every hit counts
                                                     # (a flask is negative HP lost: healing gives up to +0.45)
          + 1   if the boss dies
          - 1   if the player dies
          - time_penalty
   ```
4. `terminated` = someone died, `truncated` = 1350 steps reached (time limit, not a real end: bootstrap from it in DQN).

### `observe() -> 29 floats in [-1, 1]`
What the agent sees (names in `OBS_NAMES`):

| Group | Features |
|---|---|
| positions | player x, y; boss x, y; boss dx, dy; distance |
| resources | player HP, stamina, flasks, boss HP |
| boss state (one-hot) | idle, wind, attack |
| attack kind (one-hot) | slam, lunge, sweep |
| timing | time left in the boss state (fraction and seconds) |
| aim | aim x, y (sweep / lunge direction); lunge target dx, dy |
| flags | phase 2, rolling (fraction left), invincible, attacking (fraction left) |
| facing | facing x, y |

Everything is scaled to [-1, 1] so the neural network gets inputs of similar size.
The "time left" features show the telegraph timing, but the problem stays partially observable: 40 % of attacks are
held a hidden 0.1-0.5 s longer after the telegraph is full (`DELAY_CHANCE`).

### `info()`
`{"result", "hp", "boss_hp", "frame"}`: used to count wins and log curves, never given to the agent.

### `render()` / `close()`
`"human"` opens a window at 15 FPS; `"rgb_array"` returns an image (540 × 960 × 3) for GIFs with `imageio`.
Only these two functions import pygame.

### Run it
```bash
python boss_env.py      # check_env + random-agent baseline + speed
```
Current results: `check_env` OK, random agent **0 % wins** (mean return about -2.1), about **47,000 steps/s** on one CPU core.

---

## The boss

| Move | When | Telegraph | Damage | How to avoid |
|---|---|---|---|---|
| Slam | close (or 35 % when far) | red circle filling up | 70 | leave the 150 px circle, or roll at the right time |
| Sweep | close | red 130° cone, direction locked at the start | 56 | get behind / out of 185 px, or roll |
| Lunge | far | corridor, orange while tracking, red when locked | 60 | step sideways after the lock, or roll |

Phase 2 (boss HP ≤ 50, after 5 hits): wind-ups and recoveries 35 % shorter, 25 % chance to chain attacks.
The boss dies after 9 hits; the player has 100 HP + 2 flasks of 45. 40 % of attacks are held a hidden 0.1-0.5 s longer.

## Play it yourself

```bash
python play.py          # or: python play.py 42  (fixed seed)
```

| Key | Action |
|---|---|
| WASD | move |
| Shift | slide on olive oil (first 0.17 s invincible) |
| K | attack (spin, hits all around you) |
| L | heal |
| R / Tab / Esc | restart / debug info / quit |

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt     # CPU-only torch is enough (small networks)
source .venv/bin/activate              # Windows: .venv\Scripts\activate
```

## Train

```bash
cd implementation
python baselines.py                                  # random and rule-based agents
python dqn.py --seed 0 --steps 4000000               # add --double for Double DQN
python ppo.py --seed 0 --steps 4000000               # --gamma 0.997 for round 8
python a2c.py --seed 0 --steps 4000000               # rounds 7-8: --entropy-coef 0.01 --normalize-adv
python plot.py                                       # learning curves
python record.py checkpoints/ppo_seed0_best.pt       # GIF of one fight
bash run_all.sh 4000000 3                            # main table: 4 methods x 3 seeds (Windows: Git Bash)
```

Outputs go to `implementation/results/` (CSV per evaluation, JSON with settings and test results),
`checkpoints/`, `gifs/` and `logs/`. Analysis scripts behind the report's tables: `implementation/analysis/`.

## Results

All experiments, diagnoses and figures: [`report/REPORT.md`](report/REPORT.md). Raw CSV / JSON of every run:
`report/data/`.

## Credits

The idea comes from Flouc420's `boss-fight` prototype (pygame, real time, slam and lunge attacks). The game logic
here is a rewrite: frame-based, deterministic and headless, with a third attack (sweep), the Gymnasium
environment, the rendering and the art.

## License

MIT, see [`LICENSE`](LICENSE).
