<div align="center">

# gym-soulslike-boss

**A 2D Souls-like boss fight for reinforcement learning.**<br>
Read the attack, dodge it, hit back.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4-0081A5?style=for-the-badge&logo=openaigym&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.5-013243?style=for-the-badge&logo=numpy&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-F2C94C?style=for-the-badge)](LICENSE)

<img src="report/figures/v1_ppo_wins.webp" width="800" alt="A trained PPO agent beats the boss">

*The last 15 seconds of a win by a trained PPO agent.*

</div>

- **Gymnasium environment** with a seeded, deterministic game that runs on a normal CPU.
- **DQN, Double DQN, Munchausen DQN, A2C and PPO** written from scratch in PyTorch.
- **Every result can be checked:** settings, CSV and JSON files of each run are in [`report/data/`](report/data).

## Results

Full fight, 8M training steps, 5 seeds, 100 unseen fights per agent:

| Method | Win rate | 95 % interval over seeds |
|---|---|---|
| **PPO** | **96.2 %** | 95 - 97 % |
| Munchausen DQN | 82.8 % | 76 - 90 % |
| A2C (entropy bonus, normalized advantages) | 64.8 % | 53 - 77 % |
| DQN | 30.6 % | 27 - 37 % |
| Double DQN | 23.0 % | 17 - 28 % |
| A2C (standard) | 11.4 % | 0 - 27 % |

![Learning curves](report/figures/v1_level3_learning_curves.png)

All experiments and their limits: [`report/REPORT.md`](report/REPORT.md) (this comparison is in section 36).

## Quick start

With [uv](https://docs.astral.sh/uv/):

```bash
git clone -b v1 https://github.com/cad0m/gym-soulslike-boss.git
cd gym-soulslike-boss
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
source .venv/bin/activate        # Windows: .venv\Scripts\activate

python play.py                   # fight the boss yourself
```

```python
from boss_env import BossFightEnv

env = BossFightEnv(level=3)      # render_mode="human" to watch
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## The fight

| Boss attack | Your answer |
|---|---|
| **Slam:** burns a circle on your spot | Walk out |
| **Quake:** cracks the ground around him | Walk into a gap |
| **Lunge:** follows you until the hit | Roll at the right time: it also stuns him |

| | |
|---|---|
| **Observation** | 44 numbers in [-1, 1]: positions, health, stamina, current attack and its progress |
| **Actions** | 19: idle, move (8 directions), roll (8 directions), attack, heal |
| **Reward** | share of the boss's health removed, +1 win, -1 loss, -0.001 per step |
| **Levels** | 1: slam and quake. 2: adds a lunge with fixed timing. 3: random lunge timing (default) |

## Train

```bash
cd implementation
python ppo.py --steps 8000000 --seed 0
python a2c.py --steps 8000000 --seed 0 --entropy-coef 0.01 --normalize-adv
python dqn.py --steps 8000000 --seed 0 --n-step 3 --raw-inputs                      # --double for Double DQN
python dqn.py --steps 8000000 --seed 0 --n-step 3 --munchausen 0.01 --buffer 1000000

python record.py checkpoints/ppo_v1_seed0_final.pt   # GIF of one fight
python audit.py                                      # 17 checks of the game design
```

## Repository

```
game.py          rules of the fight          implementation/  algorithms, baselines, audit
boss_env.py      Gymnasium environment       report/          results, figures, data
play.py          play it yourself            tests/           environment and algorithm tests
expert.py        hand-written player         render.py        drawing
```

## Paper

*Learning to Fight: Value-Based and Actor-Critic Agents in a Souls-like Boss-Fight Environment.*
Ayoub Erraouy, Hamza El Kaoui, Badr Hirchoua. AIMCE 2026, ENSAM Casablanca.

The first version of the game (v0) and its results are on the [`main`](https://github.com/cad0m/gym-soulslike-boss/tree/main) branch.
