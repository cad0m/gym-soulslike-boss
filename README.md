# gym-soulslike-boss

A 2D Souls-like boss fight as a Gymnasium environment, with DQN, Double DQN, A2C and PPO written from scratch in
PyTorch. The agent must read telegraphed attacks, dodge at the right moment and counter-attack.

*Learning to Fight: Value-Based and Actor-Critic Agents in a Souls-like Boss-Fight Environment*
(A. Erraouy, H. El Kaoui, B. Hirchoua), AIMCE 2026, ENSAM Casablanca.

![PPO dodging and winning](report/figures/ppo_dodges_and_wins.gif)

## Results

Win rate of the final agents on 100 unseen fights (4M training steps, gamma 0.99):

| Agent | Runs | Win rate | Mean |
|---|---|---|---|
| **PPO** | 5 | 64 - 96 % | **80 %** |
| A2C | 5 | 0 - 56 % | 26 % |
| DQN | 5 | 0 % | 0 % |
| Double DQN | 5 | 0 % | 0 % |
| Hand-written dodger | - | - | 80 % |
| Random | - | - | 0 % |

PPO is the only method that learns to dodge and win. Full experiments, diagnoses and figures:
[`report/REPORT.md`](report/REPORT.md); raw CSV / JSON of every run: [`report/data/`](report/data).

## Quick start

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
source .venv/bin/activate              # Windows: .venv\Scripts\activate

python play.py                         # play it yourself
python boss_env.py                     # environment check + random agent + speed
```

```python
from boss_env import BossFightEnv

env = BossFightEnv()                   # render_mode="human" or "rgb_array"
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## Train

```bash
cd implementation
python baselines.py                    # random and rule-based agents
python ppo.py --seed 0 --steps 4000000
python a2c.py --seed 0 --steps 4000000
python dqn.py --seed 0 --steps 4000000 # --double for Double DQN
python plot.py                         # learning curves
python record.py checkpoints/ppo_seed0_best.pt
bash run_all.sh 4000000 3              # all 4 methods x 3 seeds
```

Results go to `implementation/results/`, `checkpoints/`, `gifs/` and `logs/`.

## The environment

| | |
|---|---|
| Observation | 29 floats in [-1, 1]: positions, HP, stamina, flasks, boss state, attack type, wind-up progress, aim |
| Actions | 19: idle, move (8 directions), roll (8 directions), attack, heal |
| Reward | (boss HP lost - player HP lost) / 100 per step, +1 win, -1 death, -0.001 per step |
| Episode | ends on a win or a death, or after 90 s (1350 steps); 4 game frames per step |

| Boss attack | Telegraph | Damage |
|---|---|---|
| Slam | red circle filling up | 70 |
| Sweep | red 130° cone | 56 |
| Lunge | corridor that locks before the charge | 60 |

The player has 100 HP and 2 flasks; the boss dies after 9 hits. Below half HP the boss attacks faster and chains
attacks. 40 % of attacks are held a little longer than the telegraph shows, and this delay is hidden from the agent.

## Repository

```
game.py            game rules (pure Python, 60 FPS, deterministic)
boss_env.py        Gymnasium environment
render.py, art.py  drawing (only for play and GIFs)
play.py, bench.py  human play, speed test
implementation/    DQN, A2C, PPO, baselines, plots, GIF recording, analysis scripts
report/            REPORT.md, figures, data
```

## License

MIT, see [`LICENSE`](LICENSE).
