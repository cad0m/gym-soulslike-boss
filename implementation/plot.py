"""Learning curves: win rate and boss HP left vs environment steps, mean and min-max over seeds.

python plot.py
"""

import csv
import glob
import os

import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS

METHODS = [
    ("dqn_v1", "DQN"),
    ("double_dqn_v1", "Double DQN"),
    ("a2c_v1", "A2C"),
    ("ppo_v1", "PPO"),
]  # v1 result folders
COLORS = {"dqn_v1": "tab:blue", "double_dqn_v1": "tab:cyan", "a2c_v1": "tab:orange", "ppo_v1": "tab:green"}


def read_runs(algo):
    """Returns steps (n,), win rates (seeds, n), boss hp (seeds, n), cut to the shortest run."""
    runs = []
    for path in sorted(glob.glob(os.path.join(RESULTS, algo, "seed*.csv"))):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        if rows:
            runs.append(rows)
    if not runs:
        return None
    n = min(len(rows) for rows in runs)
    steps = np.array([float(row["env_steps"]) for row in runs[0][:n]])
    wins = np.array([[float(row["win_rate"]) for row in rows[:n]] for rows in runs])
    boss_hp = np.array([[float(row["boss_hp_left"]) for row in rows[:n]] for rows in runs])
    return steps, wins, boss_hp


def read_baselines():
    path = os.path.join(RESULTS, "baselines.csv")
    if not os.path.exists(path):
        return {}
    values = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            values.setdefault(row["agent"], []).append(float(row["win_rate"]))
    means = {}
    for agent in values:
        means[agent] = float(np.mean(values[agent]))
    return means


fig, (ax_win, ax_hp) = plt.subplots(1, 2, figsize=(12, 4.5))
all_wins = []
for algo, label in METHODS:
    data = read_runs(algo)
    if data is None:
        continue
    steps, wins, boss_hp = data
    seeds = len(wins)
    ax_win.plot(steps, wins.mean(axis=0), color=COLORS[algo], label=f"{label} ({seeds} seeds)")
    ax_win.fill_between(steps, wins.min(axis=0), wins.max(axis=0), color=COLORS[algo], alpha=0.2)
    ax_hp.plot(steps, boss_hp.mean(axis=0), color=COLORS[algo], label=label)
    ax_hp.fill_between(steps, boss_hp.min(axis=0), boss_hp.max(axis=0), color=COLORS[algo], alpha=0.2)
    all_wins.append(wins)

baselines = read_baselines()
styles = {"random": ("gray", ":"), "rule-based": ("black", "--")}
for agent, value in baselines.items():
    color, style = styles.get(agent, ("gray", "--"))
    ax_win.axhline(value, color=color, linestyle=style, label=f"{agent} ({value:.0%})")

# zoom the win-rate axis when all curves stay in a small range (and no baseline is far away)
if all_wins:
    low = min(w.min() for w in all_wins)
    high = max(w.max() for w in all_wins)
    for value in baselines.values():
        low = min(low, value)
        high = max(high, value)
    pad = max(0.02, 0.1 * (high - low))
    ax_win.set_ylim(max(-0.01, low - pad), min(1.01, high + pad))

ax_win.set_xlabel("environment steps")
ax_win.set_ylabel("win rate (20 evaluation fights)")
ax_win.set_title("Win rate")
ax_win.legend(fontsize=8)
ax_win.grid(alpha=0.3)
ax_hp.set_xlabel("environment steps")
ax_hp.set_ylabel("boss HP left at the end (lower is better)")
ax_hp.set_title("Boss HP left")
ax_hp.grid(alpha=0.3)
fig.tight_layout()
out = os.path.join(RESULTS, "learning_curves.png")
fig.savefig(out, dpi=130)
print("saved", out)
