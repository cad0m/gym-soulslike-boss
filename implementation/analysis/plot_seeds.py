"""Win rate of the 4 methods over 5 seeds, gamma 0.99 vs 0.997 (report sec. 25).

python analysis/plot_seeds.py <out.png> <results folder> [<results folder> ...]
Each seed is read from the first folder that has <algo>/seed<k>.csv.
"""

import csv
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, ROOTS = sys.argv[1], sys.argv[2:]
W, SEEDS = 8, range(5)
methods = [("ppo", "PPO", "tab:green"), ("a2c", "A2C", "tab:orange"), ("dqn", "DQN", "tab:blue"), ("double_dqn", "Double DQN", "tab:purple")]


def sm(x):
    return np.convolve(x, np.ones(W) / W, mode="valid")


def read(algo, seed):
    path = next(f"{r}/{algo}/seed{seed}.csv" for r in ROOTS if os.path.exists(f"{r}/{algo}/seed{seed}.csv"))
    rows = list(csv.DictReader(open(path)))
    return np.array([float(r["env_steps"]) for r in rows]), np.array([float(r["win_rate"]) for r in rows])


fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, suffix, gamma in [(axes[0], "", "0.99"), (axes[1], "_gamma0.997", "0.997")]:
    for algo, lab, c in methods:
        data = [read(algo + suffix, k) for k in SEEDS]
        n = min(len(s) for s, _ in data)
        y = np.array([sm(w[:n]) for _, w in data])
        s = data[0][0][W - 1 : n]
        ax.plot(s, y.mean(0), color=c, lw=2, label=f"{lab} (mean of 5)")
        ax.fill_between(s, y.min(0), y.max(0), color=c, alpha=0.15)
    ax.axhline(0.85, color="black", ls=":", label="rule-based (85 %)")
    ax.set(title=f"gamma {gamma}", xlabel="environment steps", ylim=(-0.02, 1.02))
    ax.grid(alpha=0.3)
axes[0].set_ylabel("win rate (20 eval fights, smoothed over 200k steps)")
axes[0].legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(OUT, dpi=130)
print("saved", OUT)
