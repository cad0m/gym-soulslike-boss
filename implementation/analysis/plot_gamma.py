"""gamma 0.99 vs 0.997 for PPO and A2C over the first 3M steps (report sec. 22).

python analysis/plot_gamma.py <round-6 results> <round-7 results> <round-8 results> <out.png>
"""

import csv
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R6, R7, NEW, OUT = sys.argv[1:5]
W, LIMIT = 8, 3.01e6
runs = [
    (R6, "ppo", "PPO, gamma 0.99", "tab:green", "--"),
    (NEW, "ppo_gamma0.997", "PPO, gamma 0.997", "tab:green", "-"),
    (R7, "a2c", "A2C, gamma 0.99", "tab:orange", "--"),
    (NEW, "a2c_gamma0.997", "A2C, gamma 0.997", "tab:orange", "-"),
]


def sm(x):
    return np.convolve(x, np.ones(W) / W, mode="valid")


fig, (aw, ah) = plt.subplots(1, 2, figsize=(13, 4.8))
for root, algo, lab, c, ls in runs:
    data = []
    for k in range(3):
        rows = [r for r in csv.DictReader(open(f"{root}/{algo}/seed{k}.csv")) if float(r["env_steps"]) <= LIMIT]
        data.append([[float(r[c_]) for r in rows] for c_ in ["env_steps", "win_rate", "boss_hp_left"]])
    n = min(len(d[0]) for d in data)
    s = np.array(data[0][0][:n])
    for ax, j in [(aw, 1), (ah, 2)]:
        y = np.array([sm(np.array(d[j][:n])) for d in data])
        ax.plot(s[W - 1 :], y.mean(0), color=c, ls=ls, lw=2, label=lab)
        ax.fill_between(s[W - 1 :], y.min(0), y.max(0), color=c, alpha=0.08 if ls == "--" else 0.18)
    w = np.array([d[1][:n] for d in data])
    print(f"{lab}: eval win mean over last 10 evals per seed {[f'{x:.0%}' for x in w[:, -10:].mean(1)]}")
aw.axhline(0.85, color="black", ls=":", label="rule-based (85 %)")
aw.set(
    title="Win rate (20 eval fights, smoothed over 200k steps)",
    xlabel="environment steps",
    ylabel="win rate",
    ylim=(-0.02, 1.02),
)
ah.set(title="Boss HP left (lower is better)", xlabel="environment steps", ylabel="boss HP left", ylim=(-2, 102))
aw.legend(fontsize=8, loc="upper left")
aw.grid(alpha=0.3)
ah.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT, dpi=130)
print("saved", OUT)
