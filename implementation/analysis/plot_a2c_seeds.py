"""A2C round 7 per seed vs A2C and PPO round 6 (report sec. 20).

python analysis/plot_a2c_seeds.py <round-6 results> <round-7 results> <out.png>
"""

import csv
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R6, R7, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
W = 8  # rolling mean over 8 evals = 200k steps


def load(root, algo, seed):
    rows = list(csv.DictReader(open(f"{root}/{algo}/seed{seed}.csv")))
    return (np.array([float(r[k]) for r in rows]) for k in ["env_steps", "win_rate", "boss_hp_left"])


def smooth(x):
    return np.convolve(x, np.ones(W) / W, mode="valid")


fig, (aw, ah) = plt.subplots(1, 2, figsize=(13, 4.8))
for seed, c in zip(range(3), ["tab:red", "tab:orange", "tab:brown"]):
    s, w, h = load(R7, "a2c", seed)
    aw.plot(s, w, color=c, alpha=0.15)
    ah.plot(s, h, color=c, alpha=0.15)
    aw.plot(s[W - 1 :], smooth(w), color=c, lw=2, label=f"A2C round 7, seed {seed}")
    ah.plot(s[W - 1 :], smooth(h), color=c, lw=2, label=f"A2C round 7, seed {seed}")
    late, last = (s > 2e6) & (s <= 3e6), s > 3e6
    slope_w = np.polyfit(s[s > 2e6] / 1e6, w[s > 2e6], 1)[0]
    slope_h = np.polyfit(s[s > 2e6] / 1e6, h[s > 2e6], 1)[0]
    print(
        f"seed {seed}: win 2-3M {w[late].mean():.0%} -> 3-4M {w[last].mean():.0%} (slope {slope_w * 100:+.1f} pts/M) | "
        f"boss hp 2-3M {h[late].mean():.0f} -> 3-4M {h[last].mean():.0f} (slope {slope_h:+.1f}/M)"
    )
for root, algo, c, lab in [
    (R6, "a2c", "gray", "A2C round 6 (mean of 3)"),
    (R6, "ppo", "tab:green", "PPO round 6 (mean of 3)"),
]:
    data = [list(load(root, algo, k)) for k in range(3)]
    n = min(len(d[0]) for d in data)
    s = data[0][0][:n]
    w = np.mean([d[1][:n] for d in data], 0)
    h = np.mean([d[2][:n] for d in data], 0)
    aw.plot(s[W - 1 :], smooth(w), color=c, lw=1.5, ls="--", label=lab)
    ah.plot(s[W - 1 :], smooth(h), color=c, lw=1.5, ls="--", label=lab)
aw.axhline(0.85, color="black", ls=":", label="rule-based (85 %)")
aw.set(
    title="Win rate (20 eval fights; thick = rolling mean over 200k steps)",
    xlabel="environment steps",
    ylabel="win rate",
    ylim=(-0.02, 1.02),
)
ah.set(
    title="Boss HP left at the end of the fight (lower is better)",
    xlabel="environment steps",
    ylabel="boss HP left",
    ylim=(-2, 102),
)
aw.legend(fontsize=8, loc="upper left")
aw.grid(alpha=0.3)
ah.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT, dpi=130)
print("saved", OUT)
