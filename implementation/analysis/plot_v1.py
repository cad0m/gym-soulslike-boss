"""Learning curves of every method on the v1 full fight (report sec. 36).

python implementation/analysis/plot_v1.py
"""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORT = Path(__file__).parents[2] / "report"
METHODS = [
    ("round13_ppo_v1_level3_8M", "PPO", "tab:green"),
    ("round20_munchausen_dqn_3step_buffer1M_level3_8M", "Munchausen DQN", "tab:blue"),
    ("round15_a2c_entropy0.01_level3_8M", "A2C, entropy 0.01 + normalized advantages", "tab:orange"),
    ("round22_dqn_raw_3step_level3_8M", "DQN", "tab:red"),
    ("round22_double_dqn_raw_3step_level3_8M", "Double DQN", "tab:purple"),
    ("round14_a2c_v1_level3_8M", "A2C, entropy 0", "tab:brown"),
]
GRID = np.arange(0.1, 8.01, 0.1)  # million steps

plt.figure(figsize=(9, 5))
for folder, label, color in METHODS:
    curves = []
    for path in sorted((REPORT / "data" / folder).glob("seed*.csv")):
        rows = list(csv.DictReader(open(path)))
        curves.append(np.interp(GRID, [float(r["env_steps"]) / 1e6 for r in rows], [100 * float(r["win_rate"]) for r in rows]))
    curves = np.array(curves)
    plt.plot(GRID, curves.mean(0), color=color, lw=2, label=f"{label} ({len(curves)} seeds)")
    plt.fill_between(GRID, curves.min(0), curves.max(0), color=color, alpha=0.12)
plt.xlabel("environment steps (million)")
plt.ylabel("wins on 100 validation fights (%)")
plt.title("Full boss fight (v1, level 3): mean of the seeds, band = min to max")
plt.ylim(-2, 102)
plt.grid(alpha=0.3)
plt.legend(fontsize=8, loc="upper left")
plt.tight_layout()
out = REPORT / "figures" / "v1_level3_learning_curves.png"
plt.savefig(out, dpi=130)
print("saved", out)
