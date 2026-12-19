"""Per-run test results, eval peaks and diagnostics from results/<algo>/seed<k>.csv and .json.

python analysis/summarize.py <results folder> [algo ...]
"""

import csv
import json
import sys

root = sys.argv[1]
diag = {
    "dqn": ["q_pred", "real_return", "top_action_share", "td_loss"],
    "double_dqn": ["q_pred", "real_return", "top_action_share", "td_loss"],
    "ppo": ["entropy", "approx_kl", "clip_fraction"],
    "a2c": ["entropy", "adv_abs_mean", "grad_norm"],
}
for algo in sys.argv[2:] or ["dqn", "double_dqn", "ppo", "a2c"]:
    for seed in range(3):
        j = json.load(open(f"{root}/{algo}/seed{seed}.json"))
        rows = list(csv.DictReader(open(f"{root}/{algo}/seed{seed}.csv")))
        w = [float(r["win_rate"]) for r in rows]
        peak = max(w)
        peak_step = int(rows[w.index(peak)]["env_steps"])
        first50 = next((int(r["env_steps"]) for r in rows if float(r["win_rate"]) >= 0.5), None)
        last10 = sum(w[-10:]) / 10
        t = j["test"]
        print(
            f"{algo:10s} s{seed} test best {t['best']['win_rate']:.0%} ret {t['best']['mean_return']:+.2f} | final {t['final']['win_rate']:.0%} ret {t['final']['mean_return']:+.2f} | "
            f"eval peak {peak:.0%}@{peak_step / 1e6:.2f}M first50 {first50 and round(first50 / 1e6, 2)}M last10 {last10:.0%} | {float(rows[-1]['seconds']) / 60:.0f} min"
        )
        for q in [0.25, 0.5, 0.75, 1.0]:
            r = rows[min(len(rows) - 1, int(q * len(rows)) - 1)]
            print(
                "      ",
                f"{int(r['env_steps']) / 1e6:.2f}M win {float(r['win_rate']):.0%}",
                " ".join(f"{c}={float(r[c]):.3g}" for c in diag[algo]),
            )
