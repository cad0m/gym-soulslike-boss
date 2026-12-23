# v1 environment design: reward, observation, episode end, actions (21 Dec 2026)

> **Superseded on 21 Dec 2026** (reward, observation, rules): see `REPORT.md` section 26 and `boss_env.py`.

This is the design for `boss_env.py` v1, on top of the frozen v1 game (`game.py` sha256 `341b7b06…`). Nothing is
implemented yet. Sources: `ENV_AUDIT.md` (the v0 mistakes), the game hand-over, and the probe
`private/audit_probes_2026-12-21/reward_probe.py` (100 fights, seeds 500000+, `game.py` only).

---

## 1. What we did wrong in v0 (env and reward), and the v1 rule that prevents it

| v0 mistake (audit) | What went wrong | v1 rule |
|---|---|---|
| **C5:** reward Φ′ − Φ, not potential-based | It hid a bonus for being ahead that beat the time penalty on 56-69 % of steps | Use the potential-based form **γΦ(s′) − Φ(s)**, with Φ = 0 at the end. The dense reward can then guide learning but never change which policy is best (Ng et al. 1999) |
| **H1:** healing paid +0.45 | Free reward for healing early and taking hits later | Comes with the rule above: the heal's shaping is cancelled exactly at the end. The game also makes drinking a commitment |
| **C4 / R3:** the time limit was a *cut* in training (bootstrapped) but a *loss* in the test, with no time in the observation | "Survive forever" looked cheap to the learner (PPO γ0.997 seed 3) | The timeout is a **terminal loss (−1, the same as dying)**, **time left is in the observation**, and there is a small time cost |
| **C3:** the "hidden" delay leaked | "Timer at 0" meant "delay" | Fixed in the game. The observation shows only the honest progress (sec. 3) and **never** `boss_hold` or `boss_release_at` |
| **M1:** stale and dead inputs | The attack kind and aim kept old values while idle; facing did nothing; no roll direction | Kind and aim are 0 while idle; roll direction is added. Facing now matters (a queued roll uses it), so it stays |
| **H2 / M2:** silent no-op actions; `step()` after the end paid ±1 again; `step(-1)` was a heal | Unclear action meaning, and an unsafe API | Same 19 actions (comparable to v0), with an `action_mask` in `info` for analysis. `step()` after the end and invalid actions **raise errors** |
| **M3 / M4:** only `game.py` was hashed; no env ID | A change to the env would go unseen | Hash both files, store library versions, register **`BossFight-v1`** |
| **L3:** the score ranges of win, death and timeout overlapped | The return didn't rank outcomes like the win rate does | With the v1 reward: win > timeout = death, by construction (sec. 2) |
| **§21 / S1:** gamma chosen by feel, the verdict depended on the statistic | Weak support for 0.99 vs 0.997 | Choose gamma from the fight length, **before** any v1 training (sec. 2.3) |

---

## 2. Reward

### 2.1 The formula
Let Φ(s) = player HP / 100 − boss HP / `g.BOSS_HP` (120). It is 0 at the start, rises when the boss loses HP and falls
when the player does.

```
r_t = γ·Φ(s_{t+1}) − Φ(s_t) − c          on a normal step
r_T = 0 − Φ(s_{T−1}) − c + B             on the last step (Φ of the end state counts as 0)
B = +1 victory, −1 death, −1 timeout (1350 steps = 90 s)
```

γ is passed to the env and must equal the agent's γ. c = 0.001.

**What this means:**
- **The dense part only guides.** Its discounted sum over any fight is −Φ(s₀) = 0, so the best policy is the best
  policy of "+1 win, −1 loss, small time cost". There is no lead bonus (C5) and no free heal (H1).
- **Each spoon hit gives about +0.1 at once** (+0.2 in a stagger), and a slam hit about −0.7. That is the learning
  signal.
- **Victory, death and timeout end the episode** (`terminated = True`). `truncated` is never used, so no bootstrapping
  happens at 90 s.

### 2.2 Why the time cost c = 0.001, and timeout = −1
The probe on 100 fights:
- the expert wins every fight (median 292 steps);
- a **dodge-only staller** (the expert, never attacking) **survives every fight to the time limit**;
- random play dies every time.

**Stalling is the main trap of v1.** The reward must make it clearly worse than fighting, while dying must stay worse
than stalling, so the agent never prefers to end a fight early by dying.

Mean discounted return from the start:

| Reward | Expert (wins) | Staller (timeouts) | Random (dies) | Verdict |
|---|---|---|---|---|
| v0 reward, γ0.99 | +0.33 | −0.10 | −1.06 | stalling costs almost nothing |
| Potential-based, γ0.99, c = 0 | +0.06 | −0.00 | −0.40 | winning is barely better than stalling |
| Potential-based, γ0.997, c = 0 | +0.41 | −0.02 | −0.75 | stalling is free |
| **Potential-based, γ0.997, c = 0.001** | **+0.22** | **−0.35** | **−0.83** | **clear order: win ≫ stall ≫ die** |
| Potential-based, γ0.999, c = 0 | +0.74 | −0.26 | −0.91 | good, but long-horizon variance |

**The order still holds when a fight is lost.** Dying now costs −1. Stalling 1,000 more steps costs about
−0.05 − 0.32 = −0.37. So stalling still beats dying on purpose, and c never rewards dying early. The only thing c
changes is a preference for faster wins, which the discount already has.

### 2.3 Why γ = 0.997
- The expert wins in a median of **292 steps** (90 % within 381). A +1 at step 292 is worth **0.053 at γ0.99** but
  **0.42 at γ0.997**: about 8× more signal from the actual goal.
- 1/(1 − 0.997) = 333 steps, about one fight.
- The v0 worry about γ near 1 (§21: 26 % of the weight beyond the limit at 0.999) is gone, because v1 fights *end* at
  1350 steps.
- The same γ for every method, fixed now. 0.99 is **not** tried as an alternative on v1, to avoid tuning on results.

---

## 3. Observation (all values in [-1, 1]; nothing hidden from the game is exposed)
**Principle: the observation contains exactly what `expert.py` reads.** The expert wins 100 % using only these values,
so the observation is enough to play perfectly. That is the "Markov enough" check (sec. 6).

| Group | Values | Count |
|---|---|---|
| Player | x/W, y/H, HP/100, stamina/100, jugs/2, roll left (roll/21), invincible, roll direction rx, ry, roll queued (`roll_queued`/8), attack left (attack/18), drink left (drink/36), facing fx, fy | 14 |
| Boss | dx/W, dy/H, distance/diagonal (from the player), boss HP/120, phase 2 | 5 |
| Boss state | one-hot: idle, wind, release, attack, stagger | 5 |
| Attack kind | one-hot: slam, sweep, lunge (**all 0 while idle or staggered**) | 3 |
| Timers | wind progress (`1 − boss_timer/boss_timer_total` in "wind", else 0); release countdown (`boss_timer/total` in "release", else 0); stagger left (in "stagger", else 0) | 3 |
| Attack geometry | target relative to the player (tx − px)/W, (ty − py)/H; aim ax, ay; release start relative to the player (sx − px)/W, (sy − py)/H (0 while idle) | 6 |
| Boss extras | poise/3, `string_left`/3 | 2 |
| Match | time left = 1 − steps/1350 | 1 |
| **Total** | | **39** (v0: 29) |

**Never exposed:**
- `boss_hold`, `boss_release_at`, the RNG;
- the idle timer (the expert doesn't use it, and the next tell is visible when it starts);
- the wind progress beyond its honest definition.

`OBS_NAMES` lists these 39 names. `common.py` reads `N_OBS` from it, so the training code follows automatically.

---

## 4. Actions and API
- **The same 19 actions as v0** (idle, 8 moves, 8 slides, attack, heal), with frame skip 4. This keeps v0 and v1
  comparable.
- **Semantics** (from the game): heal starts a 36-frame drink; roll, attack and heal do nothing while drinking; a slide
  pressed during a slide is queued.
- **`info`:** `result`, `hp`, `boss_hp`, `frame`, `time_left`, `perfect_dodges` (this fight), `action_mask` (19
  booleans: does the press do anything now). The mask is for analysis and the no-op count (H2). The agents don't use it.
- `step()` after the end raises `RuntimeError`; an action outside 0-18 raises `ValueError`; so does `render()` or
  `step()` before `reset()`.
- `gym.register("BossFight-v1", entry_point="boss_env:BossFightEnv")`. The env has `version = "v1"`.
- The constructor takes `gamma=0.997` and `time_penalty=0.001`, and both go into the run JSON.

---

## 5. Run metadata and evaluation (training-code side, V1_PLAN step 5)
- The JSON stores the sha256 of `game.py` **and** `boss_env.py`, the env version, gamma, c, and the Python / torch /
  numpy / gymnasium versions.
- Each run saves the critic next to the actor (H10).
- The final test runs greedy **and** sampled actions on 100 test fights (200000+). The final paper numbers use fresh
  fights 600000+, used once.
- Report against the reference points:
  - random: 0 %;
  - the human-like script: 37 %;
  - the "habit" script: up to 86 % (the known limit: timing decides, reading the kind adds little);
  - the expert: 100 %.

  Use the IQM and bootstrap intervals over the runs.

---

## 6. Checks before any RL training
1. `check_env(BossFightEnv())` passes. `tests/test_game.py` passes.
2. **Reward identity:** on recorded fights, the sum of discounted rewards equals γ^(T−1)·B − c·Σγ^t (Φ terms cancel),
   to within 1e-9.
3. **Reward order** (this probe, done through the env): the expert's return > the staller's > random, at γ0.997,
   c = 0.001.
4. **Observation enough to play:** an `ExpertFromObs` that decodes the 39 values back into the fields the expert reads
   and runs the expert's logic must also win about 100 %. If it can't, a value is missing.
5. **No hidden leak:** over 1,000 tells, no observation value can predict `boss_hold` better than the wind progress
   alone does. Check: the correlation of each value with `boss_hold`, given the progress.
6. Speed: `bench.py` and the env random agent run at about 70k frames/s or more.

---

## 7. Open choices (default in bold)
- Time cost: **0.001** (or 0.002 if gate 2 shows stalling, documented if used).
- Gamma: **0.997** for all methods (fixed now).
- A2C optimizer: **RMSprop** (the SB3 default), since all v1 runs are new anyway.
- An optional poise term in Φ (a small shaping toward perfect dodges): **no**, kept simple. The stagger's ×2 damage
  already rewards perfect dodges through the HP terms.
