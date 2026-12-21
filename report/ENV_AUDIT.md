# Audit of the environment, reward, algorithms and claims (21 Dec 2026)

Audit only: no game, code, result or report file was changed. There were three loops:
1. the environment against the rules of the main RL benchmarks;
2. the math and code of the reward and the 4 algorithms, compared with CleanRL, Stable-Baselines3 and the papers;
3. the claims, novelty, robustness, learning dynamics and reproducibility.

All probe scripts and raw outputs are in `private/audit_probes_2026-12-21/`. Unless stated otherwise, the probes use
50 test fights (seeds 200000+) and these final checkpoints: PPO gamma 0.99 seed 4, PPO gamma 0.997 seeds 2 and 3,
A2C gamma 0.99 seed 3.

**References:**
- benchmarks: Atari/ALE (Machado et al. 2018), Procgen (Cobbe et al. 2020), Crafter (Hafner 2021), MinAtar, bsuite;
- algorithms: Mnih 2015, van Hasselt 2016, Mnih 2016, Schulman 2017, GAE 2016;
- theory and practice: reward shaping (Ng et al. 1999), time limits (Pardo et al. 2018), Andrychowicz et al. 2021,
  statistics (Agarwal et al. 2021).

**A note on my own tools:** the first robustness run had a bug in my script. The "faster boss" change stayed in the
worker processes, so later tests ran with it too. I re-ran it with one fresh process per test. Its base column now
matches the earlier fresh-fight re-test exactly. Only the re-run's numbers are used.

## All findings, from critical to low

Severity:
- **Critical:** a submitted or public claim is wrong, or the game doesn't test what it says it tests.
- **High:** it changes what the agents learn, or what a number means.
- **Medium:** hygiene and clarity that affect trust.
- **Low:** minor.

### Critical
- **C1. The agents avoid attacks by staying away, not by timed dodges.** The best PPO agents use timed dodges on 3 % of
  attacks or fewer, and 83-95 % of attacks miss because they are out of range.
- **C2. The game makes staying away easier than timing.** Rolling away works in a 20-37 frame window, but a timed dodge
  needs a 10-frame window. The boss picks its attack based on distance, and a slam started from far away can't reach.
- **C3. The "hidden" delay is visible.** "Wind-up with the timer at 0" always means a delay. Only its length is hidden.
- **C4. The time limit means different things in training and testing.** In training, surviving forever is worth only
  −0.1 (gamma 0.99) or −0.33 (gamma 0.997), while dying costs about −2. In testing, a timeout is a loss.
- **C5. The reward is not potential-based, so it changes what the best policy is.** It hides a per-step bonus for being
  ahead in HP, which cancels the time penalty on 56-69 % of PPO's steps.
- **C6. The submitted abstract and the public README make wrong claims:** "dodging at the right moment", the "hidden"
  delay, and "PPO is the only method that learns to dodge and win".
- **C7. Rounds 8 and 10 counted the same PPO runs twice.** Round 8's "failed" seed 0 is the same run that reached 88 %
  at 4M. Only 1 of 5 distinct gamma 0.997 runs failed.
- **C8. REPORT sec. 25 says "4 of 5 seeds beat every gamma 0.99 seed".** False: only one does.

### High
- **H1. Healing is free and pays reward:** it is instant, with no animation, earns +0.45 now and is lost later at a
  discount (+0.28 free at gamma 0.99). It is the source of the tank-and-heal style.
- **H2. Many presses do nothing.** 84-91 % of roll presses and 51-94 % of heal presses have no effect; heal is used as a
  second "idle".
- **H3. Evaluation choices change the numbers.** Greedy 94 % vs sampled 79 % (PPO seed 4). The best checkpoint looks
  4-14 points better on the eval fights than on the test fights. One agent on 100 fights has ±8 points of noise.
- **H4. Every fight starts in the same position.**
- **H5. One arena, one boss, no difficulty modes.**
- **H6. The gamma 0.99 vs 0.997 verdict depends on the statistic.** The mean favors 0.99 (−6); the median and IQM favor
  0.997 (+9-10). The permutation test gives p = 0.97, so there is no real difference.
- **H7. Results depend on where training stops (4M).** PPO starts winning between 1.4M and 3.1M steps, depending on the
  seed. The failed seed 3 shows no collapse.
- **H8. "Scripts that ignore attacks win at most 27 %" was measured on the tuning fights.** On fresh fights the best
  script wins 31 %.
- **H9. The hand-written dodger is brittle.** With observation noise of 0.05 it drops from 80 % to 0 %, while PPO goes
  from 80 % to 77 %.
- **H10. The PPO and A2C critics are never saved,** so the value functions can't be audited.
- **H11. Close prior work is not cited:** DSLE, SoulsGym, Najar 2026, Csereoka 2022.

### Medium
- **M1. Observation gaps:** the roll direction is missing, the "facing" inputs have no effect, and some inputs keep old
  values while the boss is idle.
- **M2. API edge cases:** `step()` after the fight ended keeps paying ±1, and `step(-1)` is treated as heal.
- **M3. Reproducibility metadata:** no pinned versions, and the run hash covers `game.py` but not `boss_env.py`.
- **M4. Not a registered env:** no `gym.make` and no version name.
- **M5. Statistics:** 5 runs and a plain mean (the recommendation is 10 runs and the IQM). No human score.
- **M6. "PPO equals the dodger (80 %)"** compares a 5-run mean with one noisy number.
- **M7. "A2C" uses Adam,** not the RMSprop of SB3 and the paper.
- **M8. DQN had more resources:** 11× the parameters and 6× the gradient steps of PPO. Say this in the paper; it makes
  the failure claim stronger.
- **M9. The REPORT status header is stale** (it says DQN was not rerun at 0.997).
- **M10. `first_win.py` is public** even though `.gitignore` lists it.
- **M11. "DQN wins no fights" is true only for the final agents.** The best checkpoints won up to 19 %.
- **M12. `plot.py` cuts every seed to the shortest CSV,** so a leftover short run truncates the chart.

### Low
- **L1. PPO differs from CleanRL in small details** (init, Adam eps, learning-rate annealing). I measured the init: it
  doesn't change the starting policy.
- **L2. DQN differs from CleanRL** in loss, buffer and target-update interval, all within published ranges. The Q-vs-
  return diagnostic doesn't bootstrap at the time limit.
- **L3. The score ranges overlap:** a timeout can score lower than a death.
- **L4. `run_all.sh` works only on Linux.**
- **L5. PPO trains 0.04 % more steps** than the other methods.

---

## Critical: details

### C1. The agents do not win by timed dodges: they win by staying out of range
Each boss attack has one hit check. I logged every check and sorted each attack into one of three outcomes. **Hit:**
the player was damaged. **I-frame dodge:** the player was in range but invincible, i.e. in the first 10 frames of a roll.
**Out of range:** the hit check never fired.

| Agent | Attacks | Hit | I-frame dodge | Out of range |
|---|---|---|---|---|
| Rule-based (reads the timer) | 753 | 6 % | 53 % | 40 % |
| PPO gamma 0.99 seed 4 (94 % test) | 461 | 14 % | 3 % | 83 % |
| PPO gamma 0.997 seed 2 (97 % test) | 788 | 5 % | <1 % | 95 % |
| A2C gamma 0.99 seed 3 | 1321 | 7 % | 1 % | 92 % |

The same numbers per attack type:

| Agent | Slam | Sweep | Lunge |
|---|---|---|---|
| Rule-based | hit 5 % / i-frame 58 % / out 37 % | hit 10 % / i-frame 59 % / out 31 % | out 100 % |
| PPO 0.99 s4 | hit 18 % / i-frame 2 % / out 80 % | hit 35 % / i-frame 12 % / out 54 % | out 99 % |
| PPO 0.997 s2 | hit 1 % / i-frame 1 % / out 98 % | hit 18 % / i-frame 1 % / out 82 % | out 96 % |

The best agents use invincibility frames on 3 % of attacks or fewer (at most 12 % of sweeps). They do roll, but they roll **away** (out of range),
not **through** the hit. For example, 94-98 % of the sweeps PPO avoided involved a roll, yet only 1-12 % were i-frame
dodges.

The abstract (`private/article.md` line 46) says the environment "isolates the core skill of action combat: reading
attacks and timing dodges". The README (line 4) says the agent must "dodge at the right moment". Measured: it reads
attacks, but avoids them by spacing, not by timing.

### C2. Why spacing wins: the escape window is 2-4x wider than the i-frame window
Times are in frames (60 per second). The player starts in contact with the boss (60 px), and 1 decision = 4 frames.

| Attack | Wind-up | Walk out of range | Slack | Roll out of range | Slack | I-frame window |
|---|---|---|---|---|---|---|
| Slam, phase 1 | 48 | 25 | +23 | 11 | +37 | 10 |
| Slam, phase 2 | 31 | 25 | +6 | 11 | +20 | 10 |
| Sweep, phase 1 | 40 | 35 | +5 | 15 | +25 | 10 |
| Sweep, phase 2 | 26 | 35 | **-9** | 15 | +11 | 10 |

A hidden delay adds 6-30 more frames to the wind-up, so every slack above gets bigger.

- **Rolling away at any point in a 20-37 frame window works.** An i-frame dodge must start within a 10-frame window,
  and 40 % of the time that window moves by an unknown amount (C3). So the easiest strategy is "roll or walk away early".
  The sweep in phase 2 is the only case where walking is too slow, which matches where PPO takes most of its hits
  (sweep: 18-35 %).
- **The player controls which attack comes.** The boss picks slam or sweep only when the player is closer than 170 px
  (`game.py` lines 195-208). Otherwise it picks slam 35 % / lunge 65 %, and the slam cannot move during its wind-up.
  PPO is far away at 64-71 % of the boss's choices (rule-based: 16 %). 64 % of the slams PPO faces start with the
  player already outside the slam radius. Those slams are free.
- **Lunge reach is 282 px** (228 px charge + 55 px hit radius). PPO's median distance at lunge start is 283-317 px, so
  about half of its lunges can't reach it at all. It sidesteps the rest without rolling (70-85 % of avoided lunges had
  no roll).
- Checked, and not a gap: **there is no fully safe distance.** A scripted kiter that never attacks dies in 77 / 100
  fresh fights, because lunges close the gap and corners trap it. A scripted "spacing only, no timed rolls" agent won
  0 / 100 (79 time limits). So spacing is necessary for the RL agents' style, but not enough on its own: PPO mixes
  spacing, roll-away on sweeps, and counter-attacks.

### C3. The "hidden" delay is visible: only its length is hidden
README line 77 says "this delay is hidden from the agent". REPORT sec. 1 says the same ("not in the observation").

How it actually works: with a delayed attack, the wind-up timer reaches 0 and the boss stays in "wind" during the hold
(`game.py` lines 221-222). Without a delay, the boss switches to "attack" on the frame the timer reaches 0. So
**"boss wind = 1 and time left = 0" appears only during a delay**. Measured: 872/872, 1370/1370, 1376/1376 and
4420/4420 such observations, for the four agents. The shortest hold (6 frames) is longer than a decision (4 frames), so
**every delayed attack is announced** at least one decision before its hit. Only the remaining length (6-30 frames,
0.1-0.5 s) is hidden.

The delay only hurts the timer-reading agent. Rule-based is hit on 14 % of delayed attacks vs 1 % on time. PPO 0.99 s4
is hit on 11 % delayed vs 17 % on time, and PPO 0.997 s2 on 3 % vs 6 %. For a spacing agent the delay is extra time,
not a trap.

### C4. Training and evaluation disagree about the time limit
- **In training**, the time limit is a cut, not an end: PPO and A2C bootstrap from the critic (`ppo.py:70`,
  `a2c.py:66`), and DQN only stores `terminated`. The observation has no "time left". For the learner, the fight never
  ends, and surviving costs only the time penalty: -0.001/(1-gamma) = **-0.10 (gamma 0.99) or -0.33 (gamma 0.997)**.
  Dying costs about **-2** (-1 death bonus, -1 for the HP lost).
- **In evaluation**, reaching the time limit counts as a loss.
- **Result:** "survive and never finish" is a strong local optimum. It is exactly PPO gamma 0.997 seed 3: 94 time
  limits out of 100, return -0.93, 58 rolls and 9 attacks per fight, and 0 % eval win rate for the whole run (report
  sec. 25). A higher gamma makes the gap between surviving and dying bigger, but only 1 of 5 distinct gamma 0.997 PPO runs
  never learned to win (round 8's seed 0 is the same run stopped at 3M, see C7). So this does not show that a higher
  gamma causes it.
- Pardo et al. (2018): if the time limit is part of the task, put the time left in the observation and treat the
  timeout as terminal. If it isn't, bootstrap, as done here. Here the evaluation treats it as part of the task (a
  timeout is a loss), so training and evaluation disagree.

**The math: the value of surviving forever.**
In training, truncation bootstraps (`ppo.py:70`, `a2c.py:66`, DQN stores only `terminated`). So the learner optimizes
an infinite-horizon discounted task. With C5, a policy that keeps a lead Φ forever with no risk is worth
**V_stall = Φ − c/(1 − γ)**:
- −0.10 at the start (Φ = 0) at gamma 0.99, and −0.33 at gamma 0.997;
- +0.40 with a 50-point lead at gamma 0.99.

A death is worth about −1 − (boss HP)/100. So in training, risky play is only worth it if its chance of death is small.
The test, however, scores any timeout as a loss.

**Why it hurts:** a run can converge to "dodge and never finish" (PPO 0.997 seed 3) and look reasonable to the learner.
Pardo et al. (2018) give two consistent options: put "time left" in the observation and treat the timeout as terminal,
or treat the timeout as a non-event. This code does the second in training and the first in evaluation.

### C5. The reward is not potential-based
Write the HP lead as Φ(s) = (player HP − boss HP) / 100. At the start Φ = 0. The per-step reward is

  r_t = Φ(s_{t+1}) − Φ(s_t) − c  (+1 on a win, −1 on a death),  with c = 0.001.

Ng et al. (1999) show that only a term of the form **γΦ(s') − Φ(s)** leaves the best policy unchanged. This reward uses
Φ(s') − Φ(s), so it differs by (1 − γ)Φ(s') at every step. Summing the discounted return exactly gives

  G = γ^T Φ_T + γ^(T−1) B + Σ_t γ^t [ (1 − γ) Φ_{t+1} − c ],  with B = +1 for a win, −1 for a death.

I checked this identity on 20 real PPO fights at both gammas: the largest error was 6.7e-16, so it is exact.

**What it means.** The agent effectively maximizes:
- a running reward of (1 − γ)Φ − c per step, i.e. being ahead in HP pays every step,
- a win payoff of 1 + γ·(player HP)/100,
- a death payoff of −1 − γ·(boss HP)/100.

The running reward is **positive whenever Φ > c/(1 − γ)**: a lead of 10 HP points at gamma 0.99, or 33 at gamma 0.997.
PPO 0.99 seed 4 has a lead above this threshold on **69 %** of its steps (gamma 0.99) and **56 %** (gamma 0.997).

**Why it hurts:**
- The time penalty was added "against hiding" (report sec. 14-16). Once the agent leads by 10 HP points, being ahead
  pays more per step than the time penalty costs, so the penalty no longer pushes it to finish. Only the +1 win, which
  is heavily discounted, does that.
- The task the agents optimize is not "win the fight". It is "win, and be ahead in HP for as long as possible on the
  way". This partly explains why "survive with a lead" is a stable local optimum (C4).

**Fix (needs retraining):**
- use the potential-based form γΦ(s') − Φ(s), with Φ = 0 at the end of a fight, so the best policy stays the best
  policy of the win/lose game;
- or raise the time penalty above (1 − γ)·max Φ (= 0.01 at gamma 0.99), which is 10× the current value.

### C6. Wrong claims in the submitted abstract and the public README
The camera-ready abstract is submitted, and the README is public: the GitHub `origin/main` is the same commit as local
`HEAD`, `72b562f`.

| Where | Text | What the data shows |
|---|---|---|
| Abstract, context | "reading an opponent's attacks and dodging at the right moment" | The agents avoid attacks by spacing, not by timing (C1) |
| Abstract, solution | the environment requires the agent "to read, dodge and counter-attack" | Reading and counter-attacking, yes. A dodge is not required: an A2C agent wins 74-85 % with about 3 rolls per fight |
| Abstract, results | PPO "is the only method that learns to dodge and win" | A2C runs also win (56 % and 54 % on fresh fights; seed 3 rolls 20 times per fight). PPO avoids 83-95 % of attacks by distance |
| README line 4 | "dodge at the right moment" | Same as C1 |
| README line 77 | the 40 % delay "is hidden from the agent" | Its start is always visible (C3) |
| README results | "PPO is the only method that learns to dodge and win" | Same as above |

### C7. Rounds 8 and 10 counted the same PPO runs twice
PPO is deterministic for a given seed. The round-10 PPO gamma 0.997 seeds 0-2 have the same first 3M steps as the
round-8 runs: **120 of 120 eval rows are identical**. The A2C runs differ because their settings changed. So round 8's
"failed" seed 0 (4 % at 3M) is the same run that reached 88 % at 4M.

Wrong because of this:
- REPORT sec. 25 ("Round 8 also had one PPO gamma 0.997 seed fail");
- the "new failure mode" reading of gamma 0.997.

Fixed in this file: C4 earlier said "2 of 8 runs". The truth is **1 of 5 distinct runs**.

Rounds 4, 5 and 6 (PPO seeds 0-2) are also the same runs at 1M / 3M / 4M (40/40 and 120/120 identical rows). REPORT
sec. 18 already states this for rounds 5-6.

### C8. A false sentence in REPORT sec. 25
"4 of 5 seeds are better than any gamma 0.99 seed (89-98 %)". The best gamma 0.99 seed reached 96 % on fresh fights,
and the gamma 0.997 seeds reached 89 / 91 / 98 / 0 / 93 %. **Only one seed (98 %) beats it.**

---

## High: details

### H1. Healing is free, instant and rewarded
- `HEAL_AMOUNT` 45 is applied in the same frame (`game.py` line 168), with no animation, no slower movement, and no
  window where the boss can punish it. Souls-like games make healing a commitment.
- The reward gives +0.45 for a full flask (player HP lost is negative). This is the root of the face-tank style (report
  sec. 22-23) and of A2C gamma 0.997 seed 1: 65 % heal actions, dead in 8 s.

**The math: free reward from healing.**
From C5: after a death, Φ_T = −(boss HP)/100, which does not depend on the player's HP. So **if the player dies
anyway, all its heals add exactly 0** to the undiscounted dense score. Discounting breaks this. The heal pays +0.45 now,
and the same 45 HP are lost k steps later, costing only 0.45·γ^k. That is a free 0.45·(1 − γ^k) for a heal that doesn't
change the outcome:
- +0.28 at k = 100 steps (6.7 s), gamma 0.99,
- +0.12 at gamma 0.997.

**Why it hurts:** the reward pays for "heal early, tank later". That matches the face-tank styles seen (report sec.
22-23), and it is stronger at the lower gamma.

### H2. Three actions often do nothing
| Agent | Heal presses at full HP (= idle) | Roll presses with no effect | Attack presses with no effect |
|---|---|---|---|
| PPO 0.99 s4 | 363 / 717 (51 %) | 954 / 1112 (86 %): 565 no stamina, 389 busy | 367 / 884 (42 %) |
| PPO 0.997 s2 | 2259 / 2402 (94 %) | 2813 / 3335 (84 %) | 584 / 1107 (53 %) |
| A2C 0.99 s3 | 2984 / 3582 (83 %) | 9656 / 10615 (91 %) | 2026 / 2977 (68 %) |

- A roll without stamina becomes a plain move in that direction.
- A press while busy is lost: there is no input buffer.
- Heal at full HP or with no flask does nothing.

The agents use "heal" as a second "idle". Fair to report: the real action set is smaller than 19, and the action
counts in the GIF and fight-stat tables include these no-ops. The roll count in `fight_stats.py` is correct: it counts
started rolls (line 33).

### H3. Evaluation choices change the numbers
- **Greedy vs sampled actions** (100 test fights):

  | Agent | Greedy | Sampled |
  |---|---|---|
  | PPO 0.99 s4 | 94 % | 79 % |
  | PPO 0.997 s2 | 97 % | 96 % |
  | A2C 0.99 s3 | 54 % | 47 % |
  | A2C 0.997 s2 | 74 % | 75 % |

  Report sec. 10 says sampled play gives similar numbers, but that was measured on the old game only. On the current
  game the gap reaches 15 points.
- **Best-checkpoint optimism:** the eval peak (picked on 20 fights) is 4-14 points above the same checkpoint's test
  score.

  | Method | Eval peak | Test of best | Test of final |
  |---|---|---|---|
  | PPO | 91 % | 86 % | 84 % |
  | A2C | 51 % | 37 % | 26 % |
  | DQN | 17 % | 9 % | 0 % |

  Main tables use final checkpoints on unseen fights, so they are not affected. Never quote an eval peak as a result.
- **100 test fights give a binomial standard error of about ±4 points at 80 %** (95 % interval about ±8). Differences
  under about 10 points between two single agents are noise.

### H4. Every fight starts the same way
All seeds give the same start state: player (180, 270), boss (760, 270), first attack after 72 frames. At 580 px the
boss's first choice is always slam (35 %) or lunge (65 %). Only the boss's random draws differ between fights. ALE added
sticky actions for exactly this reason (Machado 2018). The random attacks already prevent memorizing a fixed action
sequence, but there is no variety in start positions.

### H5. One arena, one boss, no difficulty modes
- Procgen and Crafter test generalization on unseen levels. This game has a single map and a single boss, and the
  train/test split only changes the boss's random draws.
- All difficulty constants are module globals in `game.py`, not constructor arguments. Two difficulties can't run in
  the same process, and a change applies to every env at once.

### H6. The gamma comparison depends on the statistic
PPO, final checkpoints, fresh fights: gamma 0.99 = 86 / 64 / 74 / 82 / 96, gamma 0.997 = 89 / 91 / 98 / 0 / 93.

| Statistic | 0.99 | 0.997 | Favors |
|---|---|---|---|
| Mean | 80.4 | 74.2 | 0.99 (−6.2) |
| Median | 82 | 91 | 0.997 (+9) |
| IQM (middle 3 of 5) | 81 | 91 | 0.997 (+10) |
| Probability a 0.997 run beats a 0.99 run | | 0.68 | 0.997 |
| Exact permutation test on the mean | | p = 0.97 | none |

**Why it hurts:** report sec. 25 says "gamma 0.99 is more reliable" and "does not raise the mean". The second is true,
but it is the only statistic that favors 0.99, and only because of one failed seed. The honest statement is: **no
detectable difference with 5 runs; 0.997 has higher typical runs and one failure.** Overlapping 95 % intervals are not
a test either.

Agarwal et al. (2021) recommend the IQM and the probability of improvement, and say percentile bootstrap intervals are
too narrow with few runs. With 5 runs, "IQM" is the middle 3, so it is also fragile.

### H7. The results depend on where training stops (4M)
PPO's first sustained wins (eval average of 25 % or more) appear between **1.4M and 3.1M** steps, depending on the seed
(table in LD1). A 3M cutoff made an 88 % run look like a failure (C7).

PPO 0.997 seed 3 found an occasional win at 0.98M but never learned from it. Its training signals stay normal (entropy
1.8-2.0, KL about 0.006, clip fraction 0.08-0.10), so there is no collapse. It may be a slow run, not a failure mode.

**Why it hurts:** the final win rates partly measure *when* each seed starts winning. A longer budget could change the
gamma 0.997 mean.

### H8. The abstract's "scripts that ignore attacks win at most 27 %" was measured on the tuning fights
| Face-tank heal threshold | 0.3 | 0.4 | 0.45-0.7 | 0.8 |
|---|---|---|---|---|
| Test fights (200000+, used for tuning) | 0 % | 3 % | 27 % | 24 % |
| **Fresh fights (500000+)** | 0 % | 4 % | **31 %** | 27 % |

The blind roller wins 3 % and the roll spammer 0 % on both. Only 3 script families were tried. An RL agent that hardly
dodges (A2C gamma 0.997 seed 2) wins 74-85 %, so the scripts' ceiling is not a ceiling for non-dodging play.

### H9. The hand-written dodger is very brittle
With observation noise of 0.05 it drops from **80 % to 0 %**, while PPO gamma 0.99 goes from 80 % to 77 % (RB1). Its
fixed timer thresholds stop matching. With random start positions it gets 72 %, and with a faster boss 64 %.

**Why it hurts:** "PPO matches the hand-written dodger (80 %)" holds only without noise. Under small changes PPO is
far better. That is a stronger result, and it is worth saying.

### H10. The critic network is never saved
`RunLog.evaluate` and `finish` save only the actor (`common.py:95-97`). The PPO and A2C value functions are gone after
training, so they can't be checked: whether V(s) predicts the real returns, or what the failed seed's critic believed.
DQN's Q-network is saved and was checked (report sec. 19).

### H11. Close prior work is not cited
DSLE (AIIDE 2026), SoulsGym, Csereoka et al. 2022 and Najar 2026 are missing from the abstract, README and REPORT
(table in N1). The claim has to be "a fast, reproducible, state-based testbed", not "the first boss-fight
environment". Their DQN results (0 % end-to-end) support this project's DQN result, so citing them helps.

---

## Medium: details

### M1. Observation details
- **Roll direction (`rx, ry`) is not observed.** During a roll the agent sees "facing", but facing follows the move
  input and differs from the roll direction in 32-33 % of roll frames (PPO 0.99 s4: 1062 / 3318; PPO 0.997 s2:
  3662 / 10962).
- **Facing x / y have no effect for the env agent.** Facing is used only to set the roll direction (`game.py:163`), and
  every roll action sets it on the same frame (`game.py:142`). Attacks hit in a full circle (`game.py:179`) with no
  facing check. So obs 27-28 are dead inputs.
- **Stale inputs while the boss is idle:** "kind", "aim" and "lunge target" still show the previous attack.

### M2. API edge cases
| Case | Behavior |
|---|---|
| `step()` after the fight ended | Keeps returning the end bonus every call (-1.001 after a death, +0.999 after a win); `terminated` stays True; the step counter grows |
| `step(-1)` | Accepted and treated as heal (Python negative indexing) |
| `step(19)` | IndexError |
| `render()` or `step()` before `reset()` | TypeError / AttributeError with no clear message |

Gymnasium leaves "step after end" undefined, so this is allowed, but a benchmark should raise an error.

### M3. Reproducibility metadata
- `requirements.txt` pins no versions. The current venv: Python 3.12.13, torch 2.15.0+cpu, numpy 2.5.5,
  gymnasium 1.4.0, pygame 2.6.1.
- The run JSON hashes only `game.py` (`common.py:109`). `boss_env.py` holds the reward, observation, action table,
  frame skip and time limit, and a change there would not change the hash. No library versions are stored.

### M4. Not a registered env
There is no `gym.register("...-v0")`: `env.spec` is None and `gym.make` can't create it, and there is no version
number for the paper to cite.

### M5. Statistics
- 5 runs per method, the plain mean, and a percentile bootstrap over runs. Agarwal et al. (2021) recommend at least 10
  runs, the IQM (mean of the middle 50 % of runs), and note that percentile bootstrap intervals are too narrow with few
  runs.
- No human score, so no "human-normalized" number.

### M6. Comparisons with a single agent
The rule-based agent is one deterministic agent tested on 100 fights. Its 80 % has a binomial 95 % half-width of
**±7.8 points**: ±9.8 at 50 %, ±4.3 at 95 %. "PPO's mean (80 %) equals the dodger (80 %)" (report sec. 24) compares a
mean over 5 runs with one noisy number. Say "comparable", not "equal".

### M7. A2C uses Adam
`a2c.py:129` uses Adam (eps 1e-8). The SB3 default is RMSprop (`use_rms_prop=True`, `rms_prop_eps=1e-5`), and its docs
recommend `RMSpropTFLike` to match the original A2C. Mnih et al. (2016) used shared RMSprop. Everything else matches
SB3: lr 7e-4, n_steps 5, λ = 1, entropy 0.0, value coef 0.5, grad clip 0.5, no advantage normalization. The run uses
8 envs, vs 16 actor threads in the paper.

**Why it hurts:** the results are for "A2C with Adam". Write that in the paper, or switch to RMSprop before more A2C
runs.

### M8. Unequal capacity and compute, in DQN's favor
| Per 4M env steps | DQN | PPO | A2C |
|---|---|---|---|
| Parameters | 78,355 (256×256 ReLU) | 7,315 actor + 6,145 critic (64×64 tanh) | same as PPO |
| Gradient steps | 997,500 × batch 128 | 156,240 × batch 256 | 100,000 × batch 40 |
| Samples seen per env step | 32 | 10 | 1 |

The same number of env steps is the standard fairness axis, and the network sizes follow each method's usual choice
(CleanRL DQN uses 120-84, SB3/CleanRL PPO 64-64). But the paper should say it: **DQN failed with about 11× the
parameters and 6× the gradient steps of PPO.** That makes the failure claim stronger, not weaker.

### M9. The REPORT status header is stale
REPORT line 13: "DQN / Double DQN were not rerun with 0.997, so the fair 4-method table stays round 6". Sec. 25 now
covers DQN and Double DQN at 0.997.

### M10. `first_win.py` is public by mistake
`.gitignore` line 23 lists `implementation/analysis/first_win.py`, but the file was committed before that rule, so git
keeps tracking it. It is in the public repo.

### M11. "DQN and Double DQN win no fights" (abstract)
True for the final checkpoints only. Their best checkpoints won up to 17-19 % of fresh fights (report sec. 23, 25).
Write "the final DQN agents win no fights".

### M12. `plot.py` cuts every seed to the shortest CSV
`read_runs` uses `n = min(len(rows))` over all `results/<algo>/seed*.csv`. One leftover short run silently truncates the
whole chart. Right now the local `implementation/results/*/seed0.csv` are 50k-step test runs, so `python plot.py` would
plot only the first 50k steps.

---

## Low: details

### L1. PPO vs CleanRL
| Detail | This code | CleanRL `ppo.py` | Matters? |
|---|---|---|---|
| Weight init | PyTorch default | orthogonal, std √2 (hidden), 0.01 (actor out), 1.0 (critic out) | Measured: starting entropy 2.936 vs 2.944 (uniform 2.944), so no. Andrychowicz et al. (2021) found the small last-layer init helps final performance, so this is a small risk |
| Adam eps | 1e-8 | 1e-5 | Small |
| Learning rate | constant 3e-4 | annealed to 0 (2.5e-4) | Small. SB3 also uses a constant rate |
| Value clipping | no | yes | No: Andrychowicz et al. found it doesn't help |
| Truncation | bootstraps from the critic | treated as terminal (`next_done = terminations or truncations`) | **This code is the more correct one** (SB3 and Pardo do the same), but see C4 |
| Rollout | 8 envs × 256 steps, 10 epochs, minibatch 256 | 4 × 128, 4 epochs, 4 minibatches | Within the usual ranges (these are SB3's PPO defaults) |

### L2. DQN vs CleanRL
- **Same as CleanRL:** the TD target `r + γ(1 − terminated) max Q_target(s')`, storing the real final observation and
  only `terminated` (truncation bootstraps), lr 2.5e-4, batch 128, hard target copy.
- **Different, but within published ranges:**
  - Huber loss instead of MSE (the same here, since |TD error| is mostly < 1);
  - buffer 200k instead of 10k;
  - target update every 2,000 env steps instead of 500;
  - epsilon decays over 20 % of training instead of 50 %;
  - gradient clip 10 (the SB3 value).
- `q_vs_return` (`dqn.py:106`) compares the predicted Q, which bootstraps at the time limit, with a real discounted
  return that stops at the time limit. This is biased only for fights that reach 90 s, which is rare for DQN.

### L3. The score ranges overlap
Undiscounted scores with c = 0.001 and T = the number of steps:

| Outcome | Score | Range |
|---|---|---|
| Win | 1 + HP/100 − cT | about −0.34 to 2 |
| Death | −1 − boss/100 − cT | about −3.35 to −1 |
| Timeout | (HP − boss)/100 − 1.35 | −2.35 to −0.35 |

A win is always worth at least a timeout. But a timeout can score below a death: dying early with the boss nearly dead
beats timing out when behind. For example, dying at step 100 with the boss at 10 scores −1.2, while timing out at
HP 20 vs boss 100 scores −2.15. Rare in practice, but the return does not rank outcomes the way the win rate does.

### L4. `run_all.sh` works only on Linux
It hardcodes `PY=../.venv/bin/python`, so it fails on Windows (checked on the fresh clone). The README gives only the
bash command.

### L5. PPO trains slightly longer
Rollouts come in blocks of 8 × 256 = 2,048 steps, so PPO runs 4,001,792 steps vs 4,000,000 for the other methods
(+0.04 %). Negligible, but "same budget" is not literally exact.

---

## Supporting measurements

### N1. Novelty: related work to cite and how this project differs
| Work | Environment | Algorithms and result |
|---|---|---|
| **DSLE** (Gezgin, O'Connor, Goodwin, Parker; AIIDE 2026; arXiv 2608.09902, Aug 2026) | all 22 bosses of *Dark Souls: Remastered*, containerized, Gymnasium-style; the real game, real time, pixel input | PPO and DQN from pixels show "no measurable learning" (at most 0.33 % wins, on the tutorial boss only); an expert system and an evolutionary baseline beat the first boss (63 % / 43 %) |
| **Najar 2026** (ICLR 2026 Lifelong Agent workshop; arXiv 2601.17923) | *Dark Souls III*, Iudex Gundyr; state read from game memory, real time | composed DQN skills win 44 %; **end-to-end DQN 0 %** |
| **Csereoka et al. 2022** (*Mathematics* 10(22) 4363) | *Dark Souls III*, Gym-like; the real game, RGB frames, frame skip 4 | DQN and DRQN; first wins after about 900-1650 episodes |
| **SoulsGym** (amacati, GitHub, MIT) | *Dark Souls III* / Elden Ring through game-memory access; state observations; the README says it is nondeterministic (no reproducible seeds) | Iudex Gundyr "solved with a 45 % winrate" |

**What this project adds** (all supported by the code and measurements):
- it runs without the game: headless, no game license, about 5,900× real time on one core;
- it is deterministic with seeds (checked in part 1, and bit-identical on a fresh clone);
- the attack type and wind-up progress are in the observation;
- the 4 algorithms are written from scratch, with 5 seeds each and fresh test fights.

**Supporting result:** "DQN fails" agrees with DSLE and with Najar's end-to-end DQN (0 %). That strengthens the
abstract's value-based claim, and the paper should cite it.

**Not new:** a Gymnasium boss-fight environment as such (DSLE, SoulsGym). The claim has to be "a fast, reproducible,
state-based testbed", not "the first boss-fight environment".

### RB1. Robustness of the current agents (100 fresh fights each)
| Agent | Base | Sticky actions 0.25 | Obs noise 0.05 | Random start | Boss wind-ups ×0.85 |
|---|---|---|---|---|---|
| Rule-based dodger | 80 % | 84 % | **0 %** | 72 % | 64 % |
| PPO gamma 0.99 (mean of 5) | 80 % | 77 % | 77 % | 78 % | 79 % |
| PPO gamma 0.997 (mean of 5) | 74 % | 72 % | 76 % | 70 % | 70 % |
| A2C gamma 0.99 (mean of 5) | 26 % | 27 % | 25 % | 19 % | 18 % |

Per run, PPO gamma 0.99 ranges 49-96 % under every change. PPO 0.997 seed 3 stays at 0 % (80-97 timeouts). A2C seed 1
keeps timing out (82-97 of 100).

**Reading:**
- PPO is robust: its mean drops 4 points at most.
- A2C loses about a third of its wins with random starts or a faster boss.
- The hand-written baseline fails completely under small noise, because its fixed timer thresholds stop matching.

### LD1. Learning dynamics
| Run | First eval win | Eval average reaches 25 % |
|---|---|---|
| PPO gamma 0.99 seeds 0-4 | 0.78 / 2.80 / 1.78 / 2.18 / 2.43M | 2.08 / 3.00 / 3.10 / 2.63 / 2.78M |
| PPO gamma 0.997 seeds 0-4 | 2.15 / 1.28 / 1.13 / 0.98 / 1.78M | 3.08 / 1.75 / 1.43 / never / 2.25M |

- The training signals of the failed seed 3 look like those of the good seeds before they found wins (see the table
  below). It is not a collapse. It found an occasional win at 0.98M but never learned from it.
- The value loss rises about 10× once a run starts winning, because the returns become two-peaked (+1 / −1). Runs
  that never win keep a very low value loss (about 0.001): the critic is right about a policy that never wins.
- Rounds 4, 5 and 6 (PPO, seeds 0-2) and rounds 8 and 10 (PPO gamma 0.997, seeds 0-2) are the **same runs** at
  different budgets, since PPO is deterministic. Rounds 4-6 are already documented in REPORT sec. 18, but rounds 8 and
  10 are not.

Training signals (eval win rate, entropy, KL, value loss) at 0.4M / 2.0M / 4.0M:

| Run | 0.4M | 2.0M | 4.0M |
|---|---|---|---|
| PPO 0.997 seed 3 | 0 %, 1.87, 0.006, 0.001 | 0 %, 1.95, 0.007, 0.001 | 0 %, 2.05, 0.006, 0.001 |
| PPO 0.997 seed 2 | 0 %, 1.77, 0.006, 0.000 | 15 %, 1.71, 0.006, 0.010 | 100 %, 1.40, 0.006, 0.009 |

### RP1. Reproducibility on a fresh clone of the public repo
| README command | Result |
|---|---|
| `python boss_env.py` | check_env OK; random agent 0 %, mean return −2.15 |
| `python baselines.py` | rule-based 85 % on the test fights (matches the report) |
| `python ppo.py / a2c.py / dqn.py [--double] --seed 0 --steps 50000` | all run. A2C, DQN and Double DQN CSVs are **bit-identical** to the earlier local runs, diagnostics included. PPO is identical on every shared row (the local reference ran 53,248 steps instead of 51,200) |
| `python plot.py` | works |
| `python record.py checkpoints/ppo_seed0_best.pt` | works |
| `bash run_all.sh` | fails on Windows (item 14); fine on Linux |

**Other checks:**
- Authorship: all 3 commits are by `cad0m`, and no tracked file carries stray tool or credit text.
- Every figure and data path named in the README and REPORT exists.
- The README results table matches the data.
- The REPORT tables for rounds 6, 8, 9 and 10 match the JSONs (spot-checked).

**Not done:**
- A fresh `pip install -r requirements.txt` into a new venv. It installs packages, so it needs your OK first. The clone
  ran with the existing venv.
- A sentence-by-sentence check of REPORT sec. 1-17 (the older rounds). Only spot-checked.

---

## Checked and correct (no problem found)

**Environment**

- **Determinism:** same seed and same actions give an identical trajectory. `reset(seed=k)` repeats the fight, and
  `reset()` gives a new one.
- **Disjoint seeds:** training envs use seed*1000+i, eval 100000+, test 200000+, DQN Q-check 300000+, fresh 500000+.
- **Time-limit bootstrap** is implemented correctly for the code's own choice (C4 is about the choice, not a bug).
- **Overkill:** HP is clamped to 0 before the reward is computed, so overkill does not inflate the reward.
- **Observation bounds:** all observations stay within [-1, 1] by construction, and no feature is constant (std > 0.01
  for every policy).
- **Decision rate:** the 10-frame i-frame window spans at least 2 decisions, so timed dodges are possible.
- **Speed:** about 89,000 env steps/s on one core.
- **No trivial safe zone:** see C2.

**Algorithms and code**

- **GAE recursion:** with the "done after step t" convention (`ppo.py:88-95`), the time-limit bootstrap is added once
  (`reward += γV(s_T)`, done = 1, so δ = r + γV(s_T) − V(s)). This matches SB3.
- **Returns:** returns = advantages + values, so the value target is the λ-return.
- **PPO loss:** advantages are normalized per minibatch (as in CleanRL). The clipped objective takes the min of ratio·A
  and clip(ratio)·A. The KL is the unbiased k3 estimator (r − 1) − log r, computed before the step, as in CleanRL.
  Actor and critic share one gradient clip, as in CleanRL.
- **No buffer aliasing:** the rollout copies observations into the buffer before the env arrays change.
- **Double DQN target:** the online network picks the action and the target network scores it (van Hasselt 2016).
- **Epsilon** is linear and starts after the 10k random steps. **Evaluation** is greedy, with no exploration noise.
- **Seeding:** torch and numpy are seeded with one thread per run. The Python `random` module is not seeded but is
  unused (the game has its own `Random`).

**Reproducibility and repo**

- A clean clone of the public repo runs every README command except `run_all.sh` on Windows (L4).
- Its 50k-step training runs are bit-identical to the local runs (RP1).
- Authorship: all commits are by `cad0m`, and no tracked file carries stray tool or credit text.
- Every figure and data path named in the README and REPORT exists.
- The README results table and the REPORT tables for rounds 6, 8, 9 and 10 match the JSONs (spot-checked).
- PPO is robust to sticky actions, observation noise, random starts and a faster boss: its mean drops 4 points at
  most (RB1).

---

## Pass/fail criteria to fix before changing the game
The current game measured on fresh fights is the baseline. Every proposed fix must be checked against these criteria
with scripted agents **before** any RL training, and on fresh fights only:

| Check | Current game | Target |
|---|---|---|
| Random agent | 0 % | 0 % |
| Face-tank script (best heal threshold) | 31 % | at most 10 % |
| Blind roller / roll spammer | 3 % / 0 % | at most 5 % |
| Kiter (never attacks) | 0 % wins, 23 % timeouts | 0 % wins |
| Spacing-only poker (no timed rolls) | 0 % | at most 10 % |
| Rule-based dodger (timed rolls) | 80 % | at least 70 % |
| Rule-based under obs noise 0.05 | 0 % | report it; don't tune for it |
| Share of attacks avoided by i-frames, rule-based | 53 % | stays high |
| Share of attacks avoided by i-frames, PPO | at most 3 % | to be measured after retraining (the real goal of C1) |

Fix these thresholds before any change, so the game isn't tuned until the numbers look good. Use a new set of fresh
fights (e.g. seeds 600000+) for the final check, since 500000+ has now been looked at many times.

---

## What to do, by cost
**Environment**

**No retraining (text and metadata only):**
1. Reword the claims (C1, C3) in the README, REPORT and abstract. For example: "the agent must read telegraphed
   attacks and avoid them; the best agents learn to keep their distance and roll away from sweeps rather than through
   them". Also: "the length of 40 % of wind-ups is hidden; their start is visible".
2. Report the greedy/sampled gap and best-checkpoint optimism (H3), and the no-op actions (H2).
3. Hash `boss_env.py` too, store library versions in the JSON, pin `requirements.txt` (M3), and register
   `BossFight-v0` (M4).
4. Make `step()` after the end raise an error, and validate the action (M2).

**Needs a game change and retraining (discuss first; it changes the task):**
5. **Make timing necessary (C1/C2).** Options:
   - pick attacks independent of distance,
   - let the slam track the player during its wind-up,
   - shorten the wind-ups or slow the player so the escape slack is less than the i-frame window.

   Check any change with scripted agents first, like sec. 8 of the report: the rule-based agent should win and the
   spacing-only script should not.
6. Give healing a commitment (H1): e.g. 30 frames busy with slower movement.
7. **Time limit (C4):** add "time left" to the observation and give a timeout penalty, or keep the time limit out of
   the evaluation's definition of failure.
8. **Variety (H4/H5):** random start positions, and a few difficulty presets passed to the constructor.
9. **Statistics (M5):** 10 runs and the IQM, and record a human score (about 20 fights with `play.py`).

**Reward, algorithms and claims**

**Text only (no retraining):**
- Fix sec. 25's verdict (H6) and sec. 24's "equals the dodger" (M6).
- State A2C = Adam (M7) and the capacity/compute table (M8).
- Add C5, C4 and H1 as known reward properties.

**Needs retraining (discuss first):**
- the potential-based reward or a larger time penalty (C5);
- a consistent time-limit treatment (C4);
- RMSprop for A2C (M7);
- the orthogonal init (L1).

**Claims and repo (from loop 3), text only:**
- Fix C6, C8, M9 and M11.
- Count each PPO run once (C7).
- Cite the prior work (H11).
- Report the 31 % script ceiling on fresh fights (H8) and the dodger's brittleness (H9).
- Stop tracking `first_win.py` (M10).
- Make `plot.py` warn about runs of different lengths (M12).

**Needs retraining:** save the critic (H10), and consider a longer budget, or report the start-of-winning step per
seed (H7).

---

## Not checked
- A fresh `pip install -r requirements.txt` into a new venv. It installs packages, so it needs your OK first. The
  clone test used the existing venv.
- A sentence-by-sentence check of REPORT sec. 1-17 (the older rounds). Only spot-checked.
- The full text of the related-work papers. Only their abstract and README pages were read.
