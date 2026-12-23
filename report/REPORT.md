# Experiment report: Souls-like boss fight, DQN / Double DQN / A2C / PPO

The single source of truth for results, problems, diagnoses and fixes. Every number here comes from a file
listed in section 11. Written 19 Dec 2026. Authors: Ayoub Erraouy, Hamza El Kaoui, Pr Badr Hirchoua.

**Status (19 Dec 2026):** round 6 done = the fair comparison on the frozen game (hash `46e82d0e76a0`): 4 methods x
3 seeds x 4M steps, same settings (section 18). Test win rate, final checkpoints: PPO 89 / 71 / 87 %, A2C 49 / 0 / 20 %,
DQN 0 / 0 / 0 %, Double DQN 0 / 0 / 0 %. Rule-based 85 %, random 0 %. Sections 12-17 are earlier, partial rounds.
Section 19: why DQN / A2C fail (no code bug found). Section 20: round 7, A2C with normalized advantages + entropy
0.01: final 0 / 0 / 48 %, not better than round 6 (hypothesis not confirmed). `a2c.py` defaults = round 6 again;
rounds 7-8 use `--entropy-coef 0.01 --normalize-adv`. Section 21: gamma analysis (no training). Section 22: round 8,
gamma 0.997 for PPO and A2C only (3 seeds x 3M): PPO final 4 / 90 / 85 %, A2C final 43 / 37 / 44 % (all 3 seeds learn,
but as a face-tank). DQN / Double DQN were not rerun with 0.997, so the fair 4-method table stays round 6.
Section 23: final audit (independent reviewer): re-test of every agent on 100 fresh fights (conclusions unchanged),
timer ablation, reward note, limitations. Data of every round: `report/data/<round>/` (CSV + JSON, no checkpoints).
Section 24: two more seeds for PPO and A2C (5 runs): PPO 64-96 % on fresh fights (mean 80 %), A2C 0-56 % (mean 26 %).
Section 25: round 10, 5 seeds for every method at gamma 0.99 (DQN / Double DQN 0 % on all 10 runs) and all 4 methods at
gamma 0.997 (PPO mean 74 %, A2C 28 %, DQN / Double DQN 0 %): same ranking, gamma 0.997 does not raise the means.
Section 26: the v1 rules (one answer per attack) and their audit. Sections 1-25 are all v0.
**Status of v1 (22 Dec 2026), full fight, 8M steps, mean test wins of the last checkpoints** (section 36): PPO 96.2 %, Munchausen DQN 82.8 %,
A2C with an entropy bonus and normalized advantages 64.8 %, **DQN 30.6 %, Double DQN 23.0 %** (raw inputs),
standard A2C 11.4 % (5 seeds each). With our input scaling DQN and Double DQN won only 0-1 % (sections 33-35).

---

## 0. The story
1. Round 1 (old, easier game): PPO is the only stable learner; DQN collapses after peaking; A2C barely learns.
2. Diagnosis: DQN's Q-values sit far above the return it really gets (over-estimation); Double DQN reduces it.
3. Diagnosis: A2C's entropy bonus (0.01) was ~10x its policy loss, so its policy stayed random.
4. Literature check: A2C entropy 0.01 was the only value with no published source (SB3 default 0.0).
5. Round 2 (A2C entropy 0.0): A2C wins 100 % on all 3 seeds.
6. But A2C wins by **never dodging**: it trades hits and drinks flasks. A 4-line script that never dodges wins 100 %.
7. So the game, as is, does not require reading attacks, which is the core claim of the abstract.
8. Balance study with scripted agents: boss damage x2 + roll cost 20 + 2 flasks makes reading the timer necessary.
9. Game fixed (damage x2, 2 flasks, roll cost kept 25, phase-2 combos 0.25) and time penalty 0.001 against hiding (sec. 9-16).
10. PPO needs ~2-2.5M steps on this game (rounds 4-5). Round 6, the fair comparison (4 methods x 3 seeds x 4M):
    PPO 89 / 71 / 87 %, A2C 49 / 0 / 20 %, DQN and Double DQN 0 % (sec. 18).
11. Why: DQN's action gap is far smaller than its Q error; A2C's policy collapses early (sec. 19). Fixing A2C's entropy
    scale changes its style, not its results (sec. 20).
12. gamma 0.997 (PPO and A2C only, 3M): PPO 4 / 90 / 85 %, A2C 43 / 37 / 44 % as a face-tank (sec. 21-22).
13. Audit: same conclusions on 100 fresh fights; the best PPO seems to keep its distance more than it times rolls (sec. 23).
14. Five seeds for every method, at gamma 0.99 and 0.997: PPO 80 % / 74 %, A2C 26 % / 28 %, DQN and Double DQN 0 % at
    both (fresh fights, means of final checkpoints). One PPO gamma 0.997 seed only survives to the time limit (sec. 24-25).

---

## 1. Setup (same for every method within a round; values that changed between rounds are marked)
| Item | Value |
|---|---|
| Environment | `BossFightEnv`: 29 observation values in [-1, 1], 19 discrete actions, frame skip 4 (15 steps/s), 1350-step limit (90 s) |
| Observation | includes the wind-up timer (obs 17-18) = the "wind-up progress" of the abstract |
| Reward | (boss HP lost - player HP lost) / 100 per step, +1 win, -1 death, - time_penalty per step. Player HP lost is negative when drinking a flask, so **healing is rewarded** (+0.45 for a full flask, sec. 23) |
| Time penalty | 0 in rounds 1-3, 0.001 from round 4 (sec. 14-16) |
| Hidden difficulty | 40 % of boss attacks are delayed by 0.1-0.5 s after the telegraph (not in the observation) |
| Methods | DQN, Double DQN (`dqn.py --double`), PPO (`ppo.py`), A2C (`a2c.py`), from scratch in PyTorch |
| Budget | seeds 0, 1, 2 (0-4 in rounds 9-10); 1M env steps per run in rounds 1-4, 3M in rounds 5 and 8, 4M in rounds 6-7 and 9-10 |
| Gamma | 0.99 for every method, except round 8 (0.997, PPO and A2C only) and round 10 part 2 (0.997, all 4 methods) |
| Evaluation during training | every 25k steps, 20 fixed fights (seeds 100000-100019), greedy actions |
| Final test | best and final checkpoint on 100 fights never used for training (seeds 200000-200099). These fights were also used for game balancing and the gamma analysis, so every agent was re-tested on 100 fresh fights (seeds 500000+, sec. 23) |
| Baselines | random agent, rule-based agent (rolls just before the hit lands, reads the timer) |
| Hyperparameters | the `settings` of every run's JSON (`report/data/<round>/<algo>/seed<k>.json`); literature sources in sec. 4.5 |

---

## 2. History before round 1
| Date | What | Result | Status |
|---|---|---|---|
| 13 Dec | smoke test, 1 seed, short budgets | rule-based 99-100 %, DQN 95 % at 25k then 0 %, Double DQN 100 % then 85 % | older game version, not valid |
| 16 Dec | timer hidden (obs 17-18 = 0), 3 seeds, 1M | best eval: DQN 45/85/90 %, DDQN 95/60/90 %, A2C 5/55/65 %, PPO 100/10/35 %; last eval: DQN 10/10/0, DDQN 0, A2C 0, PPO 100/10/0 | variant removed on 19 Dec; data in `private/old_results_2026-12-19/results/*_notimer` |
| 19 Dec | rule-based stamina check, 100 fights | stamina below the roll cost on 25 % of steps, min stamina ~5 %, 83 % wins | stamina already limits dodging; do not nerf it |
| 19 Dec | decision | keep the timer (matches the accepted abstract), time_penalty 0 for all | applied |

---

## 3. Round 1 (19 Dec, A2C entropy 0.01)
![Round 1 learning curves](figures/round1_learning_curves.png)

**Test results** (100 unseen fights per seed; best checkpoint / final checkpoint):
| Method | Seed 0 | Seed 1 | Seed 2 | Mean best -> final |
|---|---|---|---|---|
| Random | — | — | — | 0 % |
| Rule-based (round 1: seeds 100000+, 3 x 100 fights) | 90 % | 85 % | 90 % | 88 % |
| DQN | 83 / 0 % | 59 / 0 % | 77 / 0 % | 73 -> 0 % |
| Double DQN | 98 / 53 % | 54 / 64 % | 71 / 0 % | 74 -> 39 % |
| A2C | 100 / 0 % | 0 / 0 % | 17 / 0 % | 39 -> 0 % |
| PPO | 99 / 99 % | 96 / 96 % | 41 / 1 % | 79 -> 65 % |

**Selection bias** of the best checkpoint (picked on 20 eval fights, tested on 100 new ones):
DQN 70->83, 65->59, 80->77 % · Double DQN 100->98, 70->54, 85->71 % · A2C 100->100, 0->0, 10->17 % · PPO 100->99, 100->96, 35->41 %.
Gap up to 16 points: report the test numbers, never the best eval number.

---

## 4. Diagnosis of round 1

### 4.1 DQN: Q-value over-estimation (measured on saved checkpoints, 10 greedy fights each)
A fight pays at most about +2 (all boss HP + win), about +3 from a state with flasks left.
| Method | Seed | Checkpoint | Mean predicted Q | Real discounted return | States with Q > 3 (impossible) | Wins /10 |
|---|---|---|---|---|---|---|
| DQN | 0 | 250k / 500k / 750k / 1M | 5.54 / 8.82 / 6.52 / 4.92 | +0.02 / -0.64 / -0.37 / -0.66 | 99 / 100 / 100 / 100 % | 5 / 0 / 0 / 0 |
| DQN | 1 | 250k / 500k / 750k / 1M | 5.75 / 16.36 / 11.39 / 5.71 | -0.35 / -0.57 / -0.44 / -0.35 | 70 / 100 / 100 / 100 % | 1 / 0 / 0 / 0 |
| DQN | 2 | 250k / 500k / 750k / 1M | 6.69 / 14.75 / 9.16 / 5.76 | -0.42 / -0.77 / -0.65 / -0.50 | 88 / 100 / 100 / 100 % | 1 / 0 / 0 / 0 |
| Double DQN | 0 | 250k / 500k / 750k / 1M | 3.16 / 4.99 / 2.48 / 1.49 | +0.79 / -0.62 / -0.44 / -0.27 | 47 / 79 / 25 / 3 % | 10 / 0 / 0 / 3 |
| Double DQN | 1 | 250k / 500k / 750k / 1M | 3.49 / 3.80 / 2.21 / 1.24 | -0.48 / -0.54 / -0.43 / +0.16 | 38 / 64 / 22 / 2 % | 0 / 0 / 0 / 7 |
| Double DQN | 2 | 250k / 500k / 750k / 1M | 2.64 / 3.67 / 1.65 / 1.67 | -0.59 / -0.46 / -0.48 / -0.47 | 27 / 69 / 1 / 13 % | 0 / 0 / 0 / 0 |

- Action gaps (best Q minus median Q) are only 0.04-0.3, far below the Q error: the greedy action is decided by the error.
- Likely causes (consistent with code and numbers, not proven by an experiment): many equivalent actions (during a
  roll all 19 actions do the same thing; heal at full HP = idle), which biases the `max` upward; gamma 0.99 gives
  a horizon of ~100 steps, so a per-step bias of 0.05-0.15 adds up to the measured +5..+16.
- Double DQN is the published fix and visibly reduces the error. Conclusion: **expected DQN behavior, not a bug.**

### 4.2 A2C: policy never left "random"
| Checkpoint | Entropy (max ln 19 = 2.94) | Wins with greedy actions /10 | Wins with sampled actions /10 |
|---|---|---|---|
| A2C seeds 0-2, 250k / 1M / best | 2.79-2.91 | 0-10 (argmax over near-ties) | **0 everywhere** |
| PPO seed 0, 252k / 1M | 2.12 / 0.86 | 0 / 10 | 0 / 8 |
| PPO seed 1, 252k / 1M | 1.92 / 1.29 | 2 / 9 | 2 / 8 |
| PPO seed 2, 252k / 1M | 2.17 / 1.78 | 0 / 0 | 0 / 0 |

Training diagnostics (50k steps, seed 0): A2C policy loss ~0.002-0.003, entropy term 0.01 x 2.91 = 0.029 (**~10x**),
mean |advantage| 0.037. A2C uses raw advantages (rewards are small), PPO normalizes them, so the same 0.01
is much stronger in A2C.

### 4.3 Evaluation noise (20 fights)
Consecutive evaluations whose win rate jumps more than 2x the binomial noise: PPO 5/117, A2C 6/117 (mostly noise),
DQN 12/117, Double DQN 33/117 (real policy flips).

### 4.4 Static code audit (all 7 files)
- **No bug** in the Bellman target, terminal mask (`terminated` only), time-limit bootstrap, Double DQN branch,
  GAE, PPO ratio/clip.
- **Reporting bug fixed:** baselines were measured on other fights (100000+) than the agents' test (200000+).
- Stale README sections removed; PPO docstring corrected (advantage normalization and gradient clipping come
  from implementations, not the PPO paper; Huang et al. 2022).

### 4.5 Literature check of hyperparameters
DQN and PPO values are all inside published ranges (Nature DQN, SB3, RL Zoo, Andrychowicz et al. 2021).
The only value without a source: **A2C entropy 0.01** (SB3 and RL Zoo CartPole: 0.0). gamma 0.99 kept for all
(gamma defines the task; Andrychowicz Sec. 3.6) with a documented limitation: horizon 6.7 s, the win bonus is
worth ~0.5 % from the start of a 35 s fight.

---

## 5. Changes between round 1 and round 2
| Change | Type | Proof it did what was intended |
|---|---|---|
| Training diagnostics in every CSV (DQN: Q, targets, Q vs real return; PPO: KL, clip fraction, entropy; A2C: losses, entropy, mean abs advantage) | logging only | 50k-step CSV columns 1-5 identical to the reference for all 4 methods |
| A2C entropy 0.01 -> 0.0 | **Experimental** (hypothesis), SB3 default | the only behavior change |
| Baselines on the 100 test fights | reporting fix | rule-based 89 %, random 0 % |

---

## 6. Round 2 (19 Dec, A2C entropy 0.0)
![Round 2 learning curves](figures/round2_learning_curves.png)

**Test results** (100 unseen fights per seed; best / final):
| Method | Seed 0 | Seed 1 | Seed 2 | vs round 1 |
|---|---|---|---|---|
| Random | — | — | — | 0 % (test fights) |
| Rule-based | — | — | — | 89 % (test fights) |
| DQN | 83 / 0 % | 59 / 0 % | 77 / 0 % | identical (unchanged code) |
| Double DQN | 98 / 53 % | 54 / 64 % | 71 / 0 % | identical |
| **A2C** | **100 / 100 %** | **100 / 100 %** | **100 / 100 %** | was 0 / 0 / 0 % final |
| PPO | 99 / 99 % | 96 / 96 % | 41 / 1 % | identical |

**Diagnostics timeline (logged during training):**
- DQN mean Q: 0.2 (25k) -> peak 9.5 / 14.0 / 12.8 (seeds 0/1/2, 500-600k) -> 4.5-5.9 (1M); real return stays -0.2..-0.8.
  Wins die around 300k, when Q passes ~6.
- Double DQN mean Q peaks at only 3.9 / 3.8 / 3.3.
- PPO: approx KL ~0.01, clip fraction ~8 %, entropy 2.9 -> 1.65 / 0.94 / 1.83 (seed 2 is still exploring at 1M).
- A2C: entropy 2.75 -> 0.06 (seed 0); 95-100 % win rate from 100k steps on.

---

## 7. The environment problem: winning without dodging

![A2C round 2: wins in 7 s without dodging](figures/a2c_old_game_face_tank_exploit.gif)

Full resolution for slides: `private/figures_archive_2026-12-19/a2c_round2_face_tank_full.gif (archived)` (960x540).
For comparison, the dodging rule-based agent: `figures/rule_based_dodger.gif` (450 steps = 30 s, same test fight 200000).

**Action use of the final policies** (20 greedy fights, seeds 400000+):
| Policy | Fight length | Player HP left | Most used actions |
|---|---|---|---|
| A2C seed 0 | 7 s | 73 | attack 52 %, move E 22 %, heal 22 % |
| A2C seed 1 | 7 s | 66 | attack 52 %, heal 39 %, roll E 6 % |
| PPO seed 0 | 7 s | 63 | attack 57 %, idle 19 %, heal 15 %, roll E 5 % |
| PPO seed 1 | 17 s | 53 | heal 47 %, attack 24 %, roll NE 6 % |

**Fight statistics** (100 test fights, mean per fight):
| | Rule-based (dodges) | A2C seed 0 (final) | Face-tank script (never dodges) |
|---|---|---|---|
| Win rate | 89 % | 100 % | 100 % |
| Fight duration | 33.3 s | 7.2 s | 6.7 s |
| Damage taken | 65.5 | 120.8 | 115.8 |
| Boss hits landed | 2.2 | 3.8 | 3.7 |
| HP restored by flasks | 41.0 | 95.4 | 81.0 |
| Flasks used (of 3) | 0.9 | 3.0 | 1.8 |
| Damage dealt | 98.8 | 100 | 100 |
| Attacks | 8.8 | 9.6 | 9.1 |
| Rolls | 24.3 | 1.0 | 0 |
| Player HP left | 75.5 | 74.6 | 65.2 |

**Why:** killing the boss takes ~9 hits (~7 s); in 7 s the boss lands ~3.7 hits (~120 damage); the knight can absorb
235 (100 HP + 3 flasks x 45). Face-tanking wins whenever damage taken during the kill is below that pool.
**Consequence:** the claim "the environment isolates reading attacks and timing dodges" is not true for this
version of the game. The RL code is fine; A2C found the optimal strategy of this game.

---

## 8. Balance study (scripted agents only, no RL; `implementation/balance.py`)
Game constants patched in memory, 100 test fights, win rate (mean fight length). `game.py` untouched.

| Knob (one at a time) | Values | Face-tank | Rule-based | Verdict |
|---|---|---|---|---|
| Boss HP | 100 / 140 / 200 | 100 / 100 / 15 % | 89 / 62 / 10 % | hurts the dodger as much as the tank |
| **Boss damage** (all 3 attacks) | x1 / x1.5 / x2 | 100 / 80 / **19 %** | 89 / 81 / **72 %** | **only knob that punishes standing still** |
| Boss recovery time | x1 / x0.5 / x0.25 | 100 / 100 / 100 % | 89 / 8 / 0 % | only hurts the dodger |
| Flask heal | 45 / 35 / 25 | 100 % | 89 / 88 / 84 % | no effect on the tank |
| Number of flasks | 3 / 2 / 1 | 100 % | 89 / 86 / 78 % | only useful with more damage |
| Stamina regen | 35 / 28 / 20 | 100 % | 89 / 24 / 0 % | kills dodging: do not touch |
| Attack stamina cost | 20 / 30 / 35 | 100 % | 89 / 64 / 41 % | only hurts the dodger |
| **Roll stamina cost** | 25 / 20 / 15 | 100 % | 89 / **100** / 100 % (23 s fights) | **makes dodging affordable** |
| Roll invincible frames | 10 / 13 / 16 | 100 % | 89 / 87 / 92 % | no real effect |

**Combinations vs smarter tanks** (tank heals at 50 / 70 / 85 % HP):
| Setting | Tanks | Rule-based |
|---|---|---|
| default | 100 / 100 / 100 % | 89 % |
| dmg x2 + roll 20 | 19 / 40 / 36 % | 91 % |
| **dmg x2 + roll 20 + 2 flasks** | **14 / 14 / 13 %** | **91 %** (23 s) |
| dmg x1.5 + roll 20 + boss HP 140 | 24 / 18 / 18 % | 83 % |

**Does reading the timer matter?**
| Agent | Default game | dmg x2 + roll 20 + 2 flasks | dmg x1.5 + roll 20 + HP 140 |
|---|---|---|---|
| Face-tank (never dodges) | 100 % | 14 % | 24 % |
| Blind roller (rolls at every wind-up, ignores the timer) | **100 %** | **2 %** | 1 % |
| Roll spammer (rolls whenever it has stamina) | 0 % | 0 % | 0 % |
| **Rule-based (reads the timer)** | 89 % | **91 %** | 83 % |

With the proposed setting, only the agent that reads the wind-up timer wins. The hidden delayed hits punish the
blind roller (it rolls too early).

---

## 9. Proposed fix (APPLIED 19 Dec 2026, except ROLL_COST: kept at 25 by choice)
| Constant in `game.py` | Now | Proposed | Why |
|---|---|---|---|
| `SLAM_DAMAGE / LUNGE_DAMAGE / SWEEP_DAMAGE` | 35 / 30 / 28 | 70 / 60 / 56 | punishes eating hits (two hits kill) |
| `ROLL_COST` | 25 | 20 | dodging becomes affordable; dodging fights 33 s -> 23 s |
| `FLASKS` | 3 | 2 | removes the healing buffer that lets a smarter tank survive |

Not to change: stamina regen, attack cost, boss recovery (they kill dodging); boss HP, flask heal (no effect on the tank).
After applying: rerun all 4 methods (round 3, ~30 min), then check the learned policies the same way
(GIF + fight statistics) because RL may find an exploit the scripted agents did not try (e.g. kiting).

---

## 10. Limitations to state honestly
- 5 seeds per method (rounds 9-10; 3 before): show every seed; do not claim "PPO wins 98 %" (that is one best
  checkpoint of one seed). The bootstrap intervals over 5 runs are wide (sec. 24-25).
- Only scripted exploits were tested in section 8.
- **Unequal effort:** the game was rebalanced in rounds that ran only PPO / A2C (rounds 3-5); A2C got three settings
  (rounds 6, 7, 8), while DQN / Double DQN got one standard setting, tried at gamma 0.99 and 0.997 (rounds 6, 10). Say
  "DQN with standard settings", not "DQN cannot learn this game". The same DQN code learned the older game (round 1:
  best checkpoints 83 / 59 / 77 %, Double DQN 98 / 54 / 71 %), so its failure is not a code bug.
- The test fights (200000+) were also used for game balancing (sec. 8, 14, 15) and the gamma analysis (sec. 21):
  every agent was re-tested on fresh fights (sec. 23).
- gamma 0.99 makes the win bonus nearly invisible early in a fight (sections 4.5, 21).
- The reward rewards healing (sec. 1, 23); with gamma < 1 an early flask is worth more than the HP it later loses.
- The game can still be won without dodging: A2C at gamma 0.997 wins 37-49 % with 0 rolls (sec. 22).
- The rule-based agent is a weak dodger (attacks only while the boss is idle).
- Greedy evaluation of the actor-critic policies (sampled play gives similar numbers once they converge, see 4.2,
  measured on the old game only).
- A2C vs PPO is not a clean test of clipping: they also differ in rollout length, epochs, minibatch, lambda, learning
  rate and advantage normalization (`a2c.py` docstring).

---

## 11. Where everything is
`private/` is never published (checkpoints, logs, course material). **Published copy of every round's CSV + JSON
(+ fight-stat text files): `report/data/<round>/`** (e.g. `report/data/round6_4M/ppo/seed0.json`). Scripts behind the
analysis tables (fight stats, Q check, gamma values, timer ablation, re-test, charts): `implementation/analysis/`.

| What | Path |
|---|---|
| Round 1 data (CSV, JSON, checkpoints, logs) | `private/results_round1_2026-12-19/` |
| Round 2 data | `private/results_round2_2026-12-19/` (also in `implementation/results/` until round 3) |
| Old hidden-timer runs and smoke test | `private/old_results_2026-12-19/` |
| Learning curves | `report/figures/round1_learning_curves.png`, `report/figures/round2_learning_curves.png` |
| GIFs | Published (320x180, every 2nd frame of the originals): `report/figures/` `rule_based_dodger.gif`, `a2c_old_game_face_tank_exploit.gif`, `a2c_hides_until_time_limit.gif`, `ppo_dodges_and_wins.gif`, `double_dqn_dies_fast.gif`, `a2c_tank_heal_spam.gif`, `a2c_gamma0997_corner_face_tank.gif`, `ppo_gamma0997_best_dodger.gif`, `ppo_gamma0997_seed3_runs_out_the_clock.gif` (round 10, every 6th frame). All original GIFs (full size, every round) are archived, not published: `private/figures_archive_2026-12-19/` |
| Hyperparameters | the `settings` of every run's JSON (`report/data/<round>/<algo>/seed<k>.json`) |
| Balance study (reproduces section 8) | `python implementation/balance.py` |
| Diagnostics columns (CSV) | DQN: `td_loss, q_mean, q_max, target_mean, grad_norm`, `q_pred` (predicted Q), `real_return` (discounted return obtained), `top_action_share`; PPO: `policy_loss, value_loss, entropy, approx_kl, clip_fraction, grad_norm`; A2C: `policy_loss, value_loss, entropy, grad_norm, adv_abs_mean` |
| Per-run test results + settings + game.py hash | `results/<method>/seed<k>.json` in each archive |
| Record a new GIF | `python implementation/record.py <checkpoint or rule-based> --seed 200000 --shrink 1 --every 1` |
| Round 3 (A2C only, new game) data | `private/results_round3_a2c_2026-12-19/` |
| Round 3 (PPO only, new game) data | `private/results_round3_ppo_2026-12-19/` |
| Round 4 (PPO, combos 0.25 + time penalty) data | `private/results_round4_ppo_2026-12-19/` |
| Round 5 (PPO 3M steps) data | `private/results_round5_ppo_3M_2026-12-19/` |
| Round 6 (all 4 methods, 4M steps) data + fight stats (`fs_*.txt`) | `private/results_round6_4M_2026-12-19/` |
| Round 7 (A2C, normalized advantages + entropy 0.01) data + fight stats | `private/results_round7_a2c_2026-12-19/` |
| Round 8 (PPO + A2C, gamma 0.997, 3M) data + fight stats (`fs_g_*.txt`, old runs at 3M: `fs_old3M.txt`) | `private/results_round8_gamma0997_2026-12-19/` |
| Round 9 (PPO + A2C seeds 3-4) data | `private/results_round9_seeds34_2026-12-19/` |
| Round 10 (DQN / Double DQN seeds 3-4, all 4 methods at gamma 0.997) data, checkpoints, logs, re-test, fight stats | `private/results_round10_2026-12-19/` |

---

## 12. Round 3: A2C only, on the rebalanced game (19 Dec 2026)
**Game:** boss damage 70 / 60 / 56 (x2), 2 flasks, roll cost 25 (game.py hash `e32e7b1a0aa2`).
Scripted check of this exact setting first: tanks 13-14 %, blind roller 3 %, roll spammer 0 %, rule-based 72 %.
**A2C:** same code and settings as round 2 (entropy 0.0), 3 seeds x 1M steps, ~2.5-3.3 min per run.

**Test results** (100 unseen fights): A2C best / final = **5 / 4 %, 28 / 16 %, 0 / 0 %**. Baselines: rule-based 72 %, random 0 %.

**Fight statistics** (100 test fights, mean per fight):
| Agent | Win | Fight | Damage taken | Boss hits | Healed | Flasks | Damage dealt | Rolls | Attacks | How fights end |
|---|---|---|---|---|---|---|---|---|---|---|
| Rule-based (dodges) | 72 % | 30.6 s | 79 | 1.4 | 44 | 1.0 | 96 | 22.0 | 8.5 | win 72, dead 28 |
| Face-tank | 14 % | 5.9 s | 189 | 3.4 | 90 | 2.0 | 92 | 0 | 8.0 | dead 86, win 14 |
| A2C seed 0 | 4 % | 26.7 s | 160 | 2.9 | 62 | 1.9 | 66 | 13.6 | 6.6 | dead 96, win 4 |
| A2C seed 1 | 16 % | 19.3 s | 158 | 2.9 | 64 | 1.9 | 76 | 4.2 | 7.9 | dead 84, win 16 |
| A2C seed 2 | 0 % | 66.3 s | 142 | 2.6 | 61 | 2.0 | 1 | 64.3 | 0.2 | dead 67, time limit 33 |

**Actions of the final policies:** seed 0: move N 70 %, heal 14 %, roll SW 7 %, attack 4 % (walks away) ·
seed 1: heal 44 %, move SW/SE 35 %, attack 13 %, roll 4 % · seed 2: rolls 80 %+, heal 16 %, almost never attacks (runs away).


GIFs: `private/figures_archive_2026-12-19/a2c_round3_seed1_full.gif (archived)` (seed 1, 960x540, fight 200000: dead after 315 steps) and
`figures/a2c_hides_until_time_limit.gif` (seed 2, rolls away until the 90 s time limit).

**Reading:**
- The face-tank exploit is gone: A2C no longer wins by trading hits.
- No seed learned timed dodging. Each got stuck in a different local optimum: walking away (seed 0),
  heal + few attacks (seed 1), rolling away without attacking (seed 2, a third of its fights reach the time limit).
- Entropy fell fast (seed 0: 2.62 -> 0.84 at 100k steps). With entropy 0.0 the policy commits before it finds
  the dodge timing. Note: the entropy 0.0 choice was justified on the OLD, too-easy game; on the new game more
  exploration may be needed. That is a new hypothesis, not tested.
- Seed 2's run-away strategy shows a reward gap: with `time_penalty = 0`, reaching the time limit has no penalty,
  so hiding is not punished.
- Next: rerun all 4 methods on this game (PPO was the stable learner). Do not tune A2C alone.

---

## 13. Round 3: PPO on the rebalanced game (19 Dec 2026)
Same code and settings as rounds 1-2 (entropy 0.01), game hash `e32e7b1a0aa2`, 3 seeds x 1M steps, ~5.4 min per run.
Data: `private/results_round3_ppo_2026-12-19/`.

**Test results** (100 unseen fights): PPO best / final = **0 / 0 %, 0 / 0 %, 0 / 0 %**.
Boss HP left at the 20 eval fights stays at 100 until ~700k steps, then drops to 80 / 92 / 82 (it starts hitting late).
Entropy 2.87 -> 1.81-1.95 (still exploring, unlike A2C).

**Fight statistics** (100 test fights, final policies):
| Agent | Win | Fight | Damage taken | Boss hits | Healed | Flasks | Damage dealt | Rolls | Attacks | How fights end |
|---|---|---|---|---|---|---|---|---|---|---|
| PPO seed 0 | 0 % | 74.1 s | 113 | 1.9 | 62 | 1.9 | 27 | 53.3 | 15.9 | time limit 66, dead 34 |
| PPO seed 1 | 0 % | 90.0 s | 51 | 0.8 | 47 | 1.5 | 10 | 71.4 | 18.6 | **time limit 100** |
| PPO seed 2 | 0 % | 90.0 s | 71 | 1.1 | 64 | 2.0 | 21 | 74.1 | 8.3 | **time limit 100** |

Actions: seed 0 move S 18 %, attack 14 %, roll NW 12 % · seed 1 move W 17 %, roll SE 13 %, roll NW 12 %, attack 8 % ·
seed 2 idle 15 %, moves 38 %, heal 8 %.


GIF: `private/figures_archive_2026-12-19/ppo_round3_seed1_survives.gif (archived)` (480x270, every 3rd frame, fight 200000: time limit after 1350 steps).

**Reading:**
- PPO **learned to survive**: only 0.8-1.9 boss hits in a 74-90 s fight, with 53-74 rolls. Avoiding damage is
  the part of the skill it found.
- It **does not fight**: 10-27 damage dealt out of 100; seeds 1 and 2 reach the time limit in every fight.
- A2C and PPO both avoid the boss on this game, so this is **not an A2C problem but a reward problem**:
  1. reaching the time limit costs nothing (no death penalty, time_penalty 0), so hiding beats fighting badly;
  2. one boss hit costs -0.6 to -0.7 reward, one knight hit earns only +0.12;
  3. with gamma 0.99 (horizon ~6.7 s) the +1 win bonus at the end of a 30 s fight is worth ~1 % from the start.
- Candidate fix (not applied): a time-out counts as a loss (-1 at truncation, like death), for every method.

---

## 14. Which strategy does the reward prefer? (boss damage x time penalty, scripted agents, 19 Dec 2026)
100 test fights, 2 flasks, roll cost 25. Mean episode return = what the agent is trained to maximize.
"PPO hider" = the measured round-3 PPO policies (seeds 1-2: always reach the time limit; return = dealt - taken,
-0.41 and -0.50 at penalty 0; with a penalty p it loses 1350 x p more).

| Boss damage | Agent | Win | Return, p = 0 | p = 0.0005 | p = 0.001 | p = 0.002 |
|---|---|---|---|---|---|---|
| 70/60/56 (current) | rule-based (dodge + fight) | 72 % | +1.05 | +0.83 | **+0.60** | +0.14 |
| | face-tank | 14 % | -0.79 | -0.84 | -0.88 | -0.97 |
| | **PPO hider** (measured) | 0 % | **-0.41 / -0.50** | -1.09 / -1.18 | **-1.76 / -1.85** | -3.11 / -3.20 |
| | idle (dies) | 0 % | -2.00 | -2.06 | **-2.12** | **-2.24** |
| 61/52/49 (old x1.75) | rule-based | 71 % | +0.99 | +0.76 | +0.53 | +0.08 |
| | face-tank | 35 % | -0.25 | -0.30 | -0.34 | -0.44 |
| 52/45/42 (old x1.5) | rule-based | 76 % | +1.10 | +0.87 | +0.63 | +0.16 |
| | face-tank | **68 %** | +0.53 | +0.49 | +0.44 | +0.34 |

**Reading:**
- At p = 0, hiding (-0.4) beats every way of fighting badly (face-tank -0.8, dying -2). Only expert play (+1.05)
  beats it, and the agent cannot find that from a hiding policy: a local optimum, measured.
- **Lowering boss damage does not fix the fear:** the dodger's win rate barely moves (72 -> 71 -> 76 %); it mostly
  brings back the face-tank exploit (14 -> 35 -> 68 %).
- **A time penalty fixes the order.** At p = 0.001: expert +0.60 > face-tank -0.88 > hiding -1.8 > dying -2.1.
- **p = 0.002 is a suicide trap:** hiding (-3.1) becomes worse than dying (-2.2). Stay at or below ~0.0015.
- A per-step penalty is better than "time-out = loss": the agent does not observe the time left, and a -1 at step
  1350 is invisible with gamma 0.99 (0.99^1350 ~ 0), while -0.001 every step is felt everywhere.
- Proposal (not applied): keep boss damage 70/60/56, set `time_penalty = 0.001` for every method.

---

## 15. Boss rhythm: how aggressive is it, and gentler timings (scripted agents, 19 Dec 2026)
From the code: phase 1 (boss HP > 50 %) idles 0.5-1.0 s after each attack, no combos. Phase 2 runs every timer at
x0.65 (`PHASE2_RATE`) and, with probability 0.5 (`COMBO_CHANCE`), chains the next attack after only 0.1 s.
Measured on 30 rule-based fights, then 100 test fights per row (boss damage 70/60/56, 2 flasks, roll cost 25):

| Setting | Idle window P1 / P2 | P2 attacks back-to-back | Tank @50 % / @85 % | Blind roller | Rule-based (fight length) | Return at p = 0.001: rule / tank |
|---|---|---|---|---|---|---|
| current | 0.81 / **0.29 s** | **50 %** | 14 / 13 % | 3 % | 72 % (30.6 s) | +0.60 / -0.88 |
| recovery x1.5 | 1.04 / 0.44 s | 42 % | 40 / 35 % | 32 % | 96 % (21.7 s) | +1.51 / -0.30 |
| recovery x2 | 1.20 / 0.54 s | 43 % | 62 / 56 % | 62 % | 99 % (18.1 s) | +1.67 / +0.27 |
| **no phase-2 combos** | 0.81 / 0.46 s | 5 % | 36 / 33 % | **3 %** | **92 %** (21.7 s) | +1.26 / -0.40 |
| **combos 0.25** | 0.81 / 0.37 s | 28 % | **27 / 24 %** | **3 %** | **85 %** (24.5 s) | +1.06 / -0.60 |
| no combos + P2 speed 0.8 | 0.81 / 0.53 s | 7 % | 51 / 45 % | 12 % | 98 % (17.9 s) | +1.60 / -0.06 |
| recovery x1.5 + combos 0.25 | 1.04 / 0.55 s | 22 % | 47 / 40 % | 43 % | 98 % (18.2 s) | +1.63 / -0.14 |
| recovery x1.5 + no combos + P2 0.8 | 1.04 / 0.74 s | 3 % | 71 / 66 % | 66 % | 100 % (14.6 s) | +1.76 / +0.53 |

**Reading:**
- The feeling "no window" is real in **phase 2**: 0.29 s idle on average and half the attacks back-to-back.
  Phase 1 leaves 0.81 s.
- Longer recovery helps the dodger a lot but brings back both exploits (tank up to 71 %, blind roller up to 66 %).
- **Fewer phase-2 combos** is the gentle knob that keeps reading the timer necessary: the blind roller stays at 3 %,
  the dodger goes 72 -> 85-92 %, the tank rises only to 24-36 %.
- The time penalty is still needed: at p = 0 the measured PPO hider (-0.4) is as good as the tank (-0.4 to -0.6).
- Proposal: `COMBO_CHANCE` 0.5 -> 0.25 (or 0), keep damage, recovery, phase-2 speed;
  `time_penalty = 0.001` for every method. **Applied 19 Dec 2026 (combos 0.25), see section 16.**

---

## 16. Round 4: PPO with phase-2 combos 0.25 and time penalty 0.001 (19 Dec 2026)
Game hash `46e82d0e76a0`: boss damage 70/60/56, 2 flasks, roll cost 25, phase-2 combos 0.25, time_penalty 0.001
(env default, all methods). Scripted check first: tanks 24-27 %, blind roller 3 %, roll spammer 0 %, rule-based 85 %.
PPO unchanged (entropy 0.01), 3 seeds x 1M. Data: `private/results_round4_ppo_2026-12-19/`.

**Test results:** PPO best / final = 1 / 0 %, 0 / 0 %, 0 / 0 %. Baselines: rule-based 85 %, random 0 % (return -2.15).
Boss HP left at the 20 eval fights: 100 until ~600-700k steps, then 100 / 68 / 61 at 1M (seeds 0/1/2).
Entropy 2.87 -> 1.78-1.91 at 1M: still exploring, not converged.

**Fight statistics** (100 test fights, final policies):
| Agent | Win | Fight | Damage taken | Boss hits | Healed | Flasks | Damage dealt | Rolls | Attacks | How fights end |
|---|---|---|---|---|---|---|---|---|---|---|
| Rule-based | 85 % | 24.5 s | 67 | 1.2 | 41 | 0.9 | 98 | 16.1 | 8.7 | win 85, dead 15 |
| Face-tank | 27 % | 6.0 s | 188 | 3.2 | 90 | 2.0 | 92 | 0 | 8.1 | dead 73, win 27 |
| PPO seed 0 | 0 % | 37.8 s | 153 | 2.8 | 64 | 2.0 | 0 | 18.9 | 0.8 | dead 89, time limit 11 |
| PPO seed 1 | 0 % | 41.9 s | 87 | 1.6 | 26 | 0.8 | 29 | 37.2 | 4.6 | dead 60, time limit 40 |
| PPO seed 2 | 0 % | 19.8 s | 98 | 1.9 | 8 | 0.2 | 37 | 12.6 | 8.6 | dead 89, time limit 11 |

Actions: seed 0 heal 43 % (wasted at full HP), moves, rolls, almost no attacks · seed 1 move W 17 %, idle 17 %,
attack 6 % · seed 2 **attack 25 %**, roll N 13 %, moves.

GIF: `private/figures_archive_2026-12-19/ppo_round4_seed2.gif (archived)` (480x270, every 2nd frame, fight 200000: dead after 561 steps).

**Reading:**
- The time penalty worked on hiding: time-limit endings fell from 66-100 % (round 3) to 11-40 %.
- Seeds 1-2 started to fight (29-37 damage dealt, up to 8.6 attacks per fight) but die before the boss does.
- Still 0 % wins. The boss-HP curve only starts dropping after ~600k steps and entropy is still high at 1M:
  1M steps looks too short for this harder game (on the old, easy game PPO only started winning at ~900k).
- Open options: more steps for PPO only as a check (not a fair comparison unless every method gets them);
  gamma 0.995-0.999 for all methods so the win bonus is visible (sec. 4.5).

---

## 17. Round 5: PPO with 3M steps, same game as round 4 (19 Dec 2026)
Same game (hash `46e82d0e76a0`), same PPO settings, 3 seeds x 3M steps (~16 min per run, 3 in parallel).
**A check of whether PPO can learn this game, not a fair comparison: the other methods only had 1M steps.**
Data: `private/results_round5_ppo_3M_2026-12-19/`.

![PPO 3M learning curves](figures/round5_ppo_3M_learning_curves.png)

**Test results** (100 unseen fights; best / final): seed 0 **91 / 67 %**, seed 1 **44 / 58 %**, seed 2 29 / 0 %.
Rule-based on the same fights: 85 %. (Seed 1's "best" was picked on the 20 eval fights earlier than its final; the
final is better on the test fights: the selection-noise effect of sec. 3.)

**Learning timeline (20 eval fights, mean over seeds):** ~0 % wins until 2M steps, then 15-40 %; boss HP left falls
steadily from 100 to ~20-35 between 0.3M and 3M. Seed 0: 30 % at 2.28M, 100 % at 2.53M, 80 % at 3M.

**Fight statistics** (100 test fights):
| Agent | Win | Fight | Damage taken | Boss hits | Flasks | Damage dealt | Rolls | Attacks | How fights end |
|---|---|---|---|---|---|---|---|---|---|
| Rule-based | 85 % | 24.5 s | 67 | 1.2 | 0.9 | 98 | 16.1 | 8.7 | win 85, dead 15 |
| **PPO seed 0, best** | **91 %** | 46.5 s | 86 | 1.4 | 2.0 | 98 | 19.4 | 15.4 | win 91, dead 8, time limit 1 |
| PPO seed 0, final (3M) | 67 % | 46.9 s | 108 | 1.9 | 2.0 | 89 | 22.5 | 11.0 | win 67, dead 30, time limit 3 |
| PPO seed 1, best | 44 % | 76.1 s | 101 | 1.7 | 2.0 | 87 | 41.3 | 12.0 | win 44, time limit 40, dead 16 |
| PPO seed 1, final (3M) | 58 % | 62.5 s | 117 | 1.9 | 2.0 | 89 | 28.4 | 12.1 | win 58, dead 22, time limit 20 |
| PPO seed 2, final (3M) | 0 % | 24.8 s | 160 | 3.0 | 2.0 | 9 | 6.7 | 1.1 | dead 98 (stuck: heal 59 % of actions) |

Actions of seed 0 best: move W 16 %, heal 13 %, move SW 11 %, move E 9 %, attack 7 %, move NW / SE 7 % each.

GIF: `private/figures_archive_2026-12-19/ppo_round5_seed0_best.gif (archived)` (480x270, every 2nd frame, fight 200000: victory after 581 steps = 39 s).

**Reading:**
- **First real result on the balanced game:** PPO seed 0 wins 91 % of unseen fights by dodging (19 rolls, only 1.4
  boss hits per fight) and attacking (15 attacks, 98 damage). This is the skill the abstract describes, and it beats
  the hand-written dodger (85 %), though with fights twice as long (46 s vs 24.5 s: it keeps more distance).
- It needed ~2-2.5M steps: 1M was too short for this game (round 4).
- High seed variance: 2 of 3 seeds learn, 1 gets stuck (heal spam). Report every seed (Henderson 2018; Agarwal 2021).
- Fairness: for the paper, all 4 methods need the same budget (3M) on this game.

---

## 18. Round 6: the fair comparison, 4 methods x 3 seeds x 4M steps (19 Dec 2026)
Frozen setup, nothing changed since round 5: game hash `46e82d0e76a0` (boss damage 70/60/56, 2 flasks, roll cost 25,
phase-2 combos 0.25), time_penalty 0.001 for every method, hyperparameters in the `settings` of every run's JSON (`report/data/<round>/<algo>/seed<k>.json`)
(PPO entropy 0.01, A2C entropy 0.0). Same budget (4M steps), seeds 0/1/2, same eval and test fights for all.
Run: `run_all.sh 4000000 3` (its Windows PowerShell twin), 08:03-10:31 (~2.5 h, 4 runs in parallel). 12 / 12 runs finished, no errors.
Time per run: DQN ~72 min, Double DQN ~77 min, PPO ~23 min, A2C ~12-16 min.
Data: `private/results_round6_4M_2026-12-19/`.

![Round 6 learning curves, 4M steps](figures/round6_4M_learning_curves.png)

**Test results** (100 unseen fights, seeds 200000-200099; win rate, mean return in brackets):
| Method | Seed 0 best / final | Seed 1 best / final | Seed 2 best / final | Mean best | Mean final |
|---|---|---|---|---|---|
| **PPO** | **91 / 89 %** (+1.00 / +1.13) | 68 / 71 % (+0.24 / +0.29) | 83 / 87 % (+0.76 / +0.67) | **81 %** | **82 %** |
| A2C | 47 / 49 % (-0.19 / -0.12) | 31 / 0 % (-0.26 / -1.51) | 29 / 20 % (-1.19 / -1.09) | 36 % | 23 % |
| DQN | 23 / 0 % (-0.83 / -1.96) | 3 / 0 % (-1.33 / -2.36) | 8 / 0 % (-1.32 / -2.33) | 11 % | 0 % |
| Double DQN | 1 / 0 % (-1.55 / -2.16) | 5 / 0 % (-1.72 / -2.44) | 17 / 0 % (-1.03 / -2.13) | 8 % | 0 % |
| Rule-based | 85 % (+1.06) | | | | |
| Random | 0 % (-2.15) | | | | |

"Best" = the checkpoint with the highest win rate on the 20 eval fights (chosen during training); "final" = after 4M.
Mean eval win rate over the last 10 evals (250k steps): PPO 74 / 56 / 70 %, A2C 23 / 0 / 15 %, DQN and Double DQN 0 %.

**Learning timeline** (20 eval fights):
- PPO: 0 % until ~2M steps, then climbs. First eval >= 50 %: seed 0 at 2.05M, seed 2 at 2.4M (then back to 0 %,
  stable from 3.13M), seed 1 at 2.98M. PPO is deterministic, so its first 3M steps are identical to round 5:
  **seed 2, "stuck" at 3M in round 5 (0 %, heal spam), learned between 3.0 and 3.2M.** It was slow, not broken.
- A2C: peaks of 45-55 % around 2.3-2.9M, then falls back; entropy is near 0 by 1M (0.03-0.34, max is 2.94), so the
  policy is almost deterministic early and stops exploring.
- DQN / Double DQN: eval peaks of 5-20 % between 0.8 and 1.7M, then 0 % for the last 2M steps.

**DQN over-estimation, measured during training** (`q_pred` = mean Q of the chosen action, `real_return` = the
discounted return actually obtained from the same states; 5 greedy fights):
| | 1M | 2M | 3M | 4M |
|---|---|---|---|---|
| DQN q_pred (3 seeds) | 11.4 / 16.5 / 15.8 | 7.6 / 2.8 / 4.2 | 2.5 / 1.5 / 1.5 | 1.4 / 1.0 / 1.0 |
| Double DQN q_pred | 8.1 / 5.2 / 12.6 | 0.7 / 0.6 / 0.8 | 0.5 / 0.3 / 0.4 | -0.05 / 0.06 / -0.04 |
| real_return (both, range) | -0.5 to -0.8 | -0.4 to -0.6 | -0.3 to -0.6 | -0.3 to -0.5 |

Double DQN removes most of the over-estimation (q_pred ~0 vs real -0.4 at 4M; DQN still ~1.0) but **still does not
win**. So over-estimation is not the only reason value-based methods fail here.

**Fight statistics** (100 test fights; damage taken, boss hits, flasks, damage dealt, rolls, attacks are per fight):
| Agent | Win | Fight | Damage taken | Boss hits | Flasks | Damage dealt | Rolls | Attacks | How fights end | Top actions |
|---|---|---|---|---|---|---|---|---|---|---|
| Rule-based | 85 % | 24.5 s | 67 | 1.2 | 0.9 | 98 | 16.1 | 8.7 | win 85, dead 15 | idle 51 %, move E 18 % |
| **PPO seed 0, best** | **91 %** | 31.6 s | 97 | 1.6 | 2.0 | 99 | 12.5 | 10.4 | win 91, dead 9 | move W 25 %, idle 21 %, roll SE 9 % |
| PPO seed 0, final | 89 % | 21.1 s | 91 | 1.6 | 1.9 | 99 | 6.0 | 9.8 | win 89, dead 11 | move N 21 %, heal 18 % |
| PPO seed 1, best | 68 % | 49.6 s | 108 | 1.8 | 2.0 | 95 | 30.9 | 11.7 | win 68, dead 20, time limit 12 | idle 22 %, move N 18 % |
| PPO seed 1, final | 71 % | 65.3 s | 96 | 1.6 | 2.0 | 96 | 40.4 | 12.9 | win 71, time limit 22, dead 7 | move N 18 %, idle 17 % |
| PPO seed 2, best | 83 % | 62.0 s | 76 | 1.2 | 2.0 | 98 | 34.8 | 14.2 | win 83, time limit 16, dead 1 | move W 28 %, move NE 17 % |
| PPO seed 2, final | 87 % | 52.9 s | 94 | 1.5 | 2.0 | 97 | 21.4 | 12.7 | win 87, dead 7, time limit 6 | move W 29 %, move SE 17 % |
| A2C seed 0, best | 47 % | 17.5 s | 144 | 2.5 | 2.0 | 95 | 3.3 | 9.1 | dead 53, win 47 | heal 49 %, move NW 25 %, attack 18 % |
| A2C seed 0, final | 49 % | 16.2 s | 143 | 2.5 | 2.0 | 94 | 2.5 | 8.9 | dead 51, win 49 | heal 58 %, move NW 23 % |
| A2C seed 1, best | 31 % | 75.5 s | 85 | 1.4 | 2.0 | 86 | 38.0 | 14.9 | time limit 59, win 31, dead 10 | move W 35 %, heal 32 % |
| A2C seed 1, final | 0 % | 86.3 s | 93 | 1.5 | 2.0 | 19 | 57.1 | 4.7 | time limit 89, dead 11 | move E 32 %, heal 28 %, roll W 24 % |
| A2C seed 2, best | 29 % | 56.0 s | 145 | 2.6 | 2.0 | 80 | 27.1 | 13.6 | dead 62, win 29, time limit 9 | heal 40 %, move W 33 % |
| A2C seed 2, final | 20 % | 26.3 s | 152 | 2.8 | 2.0 | 81 | 12.0 | 14.1 | dead 80, win 20 | move N 62 %, heal 17 % |
| DQN seed 0, best | 23 % | 12.1 s | 165 | 3.0 | 1.7 | 78 | 0.7 | 8.8 | dead 77, win 23 | move SW 37 %, idle 18 %, attack 16 % |
| DQN seed 0, final | 0 % | 27.3 s | 171 | 3.2 | 2.0 | 45 | 19.4 | 8.2 | dead 100 | move S 20 %, roll SE 16 % |
| DQN seed 1, best | 3 % | 11.7 s | 165 | 3.1 | 1.8 | 78 | 4.3 | 6.8 | dead 97, win 3 | heal 42 %, attack 11 % |
| DQN seed 1, final | 0 % | 35.2 s | 181 | 3.3 | 2.0 | 13 | 24.4 | 1.5 | dead 97, time limit 3 | move E 25 %, move N 18 % |
| DQN seed 2, best | 8 % | 18.2 s | 162 | 3.1 | 1.6 | 77 | 6.5 | 7.1 | dead 92, win 8 | move SW 53 %, roll N 17 % |
| DQN seed 2, final | 0 % | 35.6 s | 184 | 3.7 | 1.9 | 15 | 28.4 | 1.5 | dead 95, time limit 5 | spread over moves |
| Double DQN seed 0, best | 1 % | 16.0 s | 175 | 3.3 | 1.7 | 67 | 8.5 | 8.6 | dead 99, win 1 | move NW 23 %, idle 16 % |
| Double DQN seed 0, final | 0 % | 37.3 s | 182 | 3.5 | 2.0 | 40 | 23.8 | 4.8 | dead 100 | move NE 51 %, roll NW 18 % |
| Double DQN seed 1, best | 5 % | 23.0 s | 172 | 3.2 | 2.0 | 50 | 15.7 | 5.3 | dead 95, win 5 | move NE 16 %, roll W 10 % |
| Double DQN seed 1, final | 0 % | 38.8 s | 190 | 3.6 | 2.0 | 13 | 31.9 | 2.4 | dead 99, time limit 1 | move E 44 %, roll SW 25 % |
| Double DQN seed 2, best | 17 % | 10.4 s | 162 | 3.1 | 1.5 | 74 | 1.4 | 11.0 | dead 83, win 17 | attack 43 %, move E 10 % |
| Double DQN seed 2, final | 0 % | 36.8 s | 177 | 3.2 | 1.7 | 40 | 27.4 | 5.2 | dead 98, time limit 2 | move NW 53 %, roll E 28 % |

Counted per game frame: a hit = a frame where the player loses HP; a roll / attack = one that actually started
(enough stamina). Win rates match the JSON test results exactly. Face-tank script on this game: 24-27 % (section 16).

**GIFs** (480x270, every 2nd frame; best checkpoint of the best seed of each method):
| Method | Fight | Result | File |
|---|---|---|---|
| PPO seed 0 | 200000 | win after 636 steps (42 s) | `figures/ppo_dodges_and_wins.gif` |
| A2C seed 0 | 200000 | dead after 309 steps (21 s) | `figures/a2c_tank_heal_spam.gif` |
| A2C seed 0 | 200001 (its first won test fight) | win after 287 steps (19 s) | `private/figures_archive_2026-12-19/a2c_round6_seed0_best_win.gif (archived)` |
| Double DQN seed 2 | 200000 | dead after 92 steps (6 s) | `figures/double_dqn_dies_fast.gif` |
| Double DQN seed 2 | 200003 (its first won test fight) | win after 210 steps (14 s) | `private/figures_archive_2026-12-19/ddqn_round6_seed2_best_win.gif (archived)` |

![PPO round 6, seed 0 best](figures/ppo_dodges_and_wins.gif)

**Reading:**
- **PPO is the clear winner and the only method that learns to dodge:** all 3 seeds reach 68-91 % (mean 81-82 %),
  close to or above the rule-based dodger (85 %). It is hit only 1.2-1.8 times per fight (the scripted face-tank is
  hit 3.2 times) and rolls 6-40 times. Seeds 1 and 2 are slow and careful (50-65 s fights, some time-limit endings).
- **A2C learns a tanking strategy, not dodging:** seed 0 rolls only 2.5-3.3 times, takes 2.5 boss hits and wins by
  healing (heal = 49-58 % of its actions) and attacking. 47-49 % is above the face-tank script (24-27 %), but the
  style is the same. Entropy collapses near 0 by 1M, so it locks in early. Seeds 1 and 2 are unstable (peaks
  45-55 % at eval, 0-20 % at the end; seed 1 final runs away to the time limit).
- **DQN and Double DQN fail on this game (0 % at 4M on all 6 runs).** Their best checkpoints (1-23 %) come from
  0.8-1.7M and are tank-like (0.7-15.7 rolls, 3 boss hits); later they roll more, attack less and die.
  Double DQN fixes most of the Q over-estimation but not the result, so the cause is elsewhere (candidates, not
  tested: replay of a policy that changes fast, the sparse +-1 end bonus at gamma 0.99 (sec. 4.5), exploration).
- The "best" checkpoint is chosen on only 20 fights, so it is noisy: A2C seed 1 best 31 % vs final 0 %, and for PPO
  the final is as good or better than "best" on 2 of 3 seeds (sec. 3). Report both, as in the table.
- Fair comparison: same game, budget, seeds, time penalty and eval for all methods. Hyperparameters are per-method
  published defaults (not tuned here), sec. 4.5. 3 seeds is small: show every seed.

---

## 19. Why DQN, Double DQN and A2C fail: diagnosis after round 6 (19 Dec 2026)
**Code check (vs CleanRL `dqn.py`, `dqn_atari.py`, `ppo.py`): no bug found.** Time-limit handling is correct (we
bootstrap at truncation; CleanRL's `ppo.py` treats it as a death). Target network, replay buffer and TD target are
correct. DQN settings sit between CleanRL's CartPole and Atari defaults (lr 2.5e-4 vs 2.5e-4 / 1e-4, target every
2000 vs 500 / 1000 steps, train every 4 vs 10 / 4, batch 128 vs 128 / 32). Differences (Huber loss, grad clip 10,
2x256 MLP) are standard and cannot explain 0 %.

**1. Over-estimation does not grow with more steps: it explodes early, then shrinks.** Mean Q on replay batches
(a fight is worth at most about +2):
| | 0.4M | 0.8M | 1.6M | 2.4M | 4M |
|---|---|---|---|---|---|
| DQN seed 0 | 21.4 | 22.5 | 4.6 | 4.0 | 1.45 |
| Double DQN seed 2 | 13.5 | 16.7 | 1.7 | 0.4 | -0.05 |

Win-rate peaks (0.8-1.7M) happen while Q is falling back. Double DQN ends almost calibrated, and still wins 0 %.

**2. The action gap is far smaller than the Q error.** Check on saved checkpoints: 30 states from greedy test
fights; each of the 19 actions played, then the greedy policy, 4 reseeded rollouts of up to 300 steps;
discounted return compared with Q(s, a) (`implementation/analysis/q_check.py`):
| Checkpoint | Q bias (Q - real) | Mean abs error | Q gap between its top 2 actions (median) |
|---|---|---|---|
| Double DQN seed 2, final | +0.14 | 0.145 | 0.0016 |
| Double DQN seed 2, best | +2.58 | 2.58 | 0.0031 |
| DQN seed 0, final | +1.86 | 1.86 | 0.0038 |
| DQN seed 0, best | +5.43 | 5.43 | 0.0126 |

The final Double DQN's error is ~90x the gap it uses to pick an action: its choice is close to noise.
Why the gap is small in this game: 15 decisions/s; a dodge matters in only ~2-3 decisions (roll i-frames = 10
frames = 2.5 steps); during a roll (21 frames, ~5 steps) or an attack all 19 actions are identical; many actions
duplicate others (roll without stamina = move, heal with no flask = idle). In half of the 30 sampled states the best
and second-best actions gave exactly the same return. Max over many noisy copies of the same value is also what
pushes Q up (point 1). Known problem of Q-learning at fine time steps: Baird 1994 (advantage updating), Bellemare
et al. 2016 (increasing the action gap), Tallec et al. 2019 (robustness to time discretization); dueling networks
(Wang et al. 2016) were made for states where many actions are equal. PPO avoids it: it learns action preferences
from normalized advantages. (A second, tie-aware run of this check on 60 states was stopped before it finished.)

**3. Credit horizon matches the ranking:** DQN bootstraps after 1 step, A2C after 5, PPO uses GAE(0.95) over 256
steps (effective ~20). Results: DQN < A2C < PPO.

**4. A2C: the policy collapses early.** Entropy (max 2.94) fell to 0.03 by 0.6M steps for seed 0, before any win,
then stayed near-deterministic (tank style: heal + attack). Raw advantages are tiny (mean |A| 0.003-0.05, rewards
/ 100) and A2C did not normalize them, so the entropy coefficient meant ~10x more than in PPO: 0.01 kept the policy
random (round 1), 0.0 let it collapse (round 6). Hypothesis: normalize the advantages, use 0.01 like PPO. Tested in
section 20.

**On "keep the best checkpoint":** already done (`best.pt`, picked on the 20 eval fights, tested on 100 others).
It is not an overfitting fix: the drop is policy instability, and the best DQN checkpoints only reach 1-23 %. The
pick is noisy (A2C seed 1, round 6: best 31 %, final 0 %). Report final as the main number, best as secondary.

---

## 20. Round 7: A2C with normalized advantages and entropy 0.01 (19 Dec 2026)
Only change vs round 6 (`a2c.py`): advantages normalized per update (40 samples; SB3 option
`normalize_advantage`) and entropy 0.0 -> 0.01, the same as PPO. Same game (`46e82d0e76a0`), time_penalty 0.001,
3 seeds x 4M, ~16 min per run. Labeled Experimental (not a published default).
Data: `private/results_round7_a2c_2026-12-19/`.

**Test results** (100 unseen fights; best / final):
| | Seed 0 | Seed 1 | Seed 2 | Mean best | Mean final |
|---|---|---|---|---|---|
| A2C round 6 (raw adv., entropy 0.0) | 47 / 49 % | 31 / 0 % | 29 / 20 % | 36 % | 23 % |
| **A2C round 7 (norm. adv., entropy 0.01)** | 19 / 0 % | 34 / 0 % | **46 / 48 %** | 33 % | 16 % |

Mean eval win over the last 10 evals: 2 / 0 / 52 %. Seed 2's eval peak: 70 % at 2.42M.

![A2C round 7 per seed vs A2C and PPO round 6](figures/round7_a2c_learning_curves.png)

**Trend at the end (20 eval fights, mean 2-3M -> 3-4M):** seed 0 win 1 -> 2 %, boss HP left 49 -> 42 (flat);
seed 1 win 0 -> 0 %, boss HP 95 -> 99 (never hits the boss after ~2.3M: hiding); seed 2 win 20 -> 25 %, boss HP
28 -> 27, but rising in the last 0.3M (smoothed ~55 % at 4M). Seed 2 also rose to ~40-47 % at 1.9M and 2.5M and
fell back to ~0 % both times.

**Entropy** (max 2.94): round 6 fell to 0.03-0.34 by 1M; round 7 stays at 0.33-0.81 (seed 2: 0.55-0.78 from 0.4M to
4M). Less collapse, but still far below PPO with the same coefficient (1.75-1.83 at 4M). Gradient norm is now ~0.8-1.1,
above the 0.5 clip on most updates (round 6: 0.01-0.19).

**Fight statistics** (100 test fights):
| Agent | Win | Fight | Damage taken | Boss hits | Flasks | Damage dealt | Rolls | Attacks | How fights end | Top actions |
|---|---|---|---|---|---|---|---|---|---|---|
| A2C seed 0, best | 19 % | 61.2 s | 119 | 2.0 | 1.9 | 78 | 24.6 | 15.0 | time limit 48, dead 33, win 19 | move NW 33 %, move W 16 % |
| A2C seed 0, final | 0 % | 80.2 s | 113 | 1.9 | 1.9 | 57 | 38.7 | 7.9 | time limit 72, dead 28 | move E 35 %, move NW 35 % |
| A2C seed 1, best | 34 % | 71.8 s | 104 | 1.8 | 2.0 | 86 | 41.0 | 20.6 | time limit 44, win 34, dead 22 | heal 30 %, move NE 18 % |
| A2C seed 1, final | 0 % | 90.0 s | 52 | 0.8 | 1.6 | 0 | 73.5 | 5.0 | time limit 100 | roll W 19 %, move S 19 % |
| **A2C seed 2, best** | **46 %** | 69.3 s | 107 | 1.8 | 2.0 | 90 | 26.9 | 20.6 | win 46, time limit 38, dead 16 | move N 32 %, move NE 20 % |
| A2C seed 2, final | 48 % | 32.9 s | 142 | 2.5 | 2.0 | 85 | 8.8 | 15.7 | dead 52, win 48 | move N 37 %, attack 12 % |

**GIFs** (480x270, every 2nd frame, seed 2 best): fight 200000 = time limit (1350 steps):
`private/figures_archive_2026-12-19/a2c_round7_seed2_best_timelimit.gif (archived)`; fight 200001 = win after 602 steps (40 s):
`private/figures_archive_2026-12-19/a2c_round7_seed2_best_win.gif (archived)`.

**Reading:**
- **Hypothesis not confirmed:** the fix changed A2C's behavior but not its results (mean final 16 % vs 23 %).
- The style changed: round 7 rolls much more (25-41 rolls vs 3 for round 6 seed 0) and is hit less (1.8-2.0 vs 2.5),
  i.e. it now dodges. But it falls into the old **hiding** optimum: 38-100 % of fights end at the time limit, and seed
  1's final policy deals 0 damage in 100 / 100 fights.
- So the entropy scale was part of the problem, not all of it. Same coefficient, same normalization, and A2C's entropy
  still drops 2-5x more than PPO's: the remaining difference is the update itself (one unclipped step per 40 samples,
  5-step returns, no trust region), as in Huang et al. 2022 ("A2C is a special case of PPO").
- Variance across seeds is large (0-48 %); 3 seeds cannot separate round 6 from round 7.

---

## 21. Choosing gamma: what each play style is worth (no training, 19 Dec 2026)
Existing agents play the 100 test fights; discounted return from the fight start under each gamma. A fight cut at the
time limit gets the tail of a never-ending hide (-0.001 x gamma^T / (1 - gamma)), because the agents bootstrap there
(they cannot see the clock).
| Agent (wins / time limit / deaths) | 0.98 | 0.99 | 0.995 | 0.997 | 0.998 | 0.999 |
|---|---|---|---|---|---|---|
| Rule-based dodger (85 / 0 / 15) | +0.086 | +0.222 | +0.419 | +0.580 | +0.698 | +0.852 |
| PPO s0 final, fast winner (89 / 0 / 11, 21 s) | +0.019 | +0.142 | +0.365 | +0.555 | +0.695 | +0.881 |
| PPO s1 final, slow winner (71 / 22 / 7, 65 s) | +0.006 | +0.067 | +0.117 | +0.135 | +0.144 | +0.130 |
| A2C r6 s0 final, tank (49 / 0 / 51) | -0.015 | +0.000 | -0.009 | -0.031 | -0.050 | -0.078 |
| A2C r7 s2 final (48 / 0 / 52) | -0.033 | -0.055 | -0.116 | -0.184 | -0.239 | -0.317 |
| A2C r7 s1 final, hider (0 / 100 / 0) | -0.051 | -0.103 | -0.205 | -0.340 | -0.507 | -1.008 |
| Face-tank script (27 / 0 / 73) | -0.065 | -0.217 | -0.368 | -0.450 | -0.497 | -0.548 |
| DQN s0 final, dies (0 / 0 / 100) | -0.051 | -0.165 | -0.452 | -0.760 | -1.015 | -1.391 |

**Reading:**
- At 0.99 the order is already right (winner > hider > dying), so hiding is NOT optimal; but the differences are tiny:
  a 48 %-win A2C is only 0.05 above never fighting, and dying only 0.06 below hiding. A noisy learner cannot tell
  them apart, which fits A2C drifting into hiding.
- Lowering gamma (0.98) squeezes everything towards 0: worse.
- Gap "48 %-win A2C vs hider": 0.05 (0.99), 0.09 (0.995), 0.16 (0.997), 0.27 (0.998), 0.69 (0.999).
- Share of the discounted weight beyond the 90 s limit (gamma^1350): 0.99: 0 %; 0.997: 1.7 %; 0.999: 26 %. At 0.999 a
  quarter of every value comes from an imagined future after the fight is cut (the hider's -1.0 is mostly that tail).
- Horizon 1 / (1 - gamma): 0.99 = 6.7 s, 0.997 = 22 s (about one winning fight: 21-25 s), 0.999 = 67 s.
- Caveat: values of fixed policies from the start state, not a learning run. Evidence for a choice, not a proof.
- Choice for the test: **0.997** (horizon about one fight, gaps ~3x wider than 0.99, almost no value beyond the time
  limit). 0.999 rejected: horizon 3x longer than a winning fight, 26 % of each value from after the cut, more noise.

---

## 22. Round 8: gamma 0.997 for PPO and A2C (19 Dec 2026)
Only change: gamma 0.99 -> 0.997 (new option `--gamma` in `ppo.py` / `a2c.py`; default stays 0.99; results go to
`results/ppo_gamma0.997/` and `results/a2c_gamma0.997/`). PPO = round-6 settings, A2C = round-7 settings (normalized
advantages, entropy 0.01). Same game (`46e82d0e76a0`), time_penalty 0.001, seeds 0/1/2, **3M steps** (time limit of
the day). 6 runs in parallel, 14:05-14:24, no errors. Data: `private/results_round8_gamma0997_2026-12-19/`.
**Compared with the gamma-0.99 runs at the same 3M steps** (their 3M checkpoints, same 100 test fights; their "best"
was picked over 4M, so only "final at 3M" is compared). DQN / Double DQN were not rerun with 0.997.

![gamma 0.997 vs 0.99, PPO and A2C, first 3M steps](figures/gamma0997_vs_099_learning_curves.png)

**Test results** (100 unseen fights):
| Method | Seed 0 | Seed 1 | Seed 2 | Mean | Last 10 evals (eval fights) |
|---|---|---|---|---|---|
| PPO, gamma 0.99, final at 3M | 67 % | 58 % | 0 % | 42 % | 70 / 16 / 8 % |
| **PPO, gamma 0.997, final (3M)** | 4 % | **90 %** | **85 %** | **60 %** | 2 / 95 / 72 % |
| PPO, gamma 0.997, best | 4 % | **98 %** | 92 % | 65 % | |
| A2C, gamma 0.99, final at 3M | 0 % | 0 % | 25 % | 8 % | 1 / 0 / 21 % |
| **A2C, gamma 0.997, final (3M)** | **43 %** | **37 %** | **44 %** | **41 %** | 38 / 27 / 39 % |
| A2C, gamma 0.997, best | 39 % | 28 % | 49 % | 39 % | |
| Rule-based / face-tank script / random | 85 % / 27 % / 0 % | | | | |

**Fight statistics** (100 test fights):
| Agent | Win | Fight | Damage taken | Boss hits | Flasks | Damage dealt | Rolls | Attacks | How fights end | Top actions |
|---|---|---|---|---|---|---|---|---|---|---|
| Rule-based | 85 % | 24.5 s | 67 | 1.2 | 0.9 | 98 | 16.1 | 8.7 | win 85, dead 15 | idle 51 %, move E 18 % |
| PPO 0.99 s0, 3M | 67 % | 46.9 s | 108 | 1.9 | 2.0 | 89 | 22.5 | 11.0 | win 67, dead 30, time limit 3 | idle 20 %, move S 16 % |
| PPO 0.99 s1, 3M | 58 % | 62.5 s | 117 | 1.9 | 2.0 | 89 | 28.4 | 12.1 | win 58, dead 22, time limit 20 | move E 28 %, move W 24 % |
| PPO 0.99 s2, 3M | 0 % | 24.8 s | 160 | 3.0 | 2.0 | 9 | 6.7 | 1.1 | dead 98, time limit 2 | heal 59 % |
| PPO 0.997 s0, final | 4 % | 86.3 s | 87 | 1.4 | 2.0 | 76 | 57.9 | 9.3 | time limit 91, dead 5, win 4 | move E 24 %, move W 13 % |
| **PPO 0.997 s1, best** | **98 %** | 28.3 s | **25** | **0.4** | 0.6 | 99 | 5.5 | 12.7 | win 98, dead 2 | move S 17 %, move N 14 % |
| PPO 0.997 s1, final | 90 % | 29.3 s | 68 | 1.2 | 1.7 | 97 | 7.1 | 14.4 | win 90, dead 10 | move S 23 %, move N 14 % |
| PPO 0.997 s2, best | 92 % | 33.2 s | 68 | 1.1 | 1.8 | 98 | 10.3 | 11.0 | win 92, dead 8 | move N 29 %, heal 18 % |
| PPO 0.997 s2, final | 85 % | 28.9 s | 70 | 1.2 | 1.5 | 96 | 8.4 | 10.0 | win 85, dead 15 | move N 23 %, idle 16 % |
| A2C 0.99 s0, 3M | 0 % | 57.3 s | 145 | 2.6 | 2.0 | 64 | 34.2 | 6.5 | dead 64, time limit 36 | move W 42 % |
| A2C 0.99 s1, 3M | 0 % | 87.4 s | 40 | 0.7 | 1.0 | 0 | 81.2 | 0.0 | time limit 95, dead 5 | move NE 25 %, roll S 23 % |
| A2C 0.99 s2, 3M | 25 % | 66.9 s | 121 | 2.1 | 2.0 | 80 | 39.3 | 15.0 | time limit 46, dead 29, win 25 | move N 42 % |
| A2C 0.997 s0, final | 43 % | 11.7 s | 175 | 3.0 | 2.0 | 91 | **0.0** | 8.0 | dead 57, win 43 | move SW 69 %, attack 17 % |
| A2C 0.997 s1, final | 37 % | 11.7 s | 181 | 3.1 | 2.0 | 91 | **0.0** | 8.1 | dead 63, win 37 | idle 39 %, move SW 32 % |
| A2C 0.997 s2, best | 49 % | 12.0 s | 174 | 2.9 | 2.0 | 90 | **0.0** | 8.1 | dead 51, win 49 | move N 50 %, move NW 30 % |
| A2C 0.997 s2, final | 44 % | 11.7 s | 169 | 2.9 | 1.8 | 91 | **0.0** | 8.2 | dead 56, win 44 | move NW 44 %, idle 30 % |

(PPO 0.99 at 3M = round 5's finals exactly: PPO is deterministic, rounds 5 and 6 share the first 3M steps.)

**GIFs** (480x270, every 2nd frame, best checkpoint of the best seed):
| Method | Fight | Result | File |
|---|---|---|---|
| PPO gamma 0.997, seed 1 | 200000 | win after 476 steps (32 s) | `figures/ppo_gamma0997_best_dodger.gif` |
| A2C gamma 0.997, seed 2 | 200000 | dead after 200 steps (13 s) | `private/figures_archive_2026-12-19/a2c_gamma0997_seed2_best_loss.gif (archived)` |
| A2C gamma 0.997, seed 2 | 200003 (its first won test fight) | win after 155 steps (10 s) | `figures/a2c_gamma0997_corner_face_tank.gif` |

![PPO gamma 0.997, seed 1 best](figures/ppo_gamma0997_best_dodger.gif)

**Reading:**
- **PPO: the best result of the project.** Seeds 1 and 2 win 90 / 85 % (final) and 98 / 92 % (best), above the
  rule-based dodger (85 %), in ~29 s fights (vs 47-63 s at 0.99), hit only 0.4-1.2 times per fight. Gamma 0.997
  made PPO faster and more decisive, as predicted by section 21 (fast winning is worth much more than slow winning).
  But seed 0 got stuck hiding (91 % time-limit endings): high seed variance remains, 1 of 3 seeds fails at each gamma.
- **A2C: all 3 seeds now learn and are consistent** (37-44 % vs 0 / 0 / 25 %), and nobody hides any more (0 time-limit
  endings). **But it wins as a face-tank, not a dodger:** 0 rolls, ~3 boss hits per fight, 12 s fights. 37-49 % is above
  the face-tank script (27 %), but it is the same style. The higher gamma made the win visible, so A2C stopped hiding;
  it did not learn to dodge.
- So gamma 0.997 helps both actor-critic methods and keeps the ranking PPO > A2C. Only PPO learns the skill the game
  was built for (reading the telegraph and dodging).
- **Limits:** 3M steps, not 4M; 3 seeds; DQN / Double DQN not rerun with 0.997, so this is a PPO / A2C ablation and
  not the main comparison (still section 18). For a final paper: rerun all 4 methods with gamma 0.997 and 5+ seeds.

---

## 23. Final audit before publishing (19 Dec 2026)
A hostile-expert review (read-only) audited the code,
the data and the docs; every finding below was re-checked before acting on it.

**No bug found** in the TD target (terminated-only mask), Double DQN, GAE and its truncation bootstrap, the PPO ratio
and clip, or the separation of training / eval / test fights. Report numbers spot-checked against the CSV / JSON
match (rounding aside).

**1. Re-test on 100 fresh fights (seeds 500000-500099).** The usual test fights were also used to balance the game and
choose gamma, so every saved agent and both baselines played 100 fights never used for anything
(`implementation/analysis/retest.py`, data `report/data/retest_fresh_fights_500000.csv`). Old test -> fresh fights:
| Agent | Final, seeds 0 / 1 / 2 | Best, seeds 0 / 1 / 2 |
|---|---|---|
| PPO, round 6 | 89 / 71 / 87 % -> **86 / 64 / 74 %** | 91 / 68 / 83 % -> 84 / 64 / 83 % |
| A2C, round 6 | 49 / 0 / 20 % -> **56 / 0 / 16 %** | 47 / 31 / 29 % -> 49 / 34 / 32 % |
| DQN, round 6 | 0 / 0 / 0 % -> **0 / 0 / 0 %** | 23 / 3 / 8 % -> 17 / 2 / 4 % |
| Double DQN, round 6 | 0 / 0 / 0 % -> **0 / 0 / 0 %** | 1 / 5 / 17 % -> 0 / 2 / 19 % |
| A2C, round 7 | 0 / 0 / 48 % -> 0 / 0 / 51 % | 19 / 34 / 46 % -> 22 / 38 / 44 % |
| PPO, gamma 0.997 (round 8, 3M) | 4 / 90 / 85 % -> 6 / 91 / 87 % | 4 / 98 / 92 % -> 6 / 99 / 94 % |
| A2C, gamma 0.997 (round 8, 3M) | 43 / 37 / 44 % -> 44 / 45 / 51 % | 39 / 28 / 49 % -> 48 / 37 / 62 % |
| Rule-based / random | 85 % -> **80 %** / 0 % -> 0 % | |

Same ranking and same conclusions. The rule-based agent loses 5 points (the game was balanced on its test fights);
PPO round 6 loses a few points too (mean final 82 -> 75 %), still the clear best of round 6.

**2. Does the agent need the wind-up timer?** Win rate on the 100 test fights with obs 17-18 set to 0 at test time
(`implementation/analysis/timer_ablation.py`):
| Agent | Normal | Timer zeroed |
|---|---|---|
| Rule-based | 85 % | 22 % |
| PPO round 6, seed 0, final | 89 % | 20 % |
| PPO gamma 0.997, seed 1, final | 90 % | 82 % |

The round-6 PPO depends on the timer like the scripted dodger. The best gamma-0.997 PPO barely does: it still sees the
boss state, attack kind and aim, so it reads the attack, but it seems to avoid hits by spacing more than by timed
rolls (5-7 rolls per fight, sec. 22). Crude test: a zero timer also looks like a "held" attack. Wording for the
paper: the environment exposes attack reading; agents may solve it by timing or by spacing.

**3. The reward rewards healing:** drinking a flask at 40 HP returns +0.449 (checked). The reward is the change of
(player HP - boss HP) / 100, so a flask counts as "negative damage taken". Undiscounted this cancels out (HP healed is
lost again if the player dies), but with gamma < 1 an early flask is worth more than the later loss: a likely cause of
the heal-spam policies (sec. 17, 18). Not changed (it would change the task); documented in sec. 1 and README.

**4. Fixes applied (no result changed):**
- `a2c.py` defaults back to round 6 (entropy 0.0, raw advantages); rounds 7-8 = `--entropy-coef 0.01 --normalize-adv`.
  Checked: 50k-step runs reproduce the round-6 and round-7 CSVs exactly.
- Root `.gitignore` (private/, .venv/, checkpoints, logs, raw outputs); published result copies in
  `report/data/`, analysis scripts in `implementation/analysis/`.
- Removed the claim "comparing A2C and PPO isolates the effect of clipping" (they differ in 6 other settings).
- Stale numbers fixed in README, HYPERPARAMETERS.md, implementation/README.md, INDEX.md and sections 0, 1, 10, 11.

**Not fixed (limitations, sec. 10):** unequal tuning effort (DQN not rerun at gamma 0.997), 3 seeds without
confidence intervals, no DQN sanity run on a standard task (but the same code learned the older game in round 1),
no frame stacking although 40 % of attacks have a hidden delay.

---

## 24. Round 9: two more seeds (3, 4) for PPO and A2C, round-6 settings (19 Dec 2026)
Same settings as round 6 (gamma 0.99, 4M steps, A2C entropy 0.0 and raw advantages, PPO unchanged), seeds 3 and 4,
PPO and A2C only (DQN / Double DQN stay at 3 seeds: 0 % on all 6 runs). 4 runs in parallel, 16:27-16:52, no errors.
The `game_py_sha256` in the JSONs is `1d53adf2fae0` instead of `46e82d0e76a0`: only formatting and comments changed in
`game.py` (the parsed code is identical to the version used for rounds 4-8, checked in sec. 23). Data:
`report/data/round9_seeds34/`.

**Test results** (100 test fights 200000+ / 100 fresh fights 500000+):
| Run | PPO best | PPO final | A2C best | A2C final |
|---|---|---|---|---|
| Seed 3 | 92 / 96 % | 79 / 82 % | 54 / 54 % | 54 / 54 % |
| Seed 4 | 97 / 94 % | 94 / 96 % | 22 / 20 % | 5 / 4 % |

**Five runs (seeds 0-4), final checkpoints, fresh fights** (95 % interval = bootstrap of the mean over the 5 runs):
| Method | Per run | Range | Mean | 95 % interval |
|---|---|---|---|---|
| PPO | 86 / 64 / 74 / 82 / 96 % | 64-96 % | **80 %** | 70-90 % |
| A2C | 56 / 0 / 16 / 54 / 4 % | 0-56 % | **26 %** | 5-47 % |
| DQN, Double DQN (3 runs) | 0 / 0 / 0 %, 0 / 0 / 0 % | 0 % | 0 % | |
| Rule-based dodger / random | 80 % / 0 % | | | |

On the usual test fights: PPO 89 / 71 / 87 / 79 / 94 % (mean 84 %, interval 76-91 %), A2C 49 / 0 / 20 / 54 / 5 %
(mean 26 %).

**Reading:** both new PPO seeds learn (82 and 96 %), so PPO now learns on 5 of 5 seeds at 4M steps; its mean (80 %)
equals the hand-written dodger on the fresh fights (80 %). A2C stays unstable (0-56 %). The ranking PPO > A2C > DQN
does not change. Seeds 3-4 were not re-checked with fight statistics or GIFs.

---

## 25. Round 10: 5 seeds for every method, and gamma 0.997 for all 4 methods (19 Dec 2026)
Two parts, same 4M steps and seeds 0-4, time penalty 0.001, game hash `1d53adf2fae0` (same parsed code as rounds 4-9,
sec. 23). 24 runs, 12 in parallel, 17:27-21:45, no errors.
1. DQN and Double DQN seeds 3-4 at gamma 0.99, so every method now has 5 runs at gamma 0.99 (with rounds 6 and 9).
2. All 4 methods at gamma 0.997, seeds 0-4 (`dqn.py --gamma 0.997`, `ppo.py --gamma 0.997`, `a2c.py --gamma 0.997`).
   Only gamma changes: A2C uses the round-6 settings (entropy 0.0, raw advantages), **unlike round 8** (round-7
   settings, 3M), so round 8 and round 10 A2C are different experiments.

Data: `report/data/round10_5seeds/` (CSV + JSON of the 24 new runs, re-test file, fight stats `fs_round10.txt`).

**Final checkpoints, 100 fresh fights (500000+)** (95 % interval = bootstrap of the mean over the 5 runs):
| Method | gamma 0.99, per run | Mean (95 % interval) | gamma 0.997, per run | Mean (95 % interval) |
|---|---|---|---|---|
| PPO | 86 / 64 / 74 / 82 / 96 % | **80 %** (70-90) | 89 / 91 / 98 / 0 / 93 % | **74 %** (37-95) |
| A2C | 56 / 0 / 16 / 54 / 4 % | **26 %** (5-47) | 21 / 1 / 85 / 0 / 34 % | **28 %** (5-58) |
| DQN | 0 / 0 / 0 / 0 / 0 % | 0 % | 0 / 0 / 0 / 0 / 0 % | 0 % |
| Double DQN | 0 / 0 / 0 / 0 / 0 % | 0 % | 0 / 0 / 0 / 0 / 0 % | 0 % |
| Rule-based / random | 80 % / 0 % | | | |

On the usual test fights (200000+), gamma 0.997 finals: PPO 88 / 93 / 97 / 0 / 97 % (mean 75 %), A2C 13 / 0 / 74 / 0 /
21 % (mean 22 %), DQN and Double DQN 0 % on all 10 runs. Best checkpoints (picked on the eval fights) on fresh fights:
DQN gamma 0.99 seeds 3-4: 7 / 12 %, Double DQN 0 / 14 %; gamma 0.997: DQN 0 / 8 / 0 / 0 / 0 %, Double DQN
0 / 1 / 4 / 5 / 0 %. No DQN run of either gamma holds any wins at the end of training.

![5-seed learning curves](figures/round10_5seeds_learning_curves.png)

`report/figures/round10_5seeds_learning_curves.png` (`analysis/plot_seeds.py`): mean of 5 seeds, band = min-max.

**Fight statistics** (100 test fights, final checkpoints; `fs_round10.txt`):
| Agent | Win | Fight length | Damage taken | Flasks | Rolls | Attacks | How it plays |
|---|---|---|---|---|---|---|---|
| PPO gamma 0.997 seed 3 | 0 % | 87 s | 79 | 2.0 | 58 | 9 | dodges and survives, rarely attacks: 94 time limits |
| PPO gamma 0.997 seed 2 | 97 % | 27 s | 40 | 1.0 | 11 | 10 | dodges and wins |
| A2C gamma 0.997 seed 2 | 74 % | 18 s | 92 | 1.4 | 3 | 10 | face-tank with flasks (almost no rolls) |
| A2C gamma 0.997 seed 1 | 0 % | 8 s | 162 | 2.0 | 0 | 7 | heal spam (65 % of actions), dies fast |
| PPO gamma 0.99 seed 3 / 4 | 79 / 94 % | 26 / 15 s | 114 / 93 | 1.9 / 1.8 | 8 / 3 | 11 / 10 | wins (round 9 runs) |
| A2C gamma 0.99 seed 3 / 4 | 54 / 5 % | 45 / 86 s | 118 / 85 | 1.9 / 2.0 | 20 / 49 | 20 / 16 | trades hits / hides to the time limit (round 9 runs) |

New GIF: `report/figures/ppo_gamma0997_seed3_runs_out_the_clock.gif` (PPO gamma 0.997 seed 3, fight 100000, time limit
with full HP and the boss near half HP; 320x180, every 6th frame).

**Reading:**
- **DQN and Double DQN: 0 % on all 20 runs** (5 seeds x 2 gammas, final checkpoints). A longer horizon does not fix
  them, which fits the diagnosis of sec. 19 (action gap smaller than the Q error); it is not only a gamma problem.
- **PPO: gamma 0.997 does not raise the mean** (74 % vs 80 %, intervals overlap). 4 of 5 seeds are better than any
  gamma 0.99 seed (89-98 %), but seed 3 never wins (eval win rate 0 % for the whole run): it learned to dodge and
  survive to the time limit. Round 8 also had one PPO gamma 0.997 seed fail (seed 0, 4 % at 3M). So gamma 0.997 gives
  higher peaks but a new failure mode; gamma 0.99 is more reliable (5 of 5 seeds learn).
- **A2C: gamma alone changes nothing** (28 % vs 26 %). One seed (seed 2) reaches 85 %, but by face-tanking, not by
  dodging. Round 8's better A2C (all 3 seeds 37-44 %) came from gamma 0.997 *plus* the round-7 settings.
- **Ranking unchanged at both gammas: PPO > A2C > DQN = Double DQN.** gamma 0.99 stays the main table.
- 5 runs per cell give wide intervals: differences under ~20 points between gammas are not meaningful here.

---

## 26. v1 rules: one answer per attack (21 Dec 2026, scripts only, no training yet)

**Problem.** PPO on the earlier v1 rules learned to dodge for ever and never attack (0 % wins, about 100 % time limits on
2 seeds x 4M). Causes: a time limit 90 s away is almost invisible to a discounted agent, damage alone was worth
nothing to a policy that never wins, and one answer (roll away) avoided all three attacks, so walking had no use.
The hit also always came a fixed time after the release, so a player could follow a clock.

**Rules now** (`game.py`):
- Slam: walk out of the circle. Quake: walk into a gap between the cracks. Lunge: roll through the hit.
- Quake: the ground bursts within 100 px of him and along 8 cracks at random angles, one of them through the player.
  The cracks appear 60 frames (1 s) before the hit. He only makes patterns the player can walk out of in time.
- The quake replaced a "sweep" that was safe right next to him: 92 % of the expert's sweeps needed no move at all, and
  a human playtest called it too easy. Standing still is now always hit.
- The boss can be hit at any time and never heals. Walking out of an attack only avoids it. Rolling through a lunge stuns
  him for 1.25 s, and hits count double then (24 instead of 12).
- An earlier version of these rules made him vulnerable only after a missed attack and healed him when he hit. A human
  playtest (5 fights on level 1, all lost) rejected it: long fights, and walking alone stunned him.
- 8 s without hurting him: the player burns, 12 HP per second, until the next hit. Stalling is death at any gamma.
- **The attack is fully observable, as the accepted abstract says**: the shown kind is always the one that comes, and the
  progress of the tell and of the release reach 1 exactly when they end (checked frame by frame in `tests/test_env.py`).
  The lengths stay random (tell 16-38 frames, lunge release 20-34), so they must be read. Feints and a hidden +-4 frame
  error of the lunge were removed for this reason. Only his next attack and the distance he keeps are unknown.
- Stamina: roll 30, attack 25, +25 per second. Jug +70 HP. Boss 300 HP. Damage 50 / 50 / 80. 40 % of his attacks are lunges.
- Reward: share of the boss's HP removed, +1 win, -1 loss, -0.001 per step. A large time penalty was rejected: from
  0.005 per step (gamma 0.997) dying at once was worth more than surviving.

**Audit** (`implementation/audit.py`, level 3, 400 fights per player, seeds 574000-574199 and 576000-576199; all 17 checks
pass in both halves). The old upper limit on the expert (99.5 %) was dropped: it was there to catch hidden information,
and now nothing about an attack is hidden, so a player who reads everything should win almost always.

| Player (scripts reading only the observation) | Wins |
|---|---|
| Expert | 99 % (won fights: 37 s) |
| Human limits: good / normal / slow | 90 / 66 / 9 % |
| Normal human who never heals | 44 % |
| Never walks / never rolls / never attacks | 0 / 2 / 0 % |
| Swings before thinking of a dodge | 2 % |
| Keeps no stamina for a roll | 16 % |
| Ignores the attack kind (best of 4) | 0.5 % |
| Ignores the progress: rolls at a fixed delay (best of 11) | 57-60 % |
| Sees only the crack aimed at it | 19 % |
| Random, roll spam, running away, tanking | 0 % |

**Limits to state honestly:**
- The human players are models, not people. The only training so far is PPO on level 1 (section 27).
- 3,000 random simple strategies that ignore the attack kind: none won a single one of 6 fights.
- By level, the normal human model wins 96 / 68 / 62 % (200 fights each, levels 1 to 3).
- One wrong move is expensive: the expert with 5 % random moves wins 38 / 22 / 22 % on levels 1 to 3, and with 10 % only
  2 / 1 / 0.5 % (200 fights each). Exploration noise will hide a good policy, so judge agents by greedy fights.

## 27. First training on the v1 rules: PPO on level 1 (22 Dec 2026, 3 seeds)

Question: can an agent learn these rules at all? `ppo.py --level 1 --steps 4000000`, seeds 0-2, gamma 0.997, nothing tuned.
Level 1 has only the slam and the quake, so the roll through a lunge is **not** tested here.

| Wins on 100 unseen fights (seeds 200000-200099) | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| Best checkpoint, greedy | 56 % | 38 % | 12 % | 35 % |
| Last checkpoint, greedy | 52 % | 27 % | 3 % | 27 % |
| Best checkpoint, sampled actions | 21 % | 9 % | 6 % | 12 % |

What the best checkpoint needs (200 other fights, seeds 590000-590199; one part of the observation spoiled at test time):

| Observation | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Normal | 52.5 % | 43 % | 12 % |
| Slam and quake swapped | 0 % | 0 % | 0 % |
| Progress hidden (both, and the release time) | 0 % | 0 % | 0 % |
| Cracks hidden | 3.5 % | 6 % | 0 % |

Share of attacks that hit it (40 fights): slam 2 / 10 / 15 %, quake 24 / 36 / 37 %.

- **Learnable: every seed wins, and only by reading the attack kind and its progress.** The quake is what kills it.
- **Not solved, and the seeds differ a lot** (12 to 56 %). For comparison, on level 1 the expert wins 99 % and the normal
  human model 96 %.
- In training (20 fights per evaluation) the mean win rate per half million steps was still rising at the end for seeds 0
  and 1 (20 -> 35 %, 11 -> 25 %), but not for seed 2 (12 -> 11 %). Longer runs are the next thing to try; not tested yet.
- Greedy play is much better than sampled play, as expected from section 26: a few random moves lose the fight.

## 28. Audit of the training code, and PPO on level 1 for 8M steps (22 Dec 2026, 3 seeds)

**Audit.** No bug in `ppo.py`, `a2c.py` or `dqn.py`: the updates match independent versions of the formulas, and all three
learn CartPole (DQN unstable, a matter of settings). Changes made (details and sources: `implementation/HYPERPARAMETERS.md`):
- all methods: inputs standardized with their running mean and std (some useful inputs had a std of only 0.05-0.1);
- PPO and A2C: the learning rate decays linearly to 0;
- evaluation on 100 fights every 100k steps (was 20 every 25k): with 20, the best checkpoint was partly luck;
- DQN / Double DQN: learning rate 1e-4, target copy every 10,000 steps, final epsilon 0.01, because the Q-values blew up
  in short tests. **Not trained with these settings yet**, and neither is A2C;
- a run stops instead of overwriting an older one.

**PPO, level 1, 8M steps, gamma 0.997, same game files as section 27.** Wins on 100 unseen fights (seeds 200000-200099):

| | Seed 0 | Seed 1 | Seed 2 | Mean | Section 27 (4M, before the changes) |
|---|---|---|---|---|---|
| Last checkpoint, greedy | 96 % | 100 % | 100 % | **98.7 %** | 27 % |
| Best checkpoint, greedy | 97 % | 98 % | 100 % | 98.3 % | 35 % |
| Last checkpoint, sampled actions | 90 % | 96 % | 98 % | 94.7 % | 14 % |

- The three seeds agree, and the last 10 evaluations stay between 93 and 100 %.
- More steps are not the only reason: at 4M steps these runs already won 91-97 % of the evaluation fights (old runs: 10-40 %
  of 20 fights). Which change helped most was not measured.
- On 200 other fights (590000-590199) they win 97.5 / 99.5 / 99 % in 30-31 s; the expert wins 99.5 % in 32 s. They are hit by
  2 % of the slams and 4-7 % of the quakes (40 fights).

Same 200 fights with one part of the observation spoiled at test time:

| Observation | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Progress hidden (both, and the release time) | 0 % | 0 % | 0 % |
| Slam and quake swapped | 0 % | 10.5 % | 52.5 % |
| Cracks hidden | 7 % | 12.5 % | 35.5 % |

All need the progress. Seed 2 depends less on the kind; a likely reason is that the cracks also give a quake away.

**Limits.** Level 1 only. It has no lunge, and these agents win 0-2 % on levels 2 and 3, where they meet it for the first time.

## 29. PPO on level 3, the full fight, 8M steps (22 Dec 2026, 5 seeds)

Same code, settings and game files as section 28, `--level 3`, seeds 0-4. Wins on 100 unseen fights (seeds 200000-200099):

| | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean |
|---|---|---|---|---|---|---|
| Last checkpoint, greedy | 94 % | 97 % | 97 % | 97 % | 96 % | **96.2 %** |
| Best checkpoint, greedy | 89 % | 96 % | 99 % | 98 % | 93 % | 95.0 % |
| Last checkpoint, sampled actions | 85 % | 91 % | 94 % | 98 % | 95 % | 92.6 % |

95 % interval of the main mean (bootstrap over the 5 seeds): 95-97 %. On 200 other fights (590000-590199) the last checkpoints
win 88.5 / 97 / 98.5 / 98.5 / 97.5 %, so seed 0 is weaker than its 94 % suggests. The expert wins 99.5 % of those.

Learning speed (100 evaluation fights, nearest evaluation, mean of the 5 seeds):

| Steps | 1M | 2M | 3M | 4M | 5M | 6M | 7M | 8M |
|---|---|---|---|---|---|---|---|---|
| Wins | 3 % | 28 % | 57 % | 80 % | 88 % | 93 % | 96 % | 96 % |

First evaluation at 90 %: 6.4 / 4.7 / 4.1 / 3.4 / 4.5M steps.

How they play (40 fights each): hit by 5-9 % of the lunges, 0-7 % of the slams, 12-19 % of the quakes. Every lunge they avoided
was avoided by the i-frames of a roll.

Same 200 fights with one part of the observation spoiled at test time:

| Observation | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|---|---|
| Progress hidden (both, and the release time) | 0 % | 0 % | 0 % | 0 % | 0 % |
| Attack kinds rotated | 0 % | 0.5 % | 5.5 % | 0 % | 0 % |
| Cracks hidden | 58.5 % | 48 % | 61.5 % | 50 % | 43 % |

**What it means for the benchmark.** The full fight can be learned, and only by reading the attacks. But PPO is near the
ceiling after about 6M steps, so the final win rate cannot rank strong methods: report wins at 2M, 4M and 8M steps too.
Whether the game separates PPO from A2C and DQN is not known yet: they have not been trained on it.

## 30. A2C on level 3, and short DQN tests (22 Dec 2026)

**A2C, level 3, 8M steps, 5 seeds**, default settings of `a2c.py` (entropy 0.0, raw advantages, learning rate 7e-4 -> 0). Same
game files, steps, seeds, gamma and test fights as PPO in section 29. Wins on 100 unseen fights (seeds 200000-200099):

| | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean (95 % interval over seeds) |
|---|---|---|---|---|---|---|
| A2C, last checkpoint, greedy | 0 % | 38 % | 19 % | 0 % | 0 % | **11.4 %** (0-27 %) |
| A2C, best checkpoint, greedy | 0 % | 37 % | 19 % | 0 % | 0 % | 11.2 % |
| PPO, last checkpoint, greedy (sec. 29) | 94 % | 97 % | 97 % | 97 % | 96 % | **96.2 %** (95-97 %) |

Mean wins of the 5 seeds during training (100 evaluation fights):

| Steps | 2M | 4M | 6M | 8M |
|---|---|---|---|---|
| A2C | 0 % | 3 % | 10 % | 13 % |
| PPO | 28 % | 80 % | 93 % | 96 % |

How often the last checkpoints are hit (40 fights each; PPO: slam 0-7 %, quake 12-19 %, lunge 5-9 %):

| | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|---|---|
| Slam | 80 % | 4 % | 1 % | 74 % | 82 % |
| Quake | 92 % | 60 % | 85 % | 72 % | 92 % |
| Lunge | 8 % | 10 % | 6 % | 15 % | 8 % |

All five A2C agents learned the timed roll, two learned to leave the slam, none learned the quake well. Seed 1 wins 44 % of 200
other fights, 0 % with the progress hidden or the kinds rotated, and 41.5 % with the cracks hidden: it hardly uses them.

A2C stops exploring early: entropy 0.4-0.9 at 0.5M steps, 0.03-0.15 at 4M (PPO: 1.5-1.8 and 1.1-1.2; maximum 2.94). An
entropy bonus did not help on v0 (section 20); on v1 it has not been tried.

**DQN and Double DQN, level 3, seed 0.** Two 8M runs with the settings of section 28 were stopped at 0.7M and 0.6M steps: the
Q-values blew up again, so those settings had only delayed it. Four short tests of 0.6M steps, same seed and exploration
schedule. Highest Q of a batch (mean between evaluations); a fight pays at most about 2:

| Steps | 0.2M | 0.4M | 0.6M | Predicted Q / real return at 0.6M |
|---|---|---|---|---|
| DQN | 1.5 | 3.9 | 7.1 | 5.3 / -0.9 |
| DQN + layer normalization | 2.7 | 4.7 | 7.4 | 4.7 / -0.9 |
| DQN + 3-step returns | 1.2 | 1.7 | 2.2 | 1.4 / -0.8 |
| DQN + both | 2.6 | 3.8 | 4.0 | 2.9 / -0.8 |
| Double DQN | 0.7 | 2.4 | 4.7 | 5.3 / -0.9 |
| Double DQN + 3-step returns | 0.5 | 0.6 | 0.6 | 0.3 / -0.8 |

3-step returns stop the blow-up, layer normalization does not. One seed and 0.6M steps, with 63 % random moves at the end: this
says nothing about wins (0 % everywhere). `dqn.py` does not have 3-step returns yet.

**Reading.** With the same steps and seeds the full fight separates PPO from standard A2C clearly. Not known yet: A2C with an
entropy bonus, and any DQN result on v1.

## 31. A2C on level 3 with an entropy bonus (22 Dec 2026, 5 seeds)

Same as section 30 except `--entropy-coef 0.01 --normalize-adv`: PPO's entropy coefficient and advantage normalization. Without
the normalization the bonus would be far larger than the policy loss (sections 4.2 and 19). The two changes were not separated.

| Wins on 100 unseen fights (seeds 200000-200099) | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean (95 % interval over seeds) |
|---|---|---|---|---|---|---|
| Standard A2C (sec. 30), last checkpoint | 0 % | 38 % | 19 % | 0 % | 0 % | 11.4 % (0-27 %) |
| **A2C, entropy 0.01 + normalized advantages**, last checkpoint | 48 % | 77 % | 85 % | 60 % | 54 % | **64.8 %** (53-77 %) |
| Same, best checkpoint | 50 % | 78 % | 89 % | 62 % | 59 % | 67.6 % |
| PPO (sec. 29), last checkpoint | 94 % | 97 % | 97 % | 97 % | 96 % | 96.2 % (95-97 %) |

Mean wins during training at 2 / 4 / 6 / 8M steps: 18 / 38 / 55 / 65 % (standard A2C 0 / 3 / 10 / 13 %, PPO 28 / 80 / 93 / 96 %).
The entropy stays at 0.6-0.9 from 1M steps to the end (standard A2C: below 0.2 from 2M on; PPO: 1.1-1.2).

On 200 other fights: 57.5 / 80.5 / 91 / 64 / 52 % wins, 0-1 % with the progress hidden or the kinds rotated, 31-74 % with the
cracks hidden. Hit rates (40 fights each): slam 0-11 %, lunge 3-7 %, **quake 18-56 %** (PPO 12-19 %).

**Reading.** The early loss of exploration was the main reason for standard A2C's 0 % seeds. What is left is mostly the quake.
Hypothesis: from the start of its tell to the hit, the lunge takes 6-10 environment steps and the quake 20-23, while an A2C
update only sees 5 steps of rewards. Tested next with 20-step updates.

## 32. A2C with 20-step updates, two versions (22 Dec 2026, 5 seeds each)

Both keep the settings of section 31 and only lengthen the update. `--n-steps 20` keeps 8 fights, so it collects 4 times more
data per update and makes **4 times fewer updates** in 8M steps. `--n-steps 20 --n-envs 2` keeps the 40 samples per update and
the number of updates of section 31, but the 40 samples come from 2 fights instead of 8.

| Wins on 100 unseen fights, last checkpoint | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean (95 % interval over seeds) | Best checkpoint |
|---|---|---|---|---|---|---|---|
| **8 fights x 5 steps (sec. 31)** | 48 % | 77 % | 85 % | 60 % | 54 % | **64.8 %** (53-77 %) | 67.6 % |
| 8 fights x 20 steps | 44 % | 0 % | 52 % | 95 % | 13 % | 40.8 % (14-70 %) | 39.8 % |
| 2 fights x 20 steps | 14 % | 89 % | 94 % | 89 % | 9 % | 59.0 % (26-91 %) | 60.2 % |

2 fights x 20 steps, on 200 other fights: 22 / 91 / 94 / 94.5 / 11.5 % wins, always 0 % with the kinds rotated or the progress
hidden, and 1-52 % with the cracks hidden. Quake hit rate (40 fights each): **100** / 29 / 16 / 14 / **52** %; lunge 8-11 %; slam 0-7 %
(seed 4: 21 %).

**Reading.** With 2 fights x 20 steps, three seeds nearly reach PPO's level and two stay low. Seed 0 is hit by every quake. So the
longer update can help with the quake, but it does not do so reliably, and the mean is not better than in section 31: the intervals
overlap a lot, and five seeds cannot separate 59 % from 65 %. The hypothesis of section 31 is therefore not confirmed.
**The A2C kept for the comparison is the one of section 31**: best mean and smallest spread. No more A2C tuning. In total four
A2C versions were trained on level 3 (sections 30-32), and PPO only one, so A2C had more tuning than PPO.

## 33. Why DQN and Double DQN fail on level 3, and tests of fixes (22 Dec 2026)

**Corrected by sections 35-36: the 0-1 % of DQN and Double DQN came from our input scaling. The final table is in section 36.**

**Full runs with 3-step rewards** (`--n-step 3`, 8M steps, 2 seeds). They stop the Q-value blow-up of section 30, but not the failure:

| Wins on 100 unseen fights, last checkpoint | Seed 0 | Seed 1 | Boss HP left (of 300) |
|---|---|---|---|
| DQN, 3-step | 0 % (best checkpoint 0 %) | 0 % (best 3 %) | 208 / 177 |
| Double DQN, 3-step | 0 % (best 0 %) | 1 % (best 1 %) | 184 / 154 |

- The quake hits them 67-74 % of the time, the slam 10-52 %, the lunge 3-23 % (40 fights each).
- The boss HP left stops improving, and for three of the four runs gets worse, after epsilon reaches 0.01 (1.6M steps).
- **The action values become almost equal.** Median gap between the best and the second action, 60 fights, 2M steps -> end: DQN seed 0
  0.013 -> 0.002, Double DQN seed 0 0.009 -> 0.001. One hit on the boss is worth 0.04.

**Blind random moves are very expensive in this fight.** Trained PPO (3 seeds, 40 fights each) with a share of uniform random moves:
0 % -> 96.7 % wins, 1 % -> 91.7 %, 2 % -> 66.7 %, 5 % -> 31.7 %, 10 % -> 3.3 %, 20 % -> 0 %. Moves drawn from PPO's own policy
differ from its best move 42 % of the time and still win 95.8 %. So while epsilon is high, DQN hardly ever sees a win.

**Short tests**, 2M steps, 2 seeds, epsilon to 0.01 at 0.4M steps unless noted. Wins and boss HP on the validation fights (seeds 100000+), mean
of the last 4 evaluations. The test fights were not used. Code: `report/data/round19_dqn_fix_tests_2M/dqnfix.py`.

| Version | Wins, seeds 0 / 1 | Boss HP left |
|---|---|---|
| Double DQN, 3-step (base) | 0 / 0 % | 171 / 222 |
| 10-step rewards | 0 / 0 % | 217 / 246 |
| 10-step, 1M replay buffer | 0 / 2 % | 178 / 139 |
| softmax exploration (entropy to 1.0), 3-step | 0 / 0 % | 208 / 232 |
| softmax exploration, 10-step | 0 / 0 % | 251 / 269 |
| slower epsilon (to 0.01 at 1.2M), stopped at about 1M | 0 / 0 % at 0.8M | 268 / 271 at 0.8M |
| **Munchausen, tau 0.003, 3-step** | 15 / 8 % | 113 / 131 |
| Munchausen, tau 0.003, 1-step (the paper's form; Q still too high: 1.2 predicted, about -0.1 real) | 17 / 22 % | 106 / 94 |
| Munchausen, tau 0.01, 3-step | 25 / 14 % | 97 / 113 |
| Munchausen, tau 0.003, 3-step, 1M buffer | 0 / 58 % | 113 / 50 |
| Munchausen, tau 0.003, softmax exploration | 8 / 12 % | 129 / 112 |
| Munchausen, tau 0.003, softmax exploration, 1M buffer | 5 / 15 % | 107 / 106 |

**Reading.** Only Munchausen DQN (Vieillard et al., 2020, arXiv 2007.14430) clearly wins fights. It is a published change of the learning target: the max becomes a soft
value, and a clipped `alpha * tau * log pi(a|s)` is added to the reward, which widens the gap between actions. Replacing the
blind random moves did not help on its own, so exploration is not the whole cause. Two seeds of 2M steps give a direction, not a proof.

**A check that failed.** Double DQN trained only on fights of PPO with 20 % random moves did not learn, but those 1,463 fights were
all lost, so the check says nothing about its cause.

**Full runs started:** Munchausen DQN with tau 0.01, 3-step rewards and a 1M buffer (5 seeds), a combination not tested in the short
runs, and Double DQN with the same 3-step rewards and buffer (2 seeds) to see what Munchausen itself adds.

## 34. Munchausen DQN and Double DQN, 8M steps, and the comparison on the full fight (22 Dec 2026)

**Corrected by sections 35-36: the 0-1 % of DQN and Double DQN came from our input scaling. The final table is in section 36.**

Commands: `dqn.py --munchausen 0.01 --n-step 3 --buffer 1000000` (seeds 0-4) and `dqn.py --double --n-step 3 --buffer 1000000`
(seeds 0-1). Same game, reward, observation, steps, seeds and test fights as sections 29-33. The Munchausen version was chosen
on validation fights only.

| Wins on 100 unseen fights (seeds 200000-200099), last checkpoint | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean (95 % interval over seeds) | Best checkpoint |
|---|---|---|---|---|---|---|---|
| PPO (sec. 29) | 94 % | 97 % | 97 % | 97 % | 96 % | **96.2 %** (95-97 %) | 95.0 % |
| **Munchausen DQN**, 3-step, 1M buffer | 93 % | 74 % | 90 % | 75 % | 82 % | **82.8 %** (76-90 %) | 85.2 % |
| A2C, entropy 0.01 + normalized advantages (sec. 31) | 48 % | 77 % | 85 % | 60 % | 54 % | **64.8 %** (53-77 %) | 67.6 % |
| Standard A2C (sec. 30) | 0 % | 38 % | 19 % | 0 % | 0 % | 11.4 % (0-27 %) | 11.2 % |
| Double DQN, 3-step, 1M buffer | 0 % | 0 % | - | - | - | 0 % | 0 % |
| Double DQN, 3-step, 200k buffer (sec. 33) | 0 % | 1 % | - | - | - | 0.5 % | 0.5 % |
| DQN, 3-step, 200k buffer (sec. 33) | 0 % | 0 % | - | - | - | 0 % | 1.5 % |

Mean validation wins during training:

| Steps | 1M | 2M | 3M | 4M | 5M | 6M | 7M | 8M |
|---|---|---|---|---|---|---|---|---|
| PPO | 3 % | 28 % | 57 % | 80 % | 88 % | 93 % | 96 % | 96 % |
| Munchausen DQN | 0 % | 1 % | 31 % | 68 % | 76 % | 77 % | 78 % | 83 % |
| A2C (sec. 31) | 0 % | 18 % | 18 % | 38 % | 49 % | 55 % | 62 % | 65 % |

![v1 level 3 learning curves](figures/v1_level3_learning_curves.png)

**Seed-level test** (exact permutation of the 5 + 5 last-checkpoint results, two-sided): PPO vs Munchausen DQN p = 0.008, PPO vs A2C
p = 0.008, Munchausen DQN vs A2C p = 0.07. So PPO is clearly first; Munchausen DQN above A2C is likely, not proven.

**How they play** (200 other fights with one part of the observation spoiled; hit rates on 40 fights each):

| Last checkpoint | Normal | Progress hidden | Kinds rotated | Cracks hidden | Slam hits | Quake hits | Lunge hits |
|---|---|---|---|---|---|---|---|
| Munchausen DQN, seeds 0-4 | 86.5 / 77.5 / 86 / 76.5 / 72.5 % | 0 % | 0 % | 28-47.5 % | 4-10 % | **36-46 %** | 8-12 % |
| Double DQN, 1M buffer, seeds 0-1 | 0 % | 0 % | 0 % | 0 % | 20-24 % | 44-57 % | 6-17 % |

Munchausen DQN wins only by reading the attacks, like PPO. Its weak point is the quake (PPO: 12-19 %). Double DQN learned the roll
but dies after about 28 s with about 200 of the boss's 300 HP left. Its bigger memory changed nothing.

**The gap between the best and the second action** (median, 60 fights per checkpoint, `action_gaps.txt` in the data folder):

| Steps | Double DQN: gap | wins | Munchausen DQN: gap | wins |
|---|---|---|---|---|
| 2M | 0.002 | 0 % | 0.007-0.011 | 0-2 % |
| 4M | 0.001 | 0 % | 0.014 | 58-80 % |
| 6M | 0.001 | 0 % | 0.009-0.014 | 70-87 % |

The gap is already 3-5 times wider at 2M steps, before Munchausen DQN wins, so the wins did not create it. This supports the
diagnosis of sections 19 and 33. It is not a proof: Munchausen widens gaps by design and also makes the target soft. Mistakes stay
expensive: with 2 % random moves its 6M checkpoints fall from 70-87 % to 38-50 %.

**Limits.**
- Munchausen DQN is not the standard DQN and must be named in full. Standard DQN and Double DQN with scaled inputs fail on this fight (see section 35 for raw inputs).
- Standard DQN was not run with the 1M buffer. Only Double DQN has exactly the same buffer and n-step as Munchausen DQN.
- 2 seeds for DQN and Double DQN, 5 for the others.
- Tuning was not equal: one PPO version, four A2C versions, and about ten short tests for the DQN family.
- Its predicted values are still a little too high (last 5 evaluations: 0.52-0.65 predicted, 0.34-0.51 obtained).

Data: `report/data/round20_munchausen_dqn_3step_buffer1M_level3_8M/`, `report/data/round20_double_dqn_3step_buffer1M_level3_8M/`.
Figure: `python implementation/analysis/plot_v1.py`.

## 34b. Two short measurements on the trained agents (22 Dec 2026, no new training)

**Random moves.** Wins (%) of the 5 PPO agents (last checkpoint, 100 test fights each) when a share of the moves is random:

| Share of random moves | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean |
|---|---|---|---|---|---|---|
| 0 % | 91 | 99 | 100 | 99 | 98 | 97.4 |
| 1 % | 80 | 91 | 90 | 86 | 85 | 86.4 |
| 2 % | 63 | 73 | 79 | 66 | 65 | 69.2 |
| 5 % | 14 | 37 | 30 | 18 | 26 | 25.0 |
| 10 % | 2 | 2 | 6 | 1 | 0 | 2.2 |
| 20 % | 0 | 0 | 0 | 0 | 0 | 0.0 |

5 % of random moves cost most of the wins, so epsilon-greedy exploration (epsilon 0.05 or more) almost never sees a win.

**The agents fight near the walls.** Share of the time that the player is closer than 60 px to a border of the arena
(60 test fights per agent, seeds 200000-200059; a player at a random place would give 23 %):

| | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|---|---|
| PPO | 94 % (left) | 65 % (bottom) | 67 % (bottom) | 35 % (top) | 60 % (bottom) |
| A2C, entropy 0.01 | 72 % (top left) | 72 % (top) | 14 % | 94 % (left) | 89 % (bottom) |
| Munchausen DQN | 64 % (top) | 70 % (bottom left) | 54 % (bottom) | 81 % (bottom) | 53 % (top left) |

- 14 of 15 agents are above the random 23 %, and each one has its own wall. No reward asks for it.
- The reading script gives 3 %, but it is not a clean contrast: it also has a favourite side, a little further from the wall.
- **Why the walls help was not measured.** Test to do: move the walls, or start the fights at other places.

Data: `report/data/round21_ppo_random_moves_and_place/`.

## 35. Correction: our input scaling was hurting DQN and Double DQN (22 Dec 2026)

Since section 28 every method standardizes its inputs with running statistics (`NormalizedMLP`). This was tested for imitating the
expert, never for DQN on the full fight. It was found while checking our DQN against CleanRL's.

**The update rule is right.** 300 updates on real fight data, our `dqn_update` against CleanRL's formula (and the Double DQN formula of its
paper) with the same Huber loss and clipping: weight difference exactly 0. Targets of 5,000 moves, ends of fights included: difference 0.

**The settings were the problem.** CartPole, 500k steps with CleanRL's settings, greedy score of the last network, 4 seeds:

| Version | Seeds 0-3 | Mean |
|---|---|---|
| CleanRL's recipe, written without our code | 500 / 500 / 500 / 264 | 441 |
| Ours, squared error, no clipping, raw inputs | 500 / 500 / 500 / 309 | 452 |
| Ours, squared error, no clipping | 500 / 500 / 157 / 473 | 408 |
| Ours, raw inputs | 488 / 500 / 68 / 147 | 301 |
| Ours, unchanged (Huber, clipping at 10, scaled inputs) | 113 / 156 / 263 / 73 | 151 |

The loss and the clipping matter on CartPole, where values reach about 100. In the fight the mean gradient norm never passes 0.4
(clipping starts at 10) and values stay near 1, so they should not matter there.

**On the full fight** (2M steps, 3-step rewards, 200k buffer, validation fights, mean of the last 4 evaluations):

| Version | Wins, seeds 0 / 1 | Boss HP left | Action gap at 2M |
|---|---|---|---|
| Double DQN, scaled inputs (sec. 33) | 0 / 0 % | 171 / 222 | 0.002 / 0.003 |
| **Double DQN, raw inputs** | **13 / 7 %** | 113 / 124 | 0.003 / 0.004 |
| **DQN, raw inputs** | **3 / 7 %** | 146 / 125 | 0.004 / 0.004 |
| CleanRL's recipe with its Atari settings, 1-step, raw inputs, 3 seeds (last evaluation, 50 fights) | 0 / 0 / 0 % | 214 / 219 / 214 | - |

**What this corrects.**
- The 0-1 % of DQN and Double DQN in sections 33-34 is the result of DQN **with our input scaling**, not of standard DQN. Do not quote it as such.
- After 2M steps, Double DQN with raw inputs is close to Munchausen DQN with scaled inputs (15 / 8 % with tau 0.003, 25 / 14 % with 0.01).
  So sections 33-34 cannot say that the learning rule alone explains the 82.8 %. That number itself stands.
- The small action gap is at most a part of the cause: raw inputs win fights with a gap only slightly wider.

**Why scaling may hurt (not tested).** 19 of the 44 inputs can reach 5 or more standard deviations, for example the boss's HP and phase 2, which
random play hardly ever moves. A better agent then feeds the network values far outside what it was trained on.

**Limits.** 2 seeds and 2M steps (8M steps and 5 seeds: section 36). Munchausen DQN with raw inputs was not run. CleanRL's recipe fails at 2M
steps with 1-step rewards, so raw inputs alone are not enough.

Data and scripts: `report/data/round21_input_scaling_check_2M/`.

## 36. DQN and Double DQN with raw inputs, 8M steps, 5 seeds (23 Dec 2026)

Commands: `dqn.py --n-step 3 --raw-inputs --steps 8000000` and the same with `--double`, seeds 0-4. All other settings are those of
the scaled runs of section 33, so for DQN and Double DQN the input scaling is the only change. All 10 runs ended without error.

**The comparison on the full fight** (level 3, 8M steps, 5 seeds, last checkpoint, 100 unseen fights, seeds 200000-200099):

| Method | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Wins at 2M | Wins at 4M | Wins at 8M: mean (95 % interval over seeds) | Best checkpoint |
|---|---|---|---|---|---|---|---|---|---|
| **PPO** | 94 % | 97 % | 97 % | 97 % | 96 % | 28.4 % (0-54) | 79.6 % (65-88) | **96.2 %** (95-97 %) | 95.0 % |
| Munchausen DQN, 1M buffer, scaled inputs | 93 % | 74 % | 90 % | 75 % | 82 % | 0.6 % (0-1) | 67.6 % (57-75) | **82.8 %** (76-90 %) | 85.2 % |
| A2C, entropy 0.01 + normalized advantages | 48 % | 77 % | 85 % | 60 % | 54 % | 18.2 % (0-35) | 37.8 % (0-67) | **64.8 %** (53-77 %) | 67.6 % |
| **DQN, raw inputs** | 29 % | 28 % | 29 % | 42 % | 25 % | 2.0 % (0-4) | 19.0 % (11-27) | **30.6 %** (27-37 %) | 33.4 % |
| **Double DQN, raw inputs** | 12 % | 22 % | 25 % | 25 % | 31 % | 5.4 % (2-9) | 24.6 % (11-41) | **23.0 %** (17-28 %) | 33.6 % |
| Standard A2C | 0 % | 38 % | 19 % | 0 % | 0 % | 0 % | 2.8 % (0-8) | 11.4 % (0-27 %) | 11.2 % |
| Double DQN, scaled inputs (sec. 33) | 0 % | 1 % | - | - | - | 0 % | 0 % | 0.5 % | 0.5 % |
| DQN, scaled inputs (sec. 33) | 0 % | 0 % | - | - | - | 0.5 % (0-1) | 0.5 % (0-1) | 0 % | 1.5 % |

Seed columns: last checkpoint at 8M steps. Wins at 2M and 4M: mean (min-max) of the seeds at the nearest evaluation, on the 100
*validation* fights played during training. The 8M column uses the 100 *unseen* fights, so compare the methods inside a column.

**Room for improvement.** At 8M steps PPO is close to the ceiling (96 %). At 2M it wins only 28 %, and its seeds go from 0 to 54 %, so a better
method can still show a gain in learning speed. The order also changes with the budget: at 2M steps A2C (18 %) is above Munchausen DQN (1 %),
at 4M it is below (38 against 68 %). Exact permutation tests, two-sided, not corrected for the 6 comparisons:

| | PPO vs Munchausen DQN | PPO vs A2C | Munchausen DQN vs A2C |
|---|---|---|---|
| 2M steps | p = 0.048 | p = 0.44 | p = 0.048 |
| 4M steps | p = 0.07 | p = 0.016 | p = 0.048 |

With 5 seeds, PPO is not proven faster than A2C at 2M steps, or than Munchausen DQN at 4M steps.

Mean validation wins during training:

| Steps | 1M | 2M | 3M | 4M | 5M | 6M | 7M | 8M |
|---|---|---|---|---|---|---|---|---|
| DQN, raw inputs | 0 % | 2 % | 5 % | 19 % | 19 % | 23 % | 23 % | 27 % |
| Double DQN, raw inputs | 0 % | 5 % | 12 % | 25 % | 26 % | 24 % | 22 % | 25 % |

![v1 level 3 learning curves](figures/v1_level3_learning_curves.png)

**What this shows.**
- **Our input scaling was the reason for the 0-1 %.** Every raw run wins 12-42 %, every scaled run 0-1 %.
- PPO, Munchausen DQN and A2C (entropy bonus) are each above DQN and above Double DQN (exact permutation test over the seeds, p = 0.008 each).
- **Double DQN is not better than DQN** here: 23.0 against 30.6 %, p = 0.11. The difference is not proven in either direction.
- DQN against standard A2C: p = 0.08. Not proven.
- Double DQN has stayed at 22-26 % since 4M steps. DQN still climbs slowly (19 to 27 %).

**They read the attacks** (200 other fights per agent, one part of the observation spoiled; hit rates on 40 fights each):

| Last checkpoint, seeds 0-4 | Normal | Progress hidden | Kinds rotated | Cracks hidden | Slam hits | Quake hits | Lunge hits |
|---|---|---|---|---|---|---|---|
| DQN, raw | 27 / 26 / 25 / 51.5 / 15 % | 0 % | 0 % | 3-7.5 % | 11-26 % | **35-52 %** | 6-18 % |
| Double DQN, raw | 14 / 26 / 25.5 / 26.5 / 17.5 % | 0 % | 0 % | 4-13 % | 7-17 % | **32-66 %** | 6-16 % |

They play like the other methods, but with more mistakes. The quake is again the attack that beats them (PPO: 12-19 % hits).

**What still limits them** (measured, but causes not separated by a test):
- *Values too high.* Last 5 evaluations, mean of the seeds: DQN predicts +0.56 and obtains -0.15, Double DQN +0.38 and -0.15 (Munchausen DQN:
  +0.58 and +0.45). Double DQN reduces the error, not enough to win more. The highest Q stays at 1.3, so nothing blows up.
- *Small action gap.* Median 0.004-0.006, against about 0.001 for the scaled Double DQN and 0.009-0.014 for Munchausen DQN.
- *Random moves are expensive.* With 2 % random moves (60 fights per agent) DQN falls from 30 to 9 %, Double DQN from 22 to 5 %.

**Limits.**
- Munchausen DQN used scaled inputs and a 1M buffer, DQN here raw inputs and a 200k buffer. With equal settings (scaled, 1M buffer) the comparison is
  Munchausen DQN 82.8 % against Double DQN 0 % (sec. 34). Munchausen DQN with raw inputs was not run.
- PPO and A2C with raw inputs were not run on the full fight, so we do not know if scaling helps them.
- Why the scaling hurts DQN was not tested.

Data: `report/data/round22_dqn_raw_3step_level3_8M/`, `report/data/round22_double_dqn_raw_3step_level3_8M/` (`audit.txt`, `action_gaps.txt` included).
Figure: `python implementation/analysis/plot_v1.py`.
