# v1 plan: fix every critical issue and make the game better (21 Dec 2026)

This plan is built from `ENV_AUDIT.md` (C1-C8, H1-H11, M, L) and `GAME_AUDIT.md` (P1-P4). Nothing is implemented yet.
v0 stays untouched as the base, and as the fallback for the talk on 24 Dec.

---

## 1. Planning loop: draft, critique, revise
I wrote a first plan, attacked it, and revised it 3 times. The final plan (sec. 3-6) keeps the lessons.

| Loop | Draft idea | Problem found | Revision |
|---|---|---|---|
| 1 | Shrink the slam and sweep room and speed up wind-ups (constants only) | The what-if simulation showed it hurts the timed-roll script as much as the spacing play (80 % → 21-55 %) | Change **mechanics**, not constants |
| 1 | Pick attacks without looking at distance | A sweep chosen at long range still misses, so it is still a free attack. The real problem is not "depends on distance" but "**some chosen attacks can't reach**" | Rule: **every attack the boss picks must be able to hit at the current distance** |
| 2 | "Truly hide" the delay | Impossible in principle. Once the normal telegraph ends without a hit, the agent always knows a delay is happening. Hiding the timer only creates unreadable noise | Use the Souls answer: a **variable hidden hold, then a short visible "release"** (the swing). The skill becomes "react to the release" |
| 2 | A ground-targeted slam that locks early | If it locks early, walking out still works (spacing again) | **Lock the target at the release**, with the hit 12 frames later. Walking covers 44 px in 12 frames, less than the 85 px radius, so **only a roll after the release works**. Timing becomes necessary by construction |
| 2 | Perfect-dodge stagger | A blind roller rolling all the time could farm staggers | The gate checks blind roller and roll spam. Stamina (4 rolls max) already limits it |
| 3 | Reward r = Φ' − Φ with a timeout penalty | Not potential-based (the lead bonus of C5). If Φ(terminal) = 0, dealing damage sums to zero | r = **γΦ(s') − Φ(s)**, including the final step: the return becomes "win (+ HP left), discounted by time", with no running lead bonus |
| 3 | Timeout terminal with −1 | At gamma 0.99, a −1 at step 1350 is worth about 0 from the start, so stalling early is still cheap | Keep a time penalty, put "time left" in the observation (Markov), and **test stalling in gate 2**. If PPO stalls, raise c to 0.003 (one documented knob) |
| 3 | Change everything, then train once | If PPO fails, we can't tell which change caused it | Build in **layers, each checked by scripts** (sec. 4). Only the last step needs RL |
| 3 | Keep the training code unchanged | The critic is not saved (H10), the env hash misses `boss_env.py` (M3), and evaluation is greedy only (H3) | Small training-code changes, in their own step (step 5) |

---

## 2. Fixed rules for the whole v1 work
- **v0 is frozen:** git tag `v0` on the current `main`. v1 lives on the branch `v1`. Nothing is merged before your review.
- **Same project rules as always:** the same budget, seeds and settings for every method; no invented numbers; v1 results in
  separate folders (`results/<algo>_v1`).
- **No tuning on the final test fights:** tuning uses seeds 500000+. The final numbers use seeds **600000+**, used only
  once.
- **Each step ends with its check passing**, or the step is redone. At most 3 tuning loops per gate, then the fallback.
- **I propose; you approve each gate result** before the next training step.

---

## 3. Target design v1 (the numbers to implement)
The core loop becomes: **read the telegraph → wait for the release → roll at the right moment → a perfect dodge
staggers the boss → punish or heal in the opening → repeat.**

| Mechanic | v0 | v1 | Fixes |
|---|---|---|---|
| Wind-up | one telegraph, then the hit | **tell** (kind visible, target tracks the player) → **hidden hold** 0-30 frames (40 % of attacks) → **release** 12 frames, visible, target locked → hit | C1, C2, C3 |
| Slam | circle of 150 px around the boss | **ground-targeted** circle of **85 px** on the player's position, locked at the release | C1, C2 |
| Sweep | aim locked at the wind-up start | aim **tracks until the release**; range 185 px, cone 130° | C1, C2 |
| Lunge | target locked 15 frames before | locks at the release (12 frames before); charge length = distance to target + 40 px (max 400) | C2 |
| Attack choice | closer than 170: sweep/slam; else slam 35 % / lunge 65 % | closer than 170: sweep 40 / slam 40 / lunge 20; else slam 50 / lunge 50. **Every pick can reach** | C2 |
| Tell lengths | slam 48, sweep 40, lunge 54 | slam 36, sweep 28, lunge 42, plus 12 release (the totals stay about the same) | — |
| Perfect dodge | nothing | invincible on the boss's hit frame → boss **staggered 36 frames**, takes **×2 damage** | C1 (makes timing *optimal*) |
| Healing | instant +45 | **drink 36 frames:** move ×0.3, no roll or attack; +45 at the end; an idle boss within 200 px attacks at once | H1 |
| Phase 2 | tell and recover ×0.65, combos 25 % | same, but the release stays 12 frames (fair) | — |
| Observation | 29 values; facing (dead); no time left; no roll direction | + time left, + roll direction, + release flag, + stagger flag, "target dx/dy" = the current attack's target; facing kept (it becomes meaningful in Stage 2) | C4, M1 |
| Reward | Φ' − Φ − c, ±1 | **γΦ(s') − Φ(s) − c, ±1**, timeout = terminal −1, gamma passed to the env | C4, C5, H1 |
| API | `step` after the end pays ±1 again; `step(-1)` = heal | both raise errors; `gym.register("BossFight-v1")` | M2, M4 |

**Why the hit lands 12 frames after the release:**
- Decisions happen every 4 frames, so the agent sees the release 0-3 frames late.
- A roll's i-frames last 10 frames.
- Rolling at the first or second decision after the release covers the hit frame. That is 2-3 chances: hard but fair.
- Walking moves 44 px in 12 frames, less than the 85 px slam radius. Rolling moves 104 px, which is enough.

---

## 4. Order of work (each step: what, which files, the check, rough time)

**Step 0. Safety and v0 text** (~30 min, no training)
- Tag `v0`; create the branch `v1`.
- On `main`, fix the public README wording (C6, C3) and the REPORT errors (C7, C8, M9, H6, M6, M11).
- Stop tracking `first_win.py` (M10).
- Add the related work (H11).
- **Check:** `git diff` reviewed by you. **You commit and push.**

**Step 1. Write the acceptance tests first** (~1 h)
- Turn the audit probes into public tools:
  - `implementation/analysis/dodge_stats.py`: the hit / i-frame / out-of-range share per attack, delayed vs on time;
  - `implementation/analysis/check_design.py`: runs every scripted agent and prints PASS/FAIL against the gate tables
    (sec. 5).
- Add `tests/test_game.py` (stdlib asserts): determinism, release timing, target lock, stagger trigger, drinking time,
  `step` after the end raising an error.
- **Check:** run on v0. The current numbers must come out (rule-based 80 %, face-tank 31 %, PPO i-frames at most 3 %),
  which proves the tools work.

**Step 2. Game mechanics, one layer at a time** (`game.py` + `render.py` telegraphs; ~3-4 h)

After each layer, run `tests/test_game.py` and `check_design.py`, and log the numbers.

| Layer | Change | Quick check after the layer |
|---|---|---|
| 2a | tell → hold → release phases; the target tracks until the release | the release always lasts 12 frames; hit frame = release + 12 |
| 2b | ground-targeted slam; sweep aim tracks; lunge length | spacing poker and kiter: wins at most 10 % |
| 2c | attack choice "every pick can reach" | share of attacks that start out of reach close to 0 |
| 2d | perfect-dodge stagger and double damage | the stagger fires only on true i-frame dodges (test) |
| 2e | the drinking commitment and the heal punish | face-tank at most 10 % |
| 2f | `render.py`: draw the locked target, the release flash, the stagger and the drinking | `python play.py`: you play 5 fights and say if it is readable and fair |

**Step 3. Environment** (`boss_env.py`; ~1 h)
- the new observations, the γ-potential reward, terminal timeout, the errors and the registration;
- a new `OBS_NAMES`, so `N_OBS` changes and every caller sees it through `common.py`.
- **Check:**
  - `python boss_env.py` (`check_env`);
  - the reward identity test: on recorded fights, the sum of rewards equals γ^T Φ_T + γ^(T−1) B − c·Σγ^t (no lead
    term);
  - random agent 0 %.

**Step 4. Rule-based agent for v1** (`baselines.py`; ~1 h)
- Re-tune it: wait for the release, roll toward the open side, attack during staggers, drink only in openings.
- Tune on seeds 500000+ only.
- It is the "skilled player" reference, so it must reach gate 1.

**Step 5. Training code** (`common.py`, `ppo.py`, `a2c.py`, `dqn.py`; ~1 h)
- Save the critic (H10).
- The JSON stores the hashes of `game.py` and `boss_env.py` plus library versions; pin `requirements.txt` (M3).
- `finish()` tests greedy **and** sampled actions (H3).
- The env gets `gamma` from each script.
- A2C uses RMSprop (eps 1e-5, the SB3 default) (M7).
- Results go to `<algo>_v1`.
- **Check:** 50k steps for each method runs; rerunning one is bit-identical (determinism kept).

**Step 6. Gate 1, scripted** (~1 h, a loop of at most 3 rounds)
- Run `check_design.py` on seeds 500000+.
- If something fails, adjust only the sec. 3 numbers (release frames, slam radius, stagger length), and log every
  change.

**Step 7. Gate 2, PPO smoke test** (2 seeds × 4M, ~45 min)
- Run `dodge_stats.py` and `fight_stats.py` on the final checkpoints.
- If PPO stalls, apply the c = 0.003 rule and retry once.
- Pass = sec. 5.

**Step 8. Full run** (~4-5 h overnight)
- 4 methods × 5 seeds × 4M, γ 0.99, plus the baselines.

**Step 9. Evaluation and writing** (~half a day)
- test fights; final fresh fights 600000+ (once); robustness (sticky actions, noise, random start, faster boss);
  `dodge_stats`; fight stats; GIFs; learning curves;
- 5-run means, IQM and bootstrap intervals; greedy and sampled;
- REPORT sec. 26 (v1); README v1 table; talk slides.
- **Check:** every number in the text is traced to a file (claims audit, again).

---

## 5. Gates (fixed now, before any code)
**Revised 21 Dec after the audit of `plan.md`:**
- the main metric is now the **late share of avoided attacks**: avoided, but a player frozen 12 frames before the
  attack would have been hit;
- the **free share** (standing still from the start of the tell would have been safe) replaces "out of reach";
- the i-frame share becomes secondary;
- scripted gates use 200 fights with Wilson intervals.

The revised targets are in `plan.md` sec. 3 and 6 and replace the tables below where they differ.

**Gate 1, scripted, seeds 500000+:**

| Agent | Target |
|---|---|
| Rule-based v1 | wins at least 70 %; i-frame share of avoided attacks at least 60 % |
| Face-tank (best heal threshold) | at most 10 % |
| Spacing poker, kiter | at most 10 % wins |
| Blind roller, roll spammer | at most 5 % |
| Random | 0 % |
| Share of attacks starting out of reach (spacing script) | at most 10 % |

**Gate 2, PPO 2 seeds × 4M:**

| Check | Target |
|---|---|
| Win rate on the test fights, final checkpoint | at least 50 % for at least 1 seed |
| I-frame share of avoided attacks | **at least 50 %** (v0: at most 3 %) |
| Timeouts | at most 10 % |

**Deadline rule:** if gate 1 fails after 3 tuning rounds, or gate 2 fails by the end of 22 Dec, the talk uses v0 (with
the step 0 text fixes), and v1 continues for the full paper.

---

## 6. What is NOT in v1 (Stage 2, for the full paper)
- modes (`dodge_trial`, `fight_hard`, `fight_random`) and constructor arguments (P3);
- random start positions (H4); the directional player attack (P4);
- 10 seeds, the IQM as the main statistic, the human score (M5);
- a longer budget or a curriculum (H7);
- orthogonal init (L1).

**Risks I accept:**
- Many changes at once, so v1 vs v0 is not an ablation of single changes. It is a new environment version, and the
  paper reports it that way.
- The c = 0.003 fallback adds one tuned number. It is documented if used.
