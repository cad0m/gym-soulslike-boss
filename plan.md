# Plan: step 1 of v1, write the acceptance tests first (branch `v1`), revised after an audit

**Goal:** build the tools that will judge v1 **before** any game change, and prove on v0 that they measure correctly.
At the end of step 1, `game.py`, `boss_env.py` and the training code are unchanged. Context: `report/V1_PLAN.md`,
`report/ENV_AUDIT.md`, `report/GAME_AUDIT.md`.

Step 1 decides whether v1 is judged correctly, so I audited this plan in 3 loops before building anything:
1. the plan against the code;
2. whether it measures the real claim;
3. a quick test of the fixes.

That test is `private/audit_probes_2026-12-21/cf_probe.py`, on 20 test fights.

---

## 0. Audit of the first draft of this plan

### Critical (the gate would give wrong answers)
| # | Problem in the first draft | Why it hurts | Fix in this version |
|---|---|---|---|
| A1 | The key gate metric was the **i-frame share** | In v1, a well-timed roll after the release can avoid the slam by **leaving** its 85 px circle on roll frames 11-12, after the 10 i-frames end. It would be counted "out of range", so a skilled agent could fail gate 2 | Main metric = **"late action"**: the player would have been hit if it had **frozen** 12 frames before the attack. This measures reacting at the right moment, whatever the movement. The i-frame share stays as a secondary number |
| A2 | "Out of range" relied on **code order**: `invincible()` is called only after the range check | A v1 change that calls `invincible()` first would count every rolling frame as an i-frame dodge. That inflates the key number silently | Classify by **counterfactual replay** (a copy of the game state, replayed with the player frozen, or with invincibility switched off). It no longer depends on how `game.py` orders its checks |
| A3 | The spacing gate ("attacks starting out of reach") used **v0 geometry** (the slam circle around the boss), measured on the **poker script** | v1's slam targets the player, so that geometry is wrong. And the poker never exploited spacing (0 wins in v0); the 64 % came from PPO. v1 could pass with the exploit still there | **"Free attack"** = standing still from the start of the tell would have been safe. It doesn't depend on the version. Measured on PPO at gate 2 and on the scripts at gate 1 |

**The fix was tested on v0** (20 test fights, so not final numbers):

| Agent | Attacks | Hit | Free (standing still was safe) | Avoided by a late action | Avoided by an earlier action | **Late share of avoided** |
|---|---|---|---|---|---|---|
| Rule-based | 308 | 5 % | 11 % | 53 % | 31 % | **56 %** |
| PPO γ0.99 s4 | 191 | 14 % | **54 %** | 17 % | 15 % | **19 %** |
| PPO γ0.997 s2 | 341 | 4 % | **52 %** | 14 % | 30 % | **15 %** |

It separates timing from spacing clearly, and it runs fast (5-8 s per 20 fights).

### High
| # | Problem | Fix |
|---|---|---|
| A4 | The share was defined two ways: V1_PLAN said "i-frame share **of avoided** attacks", while the draft's check B used "of all attacks" (53 %). Of avoided attacks it is 57 % | Every share is "**of avoided attacks**" unless it says otherwise. V1_PLAN sec. 5 updated to match |
| A5 | The attack boundary was "idle to idle", but v1 adds a stagger state, so an attack can end in "stagger" | An attack = from the boss leaving idle or stagger to the boss reaching idle or stagger again |
| A6 | Hit detection was "HP dropped, excluding flask frames". With v1's drinking, the flask is used at the start and the HP comes at the end, so a heal and a hit in the same frame could hide each other | Use the explicit hit signal: `s.hurt` set to `HURT_FLASH` (tested on v0). Contract: v1 sets it on every boss hit, and only then |
| A7 | The group B tests are "skipped while the feature is missing": a renamed constant would be skipped forever without anyone noticing | The runner lists every skip by name. **Step 2 is done only when 0 tests are skipped** |
| A8 | Tests A4 (constructed v0 states) and A5 (the reward formula) were called "invariants" but depend on the version | Moved to a version-specific group. The invariant check becomes "the replay tool agrees with the real damage events" |
| A9 | 100 fights give ±8-10 points of noise, so results near a target are a coin flip | Scripted gates use **200 fights** (cheap). Every rate is printed with a 95 % Wilson interval. Rule: pass if the point estimate meets the target, and flag it if the interval crosses the target |

### Medium and low
- **A10:** `balance.apply()` changes game constants and `baselines.ROLL_WHEN` globally, and `State`'s default values are
  fixed when `game.py` is imported. So `check_design` never calls `apply`, runs each agent in a fresh process, and the
  tests never change constants inside the test process.
- **A11:** the scripted exploit agents are weak: the poker won 0 % in v0 while PPO exploited spacing. Passing gate 1
  does **not** prove there is no exploit. Gate 2 (PPO's free-attack and late-action shares) is the real test. Both
  plans now say so.
- **A12:** the face-tank's "best of 6 heal thresholds" is picked on the same fights. That is fine as a worst case,
  labeled as an upper bound.
- **A13:** check A must be **exact** (the code is deterministic): 753 / 461 / 788 attacks and the same percentages, not
  "close".
- **A14:** v0 checkpoints work only with v0's 29 inputs. Run check A before step 2 changes the observation.
- **A15:** greedy only. Add `--sampled` (ENV H3).
- **A16:** the replay window = `RELEASE_FRAMES` if it exists, else 12 frames (0.2 s). It is printed in the output.
- **A17:** `tests/test_game.py` needs `implementation/` on `sys.path` for the rule-based agent. Formatting uses ruff
  through `uvx`, which may download ruff (used before).

---

## 1. What gets built

| File | Purpose |
|---|---|
| `implementation/analysis/dodge_stats.py` | Sorts every boss attack: **hit / free / avoided by a late action / avoided by an earlier action**. Each avoided one is also split into "i-frames saved it" vs "moved out". Per attack kind, delayed vs on time, greedy or `--sampled` |
| `implementation/analysis/check_design.py` | Scripted agents on 200 fights; PASS/FAIL with Wilson intervals against gate 1 |
| `tests/test_game.py` | Assert-based tests (stdlib) in 3 groups: invariant / version-specific / v1 spec |
| `implementation/balance.py` | Gets `away_dir`, `kiter` and `poker` (moved from the audit probe, unchanged) |

No new dependencies. Same style as `fight_stats.py`: `sys.path.insert` of `implementation/`, plain `argv`, a usage
docstring.

## 2. `dodge_stats.py`: how it measures (version-independent)
```
python analysis/dodge_stats.py <checkpoint | rule-based | name of a balance agent> [...] [--fights 50] [--seed 200000] [--sampled]
```
- Wrap `g.update`. Before each frame, keep a copy of the state, only for the current attack.
- **Attack:** from the boss leaving `idle` or `stagger` to reaching `idle` or `stagger` again.
- **Hit:** `s.hurt` became `HURT_FLASH` during the attack.
- **Free:** replay from the copy taken at the start of the tell, with the player idle. If there is no hit, the attack
  was free.
- **Late action:** the attack is not a hit and not free, and replaying from the copy taken `WINDOW` frames before the
  boss's `attack` state, with the player idle, **does** give a hit. If it gives no hit, it was an earlier action.
- **I-frames saved it:** on frames where the player was invincible during the attack, replay that frame with
  `invincible` forced to False. A hit means the i-frames saved it; otherwise the player moved out.
- **Delayed:** the boss's `boss_hold` > 0 when the tell starts. Contract: v1 keeps a field named `boss_hold`.
- **Printed:**
  - counts and shares per attack kind and in total;
  - **late share of avoided** (the gate metric);
  - free share;
  - i-frame share of avoided (secondary);
  - delayed vs on time.

## 3. `check_design.py`
```
python analysis/check_design.py [--fights 200] [--seed 500000]
```
- **Agents:** rule-based, face-tank (best of heal thresholds 0.3-0.8, labeled as an upper bound), poker, kiter, blind
  roller, roll spammer, random. Each runs in its own process (`maxtasksperchild=1`).
- **Thresholds** are constants at the top of the file, copied from V1_PLAN sec. 5 (revised):

  | Agent | Gate 1 target |
  |---|---|
  | rule-based | wins ≥ 70 %, **late share of avoided ≥ 60 %**, free share ≤ 10 % |
  | face-tank | ≤ 10 % |
  | poker, kiter | ≤ 10 % wins |
  | blind roller, roll spammer | ≤ 5 % |
  | random | 0 % |

- Every rate is printed with its 95 % Wilson interval, plus PASS / FAIL / BORDERLINE.

## 4. `tests/test_game.py`
| Group | Tests | Must |
|---|---|---|
| **Invariant** (v0 and v1) | determinism; repeatable `reset(seed)`; observation shape, dtype and bounds; `check_env`; HP never below 0; **every hit seen in play matches a `hurt` signal, and the replay tool agrees with the real outcome** on 5 rule-based fights | pass |
| **Version-specific** | the reward identity: v0 formula now; the v1 formula (γΦ′ − Φ) is added at step 3 | pass for the current version |
| **v1 spec** (skipped while the feature is missing, every skip listed) | release length and the hit frame; the target tracks, then freezes at the release; the slam hits around the locked target; every chosen attack threatens a standing player (the "free" test, 1,000 tells); a stagger only after a true i-frame save, then ×2 damage; drinking busy for `DRINK_FRAMES`, slow, +45 at the end; `step()` after the end and invalid actions raise errors | all pass, **0 skips**, at the end of step 2 |

## 5. Order and checks
1. Move `away_dir`, `kiter` and `poker` into `balance.py`.
   - **Check:** the agents give the same win rates as the audit (kiter 0 %, poker 0 % on 100 fights from 500000).
2. Write `dodge_stats.py`.
   - **Check A (exact):** on 50 test fights from 200000, the old 3-way numbers must match the audit exactly
     (rule-based 753 attacks, 6 / 53 / 40 %; PPO s4 461, 14 / 3 / 83 %; PPO 0.997 s2 788, 5 / <1 / 95 %).
   - Then record the new v0 reference numbers (late share, free share) on the same fights.
3. Write `check_design.py`.
   - **Check B:** on v0 it gives rule-based 80 %, face-tank 31 % (or near it at 200 fights), poker 0 %, kiter 0 %,
     blind roller about 3 %, roll spammer 0 %, random 0 %.
   - It must print FAIL for the face-tank and for the rule-based late share, if that is under 60 %.
4. Write `tests/test_game.py`.
   - **Check C:** on v0, the invariant and v0 tests pass, every v1 spec test is skipped, and the skips are listed.
5. Update V1_PLAN sec. 5 to the new metrics (late share, free share, Wilson intervals, 200 fights).
6. Format with ruff. Nothing is committed: you review the diff.

**Done when:** checks A, B and C pass, and the v0 reference numbers are written into V1_PLAN sec. 5 as the "before"
column.

**Time:** about 1.5-2 h. No training.

---

## 6. New gate 2 metrics (PPO smoke test), for V1_PLAN sec. 5
| Check | v0 reference (20 test fights) | Target |
|---|---|---|
| Win rate on the test fights, final checkpoint | 94 / 97 % (s4 / 0.997 s2) | ≥ 50 % for at least 1 seed |
| **Late share of avoided attacks** | 15-19 % | **≥ 50 %** |
| **Free share of attacks** | 52-54 % | **≤ 15 %** |
| Timeouts | ≤ 10 % | ≤ 10 % |
