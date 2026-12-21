# Game design audit: how to make the boss fight a better RL testbed (21 Dec 2026)

Audit only: `game.py`, `boss_env.py` and all results are unchanged. The "what-if" numbers below come from changing game
constants **in memory** inside a test script. Scripts: `private/audit_probes_2026-12-21/design_whatif.py` and
`audit_probe3_agents.py`. They use 100 fresh fights (seeds 500000+).

**Sources of design principles:**
- The `game-design` skill of `sickn33/agentic-awesome-skills` (path `skills/game-development/game-design/SKILL.md`). I
  read it on GitHub but did not install it: `npx get-skill add` downloads and runs third-party code, so you have to run
  that yourself. Its sections are the core loop (action → feedback → reward → repeat), the GDD, player psychology and
  reward schedules, difficulty and flow ("too hard → frustration, too easy → boredom"), progression and pacing ("early
  wins, gradually increase challenge, rest beats, meaningful choices") and anti-patterns ("allow player expression",
  "playtest constantly").
- Standard Souls-like boss-design conventions: readable telegraphs, honest hitboxes, punish windows, commitment,
  stamina economy, delayed attacks, phase escalation.
- The RL benchmark principles and measurements of `report/ENV_AUDIT.md` (referred to below as ENV C1, ENV H7, etc.).

**Your goal (from the abstract):** a fast, reproducible boss fight that isolates one skill, *reading telegraphed
attacks and dodging at the right moment*, so RL methods can be compared on it.

---

## Verdict in 5 lines
1. As a **game**, the design is solid:
   - three attacks with distinct telegraphs and wind-ups;
   - a stamina economy;
   - limited flasks;
   - a second phase that escalates;
   - delayed attacks.
2. As a **testbed for "timed dodges"**, it fails. The best agents win by **spacing** (ENV C1: 83-95 % of attacks avoided
   out of range, at most 3 % by i-frames), because the game gives more room to walk or roll away early than to roll
   through a hit (ENV C2).
3. **Changing numbers alone doesn't fix it.** Every constant change I simulated that shrinks the spacing room also hurts
   the timed-roll agent just as much (sec. 5). The fix has to be in the **mechanics**: tracking attacks, a reward for a
   perfect dodge, and attack choice that doesn't depend on distance.
4. The game also needs **commitment on healing** and a **consistent time limit**, because healing and stalling are the
   two other exploits the agents found.
5. The strongest upgrade for the paper is to turn the one fight into a **small suite of modes**: a dodge trial, the full
   fight and a hard fight. Each mode measures one skill, the way bsuite does.

---

## 1. What the game is (design inventory)

**Core loop (one boss cycle, about 1.5-2.5 s):**
1. The boss idles and chases you (0.5-1.0 s).
2. It telegraphs an attack (0.67-0.9 s).
3. The attack lands (0.35 s).
4. You punish it during its recovery, then repeat.

A fight takes 15-45 s for a winning agent. The time limit is 90 s.

| System | Numbers (`game.py`) | Design role |
|---|---|---|
| Player | 100 HP, speed 220 px/s, 2 flasks of +45 HP (instant) | survive, punish |
| Attack | 20 stamina, 18 frames, hits on frame 6, range 110 px, **all directions**, 12 damage (9 hits to win) | the punish |
| Roll | 25 stamina, 21 frames, 520 px/s (182 px), **i-frames: the first 10 frames** | the dodge |
| Stamina | 100 max, +35/s when not acting (full again in about 2.9 s); 4 rolls in a row max | the pacing limit |
| Slam | 70 damage, circle of 150 px around the boss, wind-up 48 frames, hits on 1 frame | the punishing attack |
| Sweep | 56 damage, 130° cone of 185 px, wind-up 40 frames, aim locked at the start | the fast attack |
| Lunge | 60 damage, a 55 px-wide charge over 228 px, wind-up 54 frames, target locks 15 frames before | the gap closer |
| Attack choice | player closer than 170 px: sweep or slam, 50/50; else slam 35 % / lunge 65 % | **depends on distance** |
| Delays | 40 % of wind-ups are held 6-30 more frames | the feint |
| Phase 2 (boss HP at or below 50) | wind-ups and recoveries ×0.65, 25 % chance to chain the next attack | escalation |
| Boss movement | chases at 90 px/s only while idle (the player is 2.4× faster) | pressure |

---

## 2. Audit against the skill's principles

| Principle (skill) | This game | Status |
|---|---|---|
| **Core loop:** action → feedback → reward → repeat | Clear loop. Each hit gives feedback (flash, HP bar) and a reward (+0.12) | ✅ |
| **Feedback** | Hurt flashes, boss flash, a telegraph per attack (filling red circle, cone, locking corridor). For the agent: wind-up progress and the attack type are observed | ✅, but the delay "leaks" (ENV C3) |
| **Reward schedule** (fixed vs variable) | Fixed per hit, +1 at the end. Healing is also rewarded (+0.45), which pays for the wrong behavior (ENV H1) | ⚠️ |
| **Flow** (not too hard, not too easy) | Random agent 0 %, scripts 0-31 %, the timer-reading script 80 %, PPO 64-98 %: in the flow channel for PPO. A2C and DQN never find wins in 4M steps | ✅ for PPO, ❌ for the others |
| **Balancing strategies** (dynamic / selection / accessibility) | One fixed difficulty, no modes, no knobs in the constructor (ENV H5) | ❌ |
| **Progression** | One fight, no curriculum. For RL, the first sustained wins come only at 1.4-3.1M steps (ENV H7): there are no "early wins" to learn from | ❌ for learning speed |
| **Pacing: rest beats between intensity** | The recovery after each attack (0.5-1.0 s) is the rest beat. Phase 2 compresses it (×0.65) and adds combos | ✅ |
| **Pacing: meaningful choices** | When to heal, how to spend stamina, when to commit to an attack | ⚠️ healing has no cost, so it is not a real choice |
| **Anti-pattern: "force one way to play" vs "allow player expression"** | Three styles win: spacing, tank-and-heal, timed rolls | ✅ for a game, ❌ for a testbed: a benchmark that measures one skill must **not** let other styles win as much (sec. 4) |
| **Anti-pattern: "design in isolation" → playtest** | Balanced with scripts and RL, but no human playtest and no human score (ENV M5) | ⚠️ |

---

## 3. Audit against Souls-like boss-design conventions

| Convention | This game | Status and why it matters |
|---|---|---|
| Every attack has a readable, unique telegraph | Circle, cone and corridor, each with its own wind-up length | ✅ |
| Hitboxes are honest | Slam: 1-frame check on a 150 px circle. Sweep: 1 frame on the cone. Lunge: the whole charge | ✅ |
| **Punish window after the boss attacks** | Recovery of 0.5-1.0 s (phase 2: 0.33-0.65 s) | ✅ |
| **Dodging is the efficient answer, not just one answer** | Walking or rolling *away* early is easier: 20-37 frames of room vs the 10-frame i-frame window (ENV C2) | ❌ **core problem** |
| Attacks punish distance as well as proximity | Only the lunge reaches far (282 px), and from beyond 170 px the boss can't choose a sweep. 64 % of the slams PPO sees start out of range | ❌ the player picks which attacks happen |
| Healing is a commitment the boss can punish | Instant, no animation, never punished | ❌ the tank-and-heal exploit (ENV H1) |
| Delayed attacks punish panic rolls | Present (40 %, 0.1-0.5 s), but the start of a delay shows in the observation (ENV C3) | ⚠️ |
| Stamina limits spamming | Roll spam: 0 % wins; blind roller: 3 % | ✅ |
| Attacks need facing and commitment | The player's attack hits in a full circle, with no facing check, and the "facing" input does nothing (ENV M1) | ⚠️ simpler than a Souls game; fine for RL, but remove the dead inputs |
| Phase 2 escalates | Faster wind-ups and combos at 50 % HP | ✅ |
| The arena creates positional decisions | An open rectangle, and the boss chases slower than the player walks: kiting is always possible | ⚠️ |

---

## 4. The central tension: a good game vs a good testbed

The skill's anti-pattern list says "allow player expression". That is right for a game, and exactly wrong for a
benchmark that claims to isolate a skill. Today, three different styles win:

| Style | Example | Win rate | Uses the target skill? |
|---|---|---|---|
| Spacing plus counter-attack | PPO (all good seeds) | 64-98 % | reads attacks: yes; times dodges: **no** (at most 3 % i-frames) |
| Tank and heal | A2C gamma 0.997 seed 2 (about 3 rolls per fight) | 74-85 % | **no** |
| Timed rolls | the rule-based script | 80 % | yes (53 % i-frame dodges) |

If the paper says "timed dodges", the game has to make timed dodges the **best** strategy, by a clear margin. Two honest
ways to get there:
- **(A) Change the claim**, no code: "reading and *avoiding* telegraphed attacks". The current game supports that, and
  all current results stay valid.
- **(B) Change the mechanics** (sec. 6) so timing wins, then retrain. This needs a new experiment round.

---

## 5. What-if simulation: changing constants alone doesn't work
Each variant changes constants in memory and scores scripted agents on the same 100 fresh fights. "Escape room" is the
number of frames left to leave range by walking / by rolling, starting in contact; the i-frame window is 10.

| Variant | Escape room (walk / roll): slam p1, slam p2, sweep p1, sweep p2 | Timed-roll script | Face-tank | Spacing poker | Kiter | Blind roller |
|---|---|---|---|---|---|---|
| V0 current game | +23/+37, +6/+20, +5/+25, −9/+11 | **80 %** | 31 % | 0 % | 0 % | 3 % |
| V1 bigger slam and sweep (200 / 230 px) | +9/+31, −8/+14, −7/+20, −21/+6 | 55 % | 31 % | 0 % | 0 % | 1 % |
| V2 wind-ups ×0.75 | +11/+25, −2/+12, −5/+15, −15/+5 | 50 % | **3 %** | 1 % | 0 % | 3 % |
| V3 player walks at 170 px/s | +16/+37, −1/+20, −5/+25, −19/+11 | 41 % | 15 % | 1 % | 0 % | 4 % |
| V4 = V1 + V2 | −3/+19, −16/+6, −17/+10, −27/+0 | 22 % | 3 % | 0 % | 0 % | 1 % |
| V5 = V1 + V3 | −2/+31, −19/+14, −20/+20, −34/+6 | 21 % | 15 % | 0 % | 0 % | 3 % |
| V6 longer lunge (900 px/s, reach 370 px) | same as V0 | 91 % | 39 % | 7 % | 0 % | 8 % |

**Reading:**
- Shrinking the room to escape (V1-V5) **hurts the timed-roll script as much as anything else**: 80 % drops to 21-55 %.
  That script also rolls *away* (40 % of its avoided attacks are out of range, ENV C1), so smaller room hits it too.
  Constant changes can't separate "timing" from "spacing".
- Shorter wind-ups (V2) kill the face-tank (31 % → 3 %). That one is useful on its own.
- A longer lunge (V6) makes the game *easier* for every script, because the lunge then carries the boss far past the
  player.
- **Caveat:** the timed-roll script was tuned on the current game (its `ROLL_WHEN` threshold). In V1-V5 it would need
  re-tuning before its numbers are a fair "upper bound". So treat these as directions, not final values.

---

## 6. Recommendations, by priority (what, why, expected effect, how to check, cost)

### P1: make the timed dodge the best answer (the core of your claim)

**P1.1 Tracking or ground-targeted attacks.** The slam should land on **the player's position locked shortly before
impact** (like the lunge's 15-frame lock), not on a circle around the boss. Let the sweep aim track until a late lock.
- **Why:** distance from the boss stops being safe. The only answers are to leave the marked area after the lock, which
  is a short window, or to roll through it with i-frames. That is the skill you want.
- **Expected:** the spacing share drops, and the i-frame share of winning agents rises.
- **Check:** run the ENV C1 hit/i-frame/out-of-range probe on retrained PPO. Target: i-frame share at least 50 % for
  any agent that wins at least 70 %.
- **Cost:** about 15 lines in `game.py` (the slam stores a target like the lunge's `tx, ty`), plus a new telegraph
  drawing in `render.py`. Needs retraining.

**P1.2 Choose attacks without looking at distance** (uniform, or a fixed pattern with random delays).
- **Why:** today the player controls which attacks happen (beyond 170 px there is never a sweep, and slams whiff), and
  PPO uses this 64-71 % of the time.
- **Check:** the share of attacks that start already out of range should drop from 64 % toward 0.
- **Cost:** about 5 lines. Needs retraining.

**P1.3 Reward the perfect dodge** (a "riposte" or "witch time" window). If the player is in i-frames on the boss's hit
frame, the boss is staggered for, say, 30 frames and takes double damage.
- **Why:** this makes timing *optimal*, not just *possible*, and gives RL a clear, learnable signal: a dense reward
  right after the skill. Sekiro's deflect and Bayonetta's witch time use the same idea.
- **Check:** the win time and win rate of the timed-roll script should rise clearly above spacing styles.
- **Cost:** about 10 lines. Needs retraining.
- **Risk:** it could become the only strategy, which is fine for this testbed.

**P1.4 Close the delay leak** (ENV C3). Either show the delay honestly (add "held" to the observation and change the
text), or really hide it: draw the total wind-up as a random length so "timer at 0" never shows up.
- **Cost:** about 5 lines.

### P2: remove the other exploits

**P2.1 Healing is a commitment:** for example, 40 frames busy, moving at 30 % speed, and the boss starts an attack if
it is idle while the player heals in range.
- **Why:** it kills the tank-and-heal style and makes healing a real choice (the skill's "meaningful choices").
- **Check:** the face-tank script ends up at 10 % or less.
- **Cost:** about 10 lines.
- Shorter wind-ups (V2) already brought the face-tank down to 3 %, so P2.1 may not even be needed alongside them.

**P2.2 Consistent time limit and reward** (ENV C4, C5, H1):
- put "time left" in the observation and treat the timeout as terminal with a penalty (Pardo et al.);
- use potential-based shaping γΦ(s') − Φ(s), which also removes the free reward from healing.
- **Cost:** about 10 lines in `boss_env.py`. Needs retraining.

**P2.3 Faster chase or a smaller arena**, so kiting costs more. Minor, so try it last.

### P3: make it a benchmark, not one fight

**P3.1 A suite of modes** passed to the constructor (`BossFightEnv(mode=...)`), each measuring one skill:

| Mode | What it isolates | Success metric |
|---|---|---|
| `dodge_trial` | The boss is invulnerable and attacks N times; reward for each attack survived; only rolling and moving count | share of attacks avoided by i-frames |
| `fight` (default) | the full fight | win rate, fight length, HP left |
| `fight_hard` | phase-2 speed from the start, more delays | win rate |
| `fight_random` | random start positions, random constants within ±10 % | generalization gap vs `fight` |

- **Why:** this is the bsuite and Procgen idea. It answers the reviewer question "does it really test timing?" with a
  number, and gives "early wins" (the skill's pacing principle) through a **curriculum**: `dodge_trial` first, then
  `fight`. That may cut PPO's 1.4-3.1M-step wait for its first wins and reduce seed variance (ENV H7).
- **Cost:** about 60-100 lines. New experiments.

**P3.2 Difficulty knobs as constructor arguments**, not module globals (ENV H5), so variants can run side by side.

**P3.3 Human playtest and human score:** about 20 fights per person with `play.py`. This gives the "playtest constantly"
anti-pattern check, a human-normalized score (ENV M5), and a sanity check that the P1 changes still feel fair.

### P4: polish, cheap
- Remove the dead "facing" inputs, or give the player's attack a facing cone so facing matters (ENV M1).
- Make `step()` after the end raise an error, and validate actions (ENV M2).
- Register `BossFight-v1` once the mechanics change, so old and new results are never mixed (ENV M4).

---

## 7. How to verify a redesign (before any RL training)
Use the pass/fail table of `ENV_AUDIT.md` ("Pass/fail criteria") and add the design-specific checks:

| Check | Current | Target after P1-P2 |
|---|---|---|
| Timed-roll script (re-tuned for the new timings) | 80 % | at least 70 % |
| Its share of i-frame dodges | 53 % | at least 60 % |
| Face-tank (best heal threshold) | 31 % | at most 10 % |
| Spacing poker / kiter | 0 % / 0 % | stay at 0-10 % |
| Share of attacks starting already out of range (spacing script) | 64 % for PPO | close to 0 % |
| Human win rate after 10 practice fights | not measured | between 30 % and 90 % (the flow channel) |

Then retrain **PPO only, 1-2 seeds**, as a smoke test, and measure the i-frame share with the ENV C1 probe. Only if it is
at least 50 % should you run the full 4-method, 5-seed comparison. Use new fresh fights (seeds 600000+) for the final
numbers.

---

## 8. Not done
- `npx get-skill add sickn33/game-design` was not run. It downloads and runs third-party code, so run it yourself if you
  want it installed. Its text was read from GitHub, and the npm page of `get-skill` was blocked (HTTP 403), so I could
  not check that package.
- P1-P3 were **not** implemented or simulated, because they need code changes. Only constant changes were simulated
  (sec. 5).
- No human playtest.
