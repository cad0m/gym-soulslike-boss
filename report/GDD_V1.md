# Game Design Document, v1: "مول الشفنجة" (draft 4 + "as built" status, 21 Dec 2026)

Draft 4 was approved and built in steps, and two playtests changed it. **The "As built" section below is the truth.**
Where the older sections (0-17) disagree with it, they are superseded.

> **Superseded on 21 Dec 2026** by the "one answer per attack" rules: see `REPORT.md` section 26 and `game.py`. This
> file is kept as the history of the design.

## As built (after the playtests of M1 and M2, 21 Dec)
**Playtest feedback that drove the changes:**
- M1 (3/10): too slow, too predictable, huge punish windows.
- M2: too hard, no window to win.

**Mechanics now in `game.py`:**

| Mechanic | Numbers | Audit issue |
|---|---|---|
| Tell of **variable length** (a variable hold before a visible release); the wind-up progress fills over the longest possible tell (definition below) | slam 22-38 f, sweep 16-28, lunge 22-38 (phase 2 ×0.65); `boss_hold` = the extra frames of this tell | C3 (no leak; the telegraph stays fully visible) |
| **Release** (`"release"`): target locked, the boss moves | **per kind:** sweep 15 f, slam 18, lunge 21 (never scaled) | C1, C2; reading the kind tells you *when* |
| Slam: **leap** onto the locked spot if it is ≤ 250 px away, else **throw** a hot sfenj at it | circle 85 px | C2: far is not safe |
| Sweep: slides until the spot is exactly 90 px away | cone band 30-175 px, 130° | C2 |
| Lunge: dashes to the spot on the hit frame | box from 45 px behind his start to 200 px past the spot, ±80 px; his body slides only 40 px past | C2 |
| Picks | 1/3 each, at any distance | C2 (P1.2) |
| Every attack hits once, on the first `"attack"` frame; `g.in_hitbox` = the drawn shape | – | honest hitboxes |
| **Perfect slide** (i-frames inside the hitbox on the hit frame) **cracks his poise**; the 3rd crack breaks it → **stagger** (`"stagger"`); a boss hit on the player resets the count | `POISE_BREAK` 3; stagger 48 f, ×2 damage, then idle 25 f × rate | P1.3; the reward for timing, without a stun-lock |
| **Drinking**: the jug opens, +45 HP after 45 f, ×0.3 speed, no slide or attack; a boss hit spills it; an idle boss within 200 px attacks at once | 45 f | **H1** |
| Roll pressed during a roll is **queued** for up to 8 f | 8 f | **H2** (fewer lost presses) |
| **Random start positions** from the seed (player on the left, boss on the right) | x/y ranges in `new_game` | **H4** |
| Recovery after an attack; combos | 16 f + 25-50 f; combos 10 % (phase 1), 30 % (phase 2); chase 110 px/s | your playtests |
| **Phase 2 (M6):** "three for a dirham" string: 40 % of phase-2 slams start 3 slams in a row (2nd and 3rd: 6 f gap, 12 f tell); then a long rest (60 f × rate); a perfect dodge breaks it. **Roar:** the first rest in phase 2 lasts 60 f (he can be hit) | see left | phase 2 adds something new |
| Boss HP | **120** (10 spoon hits; at 9 hits a face-tank could race him) | H1 |
| Unchanged | player kit (slide 520 px/s, 10 i-frames), phase 2 at half HP (60) | |

**The rules are frozen** (21 Dec, `game.py` sha256 starts with `341b7b06`).

**Change after the user's playtest** (120 fights logged in `playtests/`, 0 won; 56 % of deaths had no stamina for a slide):
the user asked for a 25 % faster drink and faster walking: `DRINK_FRAMES` 45 → **36**, `MOVE_SPEED` 220 → 253, then (too fast) → **238** (+8 %).
Faster walking let you walk out of the lunge (22 / 72 directions), so `LUNGE_RELEASE` 21 → **20** and
`LUNGE_HIT_RADIUS` 80 → **85** close it again (checked: walking never escapes; right-way slides still clear every frame).
Scripts after the change (200 fights): plays-like-the-user 6.5 → 16.5 %, human-like 27 → 39 %, expert 100 %, every
exploit script 0 %. Tables below were measured before this change.

**What "wind-up progress" means (the honest definition, agreed with the main session):**
- During the tell (`boss_state == "wind"`), progress = frames spent in this tell / the **longest possible** tell for
  this kind and phase (`1 - boss_timer / boss_timer_total`). It fills at a steady rate and is never faked.
- The release does **not** come at progress 1. It comes at a variable point (measured: 0.54-0.97 of the bar), decided
  when the tell starts and not shown. That is the variable hold.
- The **release is its own visible state** (`"release"`), with an exact countdown to the hit (`boss_timer`, out of
  the kind's release length). From the release on, the timing is fully observable.
- So the paper says: "the boss telegraphs which attack it prepares and its wind-up progress; after a variable hold it
  commits with a visible release, and the hit lands a fixed, kind-specific time later". **Not** "the delay is hidden". Not built, by choice: the spoon commit
(M4). Still possible, render only (they never change the rules): sound and music (M7), the "why you died" line.

**Checks** (scratch scripts on the real `game.py`; scripted agents are privileged, so this is a design check, not the
official gate 1):

| Check | Result |
|---|---|
| Release length per kind, target follows then locks, hit on the first attack frame, `s.hurt` only on boss hits, deterministic | all pass |
| Hidden delay: wind-up progress at the release | spread over 0.54-0.97 (no "full bar, no release" moment) |
| Standing still from the start of a tell (the **free** share) | 0 / 771 safe |
| Walking out of any attack, 3 kinds × 3 distances × 72 directions | never escapes |
| A slide the right way, on each release frame | safe on every frame (slam: any way; sweep: away or through; lunge: sideways) |
| Poise: every perfect dodge cracks it, only the 3rd stuns, a hit resets it (checked on 100 expert fights) | 1,168 perfect dodges, 347 stuns, 0 violations |
| Share of the fight the boss is stunned (expert / human-like) | 12 % / 10 % (was 31 % / 29 % before the poise fix) |
| Random, kiter, spacing poker, blind roller, roll spammer, face-tank at every heal threshold (200 fresh fights each, final rules) | **0 % wins** |
| plan.md measures by replay (expert / human-like / habit, 100 fights) | free share **0 %**; late share of avoided **100 %**; i-frame share of avoided 79 / 95 / 50 % (v0 PPO: free 52-54 %, late 15-19 %, i-frames ≤ 3 %) |
| Kind-aware dodger / perfect dodger | 89.5 % / 98.5 % |
| **Human-like dodger** (reacts 0.17-0.27 s after the lock) | **27 %** (just under the 30-90 % flow target; knob: `POISE_BREAK` 2 gives about 40 %) |
| "Habit" dodgers: same slide direction every time, fixed delay after the lock | up to 89 % at their best delay |
| M6: roar once per fight; strings start on 40 % of phase-2 slams; full strings = 3 slams + long rest | checked (400 fights) |
| **`expert.py`** (rule-based reference, env actions and frame skip, observable information only) | **100 %** on 500 held-out fights (400000+; 95 % interval 99.2-100 %), about 18.5 s per win, 0.0 hits per fight |
| Random player, presses that do nothing (H2), v0 → v1 | roll 86 → 43 % (queued slide); heal 89 → 78 %; attack 75 → 80 % |
| Speed (`bench.py`) | about 70,000 agent steps/s (v0 about 89,000) |

**Honest limit:** the habit dodgers show that **timing the release** is the skill that decides the fight. Reading
*which* attack only adds a little. They still have to react to the telegraphed release, so the claim "reading the
telegraph and timing the dodge" holds. The stronger claim "the agent must tell the three attacks apart" does not hold
yet. A tested fix exists: a shorter slide (300 px/s) and releases of 14 / 19 / 25 f. On a scratch copy it made every
habit lose and kept the perfect dodger at 97 %, but it was too hard for a human. That makes it a candidate for a
separate "strict" benchmark mode (H5), not the default.

## The identity (fixed, everything below must serve it)
> A **headless, faster-than-real-time, two-dimensional boss fight** that exposes **which of three telegraphed attacks
> is being prepared** and **its wind-up progress**, and so **isolates one skill: reading attacks and timing dodges.**

The game is first a **benchmark for RL agents**. Human play (`play.py`), visuals and sound exist to check that the fight
is fair and readable, and to show it in the talk. They never touch the env.

---

## 0. Audit of draft 3: gaps found and fixed
**How I audited:**
1. **A geometry check** (a scratch script, not in the repo). It follows `game.py`'s frame order and tests a slide pressed
   on each of the 22 frames of the release (0-21), in 3 directions, at 3 distances, for each attack, plus walking in 72
   directions.
2. **A rule-by-rule review** against the identity, the audits (C1-C5, H1-H2, M1), `plan.md`'s contract and exploits.

| # | Gap in draft 3 | Found by | Fix in draft 4 |
|---|---|---|---|
| G1 | **The "reading pays" table was wrong:** sliding *away* from the sweep works on 21 of 22 frames, not "only early" | geometry check | The sweep's right ways are **away or through**; **sideways** is the wrong way. It is still true that no fixed direction works for all 3 attacks (sec. 4.3) |
| G2 | **1-frame holes in right answers:** a correct slide pressed on release frame 11 still got hit by the sweep (it is just out of i-frames and not yet out of range) | geometry check | Sweep range 185 → **175**, plus a **40 px safe zone** around his body (the blade passes over you). Now every right way is safe on all 22 frames |
| G3 | **At close range you could walk *through* a lunge** (body push is off while he charges) | geometry check | The lunge box starts **45 px behind his back** |
| G4 | **At contact you could walk diagonally out of the sweep**, because the cone's sides are close to him | geometry check | He slides to **exactly 90 px** from the locked spot, forward or back |
| G5 | **Far away the sweep never came**, so "always slide sideways" beat both far attacks: no reading needed far away | review | **Every attack can be picked at every distance: 1/3 each** (GAME_AUDIT P1.2). The distance only changes how it travels |
| G6 | "Never the same attack twice" + far 50/50 = **a fixed slam/lunge rhythm** far away (the next kind was predictable) | review | Rule dropped. Pure 1/3 random, no "last kind" state |
| G7 | **Leap vs throw was decided at the tell.** Walk away during the tell and a "near" leap would cross the whole arena | review | Decided **at the release**, from the distance to the locked spot: ≤ 250 px leap, else throw. One tell pose for both |
| G8 | The drink punish said "when you drink", but not what happens later in the drink | review | **While** you drink, an idle boss within 200 px skips the rest of his idle |
| G9 | **The spoon commit ate slide presses:** bad for humans, and a wasted action for agents | review | A slide pressed during the commit is **queued** and fires when the commit ends |
| G10 | The sweep cone was drawn around where he *stands*, but it hits from where he *slides to* (the drawing would lie) | review | The marker is always drawn **where the hit will be** (sec. 12) |
| G11 | The env showed the *last* attack's kind while he is idle (M1, stale input) | review | Request: kind = 0 while idle |
| G12 | Not stated: is the time spent in the hold visible? | review | **No, on purpose:** the agent must react to the release, not count frames |
| G13 | Not checked: can you drink safely in a stagger? | review | Yes. The drink can start only after the slide (12-21 f in), so it ends at 57-66 f. His next hit comes at 89 f at the earliest |
| G14 | Not checked: is the phase-2 string survivable on stamina? | review | Each leap costs one slide (25) and gives back about 23, so you lose about 2 per leap. You survive from about 55 stamina |
| G15 | Not stated: can you hit him while he is in the air or sliding? | review | Yes, at any time (as in v0). One simple rule |
| G16 | **Pre-rolls:** a slide started up to 11 frames before the release is still moving at the lock, and can escape | review | This only works on attacks without a hold (40 %), so at most ~40 % of dodges can be "early". `plan.md`'s gate (late share ≥ 50 %) covers it. Knob: `DELAY_CHANCE` |

**What the geometry check confirmed** (all distances 60 / 150 / 400 px):

| | Walking escapes? | Away | Sideways | Through |
|---|---|---|---|---|
| Slam (circle on you) | never | ✅ 22/22 | ✅ 22/22 | ✅ 22/22 |
| Sweep (cone, he is at 90 px) | never | ✅ 22/22 | ❌ 14/22 (fails frames 4-11) | ✅ 22/22 |
| Lunge (box through you) | never | ❌ 10/22 (fails frames 0-11) | ✅ 22/22 | ❌ 10/22 at 150-400 px (19/22 at contact) |

✅ = safe on all 22 frames. ❌ = only a slide whose i-frames cover the hit frame survives.

---

## 1. Pitch and fantasy
**Pitch:** *You deliver olive oil from Attaouia. The sfenj seller wants your oil for free. Read his move, wait for him to
commit, slide on your own oil at the right moment, and make him pay, one dirham at a time.*

- **The boss, "مول الشفنجة":** a big sfenj seller in a blue jacket, with a giant skimmer that holds a hot sfenj
  (`boss.png`, `boss_weapon.png`). He **stamps or throws** sfenj, **swings** the skimmer, and **rushes** like a seller
  after a customer who didn't pay.
- **The hero:** the oil boy with his Attaouia jug and wooden spoon (`player.png`). Dodge = **a slide on his own oil**.
  Heal = **a swig from the jug**.
- **The score is money:** every hit shows "−10 DH". His HP bar is his debt.

## 2. Design pillars
1. **Read:** the three attacks need different slide directions, so *which* attack it is changes what you do.
2. **Time:** every attack hits exactly 21 frames after it locks. Acting before the lock is useless; acting in the
   release works.
3. **Honest:** the red shape *is* the hitbox, drawn where the hit will be. Every hit has a reason: "wrong way", "too
   early", "too late".
4. **Fast:** pure Python rules, one O(1) shape test per attack (circle, cone band, box). Target: `bench.py` stays above
   80,000 env steps/s (today about 89,000).

## 3. Core loop
![timeline](figures/gdd_v1_timeline.png)

```
READ     tell: kind visible (pose, shout, sound), a dashed marker FOLLOWS you, progress fills up
WAIT     (60 % of attacks) he holds the pose 0.1-0.5 s, trembling; acting now is wasted
REACT    release: glint + "ting", the marker LOCKS (solid red), he moves; slide the RIGHT WAY within 0.35 s
PAY      perfect slide → he is dizzy 0.8 s and takes ×2; you hit him twice, or drink
BREATHE  recovery 0.5-1 s; you refill stamina and get close again
```
**Action:** a slide the right way at the right time. **Feedback:** gold ring, chime, hit-stop. **Reward:** stagger, ×2,
"−20 DH". For RL, this is a dense reward right after the target skill.

## 4. The boss
### 4.1 Attack anatomy (the same 5 parts for every attack)
| Part | `boss_state` | Length | Marker | Exposed to the agent |
|---|---|---|---|---|
| Tell | `"wind"` | slam 40, sweep 30, lunge 44 f (phase 2: ×0.65 → 26, 20, 29) | **tracking**: follows you every frame | the kind and the wind-up progress (0 → 1) |
| Hidden hold | `"wind"` | 60 % of attacks: 6-30 f (`boss_hold`) | still tracking | progress stays at 1; neither the hold length nor the time spent in it is shown |
| Release | `"release"` (new) | `RELEASE_FRAMES` = **21**, both phases | **locked** on its first frame | a release flag and its progress |
| Hit | `"attack"`, frame 1 | 1 frame | locked | the impact |
| Recovery | `"attack"` then `"idle"` | 21 f + 30-60 f (phase 2 ×0.65) | none | the punish window |

- **Why 21 frames:** a human needs about 340 ms to see, decide and act, so `play.py` stays fair for your playtests and
  the human score. The agent decides every 4 frames, so it gets 5 chances. Walking covers only 77 px in 21 frames, so
  walking never escapes (checked, sec. 0).
- **Why a hidden hold:** without it, the release time could be predicted from the progress, and an agent could slide
  from memory. With it, the release is the only reliable cue. It is honest: the progress shows "full, but not released",
  and only the length is hidden (C3). The README must say exactly that.

### 4.2 The three attacks
![moves](figures/gdd_v1_moves.png)

| Attack | Fiction and shout | Release: he moves | Hitbox (= the red shape) | Right way | Damage |
|---|---|---|---|---|---|
| **Slam: sfenj stamp / throw** | "سفنجة سخونة!" (hot sfenj!) | locked spot ≤ 250 px away: he **leaps** onto it. Farther: he stays and **throws** a hot sfenj that lands on it | circle of **85 px** on the locked spot | **any direction out** (pure timing) | 70 |
| **Sweep: skimmer swing** | "حيد من الطريق!" (get out of the way!) | **slides** until the locked spot is **exactly 90 px** away (forward or back), then swings | cone band from **40 to 175 px**, 130°, aim locked | **away or through him**; never sideways | 56 |
| **Lunge: seller's rush** | "جاي عندك!" (coming for you!) | **charges**, reaching the locked spot on the hit frame | box from **45 px behind his start** to **200 px past** your spot, 80 px each side | **sideways**, out of the line | 60 |

- **The ranged throw (your idea)** is the slam's far version, so there are still **three** kinds. Running away never
  helps: far away you get a sfenj on your head. A perfect slide far away pays little (you can't reach him in the
  stagger), so skill pays most up close.
- **Every attack reaches you from anywhere** (C2). The slam lands where you are, the sweep slides to you, and the lunge
  has no maximum length. So "standing still from the start of the tell is safe" (the **free** share) is about 0 %.
- **Long moves are fast:** a far sweep slide or lunge can cross 400-900 px in 21 frames (20-45 px a frame). Afterimages
  and dust must make it read as a dash, not a teleport (playtest M2).

### 4.3 Reading pays: no single direction works for all three
- **Right way:** safe on all 22 frames of the release.
- **Wrong way:** only a slide whose i-frames cover the hit frame survives (8-12 frames instead of 22).

| Fixed habit (no reading) | Slam | Sweep | Lunge | Fails on |
|---|---|---|---|---|
| always **away** | ✅ | ✅ | ❌ | lunge |
| always **sideways** | ✅ | ❌ | ✅ | sweep |
| always **through** | ✅ | ✅ | ❌ | lunge |
| **read the kind** | ✅ any | ✅ away / through | ✅ sideways | – |

Honest limit: the slam accepts any direction, so the read that matters most is **sweep vs lunge** (opposite answers).
That is enough for the claim "reading attacks": a policy that doesn't read loses on one attack in three, and the 3 habit
scripts in gate 1 measure it.

### 4.4 How he picks
- **1/3 slam, 1/3 sweep, 1/3 lunge, at any distance** (the boss's rng). Distance never changes *which* attack, only how
  it travels. So the player can't choose the attacks by standing far away (C2), and the kind can't be predicted.

### 4.5 Phases
| | Phase 1 (100-51 HP) | Phase 2 (50-0 HP) |
|---|---|---|
| Role | the three reads | the same reads under pressure |
| Tells, recovery | normal | ×0.65 |
| Release, stagger | 21, 48 | **the same** (the measured skill never changes) |
| New | none | **"Three for a dirham" ("ثلاثة بدرهم!")**: 40 % after a slam, 2 more slams. Each: 6 f idle, 12 f tell, no hold, 21 f release. After the 3rd, a long recovery (60 f × rate). Random combos are removed |
| Transition | none | **Roar:** the next idle lasts 60 f (a 1 s rest beat; he can be hit). Embers, the lanterns flare, a music layer starts, "سخنتي عليا؟ دابا تشوف!" |

Each slam of the string goes through `"idle"`, so `dodge_stats.py` counts it as its own attack.

## 5. The player kit
Unchanged from v0: 100 HP, stamina 100 (+35/s while not acting), **slide** (roll) 25 stamina / 21 f / 10 i-frames / 520
px/s, **spoon hit** 20 stamina / lands on frame 6 / 110 px / 12 damage, 2 jugs. He can be hit at any time, even in the
air or mid-slide.

**Changes:**
- **Progress pays: the spoon hit commits you for 12 frames** (`ATTACK_COMMIT`; in v0 a slide cancelled it at any
  time).
  - A slide pressed during the commit is **queued** (one flag) and fires on frame 12. The press is never lost.
  - A hit started at the start of a release still lets the queued slide catch the i-frames.
  - A hit started more than about 9 frames into a release gets you hit.

  So the wind-up progress shown to the agent now matters for when to attack.
- **The heal is a drink** (sec. 6.2).

## 6. Systems
### 6.1 Perfect slide → stagger
- **Trigger:** on the hit frame you are **inside the red shape** and `g.invincible(s)` is true. Out of the shape = a plain
  dodge.
- **Effect:**
  - `boss_state = "stagger"` for **48 f** in both phases, and a string stops;
  - **×2 damage** (24 per hit);
  - then `"idle"` for 30 f × rate.
- **Why 48:** after a perfect slide, 12-21 slide frames are left, and the spoon lands 6 frames after the press. Close to
  him you land hits at 18-27 f and 36-45 f: **two doubled hits**. Far away (after a throw, or a slide away) you get 0-1.
- **The opening looks inviting:** he drops his sfenj, 3 sfenj circle his head, he turns pale blue, "راسي كيدور!".

### 6.2 Drinking from the jug is a commitment (H1)
- **Drinking:** heal → one jug is used, you drink for **45 f** at ×0.3 speed, you can't slide or hit, and you get +45 HP
  **at the end**.
- **While you drink**, an idle boss within 200 px skips the rest of his idle: "كتشرب قدامي؟!".
- **A boss hit spills the jug:** no heal, the jug is lost, and an oil puddle stays: "تكب ليك الزيت!".
- **When it is safe** (checked, G13):
  - in a stagger: the drink ends at 57-66 f, and his next hit comes at 89 f at the earliest;
  - far away, right after a throw has landed.
- **Near him outside a stagger** (the punish case):
  - phase 1: his hit lands 6-20 f after the drink ends, so a good slide still saves you;
  - phase 2: a sweep lands 4 f before the drink ends, so you get hit.
- **In each stagger you choose:** two doubled hits, or a safe drink.

### 6.3 Stamina
4 slides in a row at most. The string costs about 2 stamina per leap net (G14). Every committed spoon hit spends stamina
you may need for the next release.

## 7. Difficulty, flow and fairness
- **Flow targets** (`plan.md`, V1_PLAN sec. 5):
  - rule-based v1 ≥ 70 %;
  - every script that doesn't read or doesn't time ≤ 10 % (spacing, face-tank, blind roller, roll spam, and the 3
    habit dodgers);
  - random 0 %;
  - your own playtest 30-90 %.
- **No dynamic difficulty, no teaching phase:** the rules are the same from frame 1 to the end, so RL methods compare on
  one fixed task. Difficulty modes come later as named settings (Stage 2).
- **Never feel cheated, checklist:**
  1. The red shape is exactly the hitbox, drawn where the hit will be.
  2. A right-way slide anywhere in the release never gets hit (checked: 22/22).
  3. A 350 ms reaction window.
  4. Delays only with a reactable cue.
  5. Never two dangers at once.
  6. Each attack has a unique pose, shout, sound and marker shape.
  7. A press is never silently lost (the queued slide).

## 8. Expression vs isolating one skill
The skill says "allow player expression"; a benchmark must isolate one skill. v0 let three styles win, so "timed
dodges" was false.

**v1: one skill decides survival, style decides the margin.**
- **Survival needs reading and timing.** The other answers are designed out:
  - spacing: every attack reaches you, picks ignore distance;
  - early actions: the marker follows you, holds punish guessing;
  - a fixed direction: reading pays;
  - tank-and-heal: slow, punished, spillable drinks;
  - greed: the spoon commit;
  - spam: stamina.
- **Style stays in the margin:** how close you fight, which side you take on a lunge, away vs through on a sweep, greed
  in the stagger, when to drink.
- **The metrics measure only survival:** the late share, free share and i-frame share, and the habit dodgers.

## 9. Feel: event → feedback (render and `play.py` only)
| Event | Visual | Sound | Hit-stop (frames) | Shake | Text |
|---|---|---|---|---|---|
| Tell starts | pose; dashed orange marker that turns slowly, drawn where the hit will be | scrape / sizzle / stomps | – | – | the shout |
| Hold | trembling, glow stays full | silence | – | – | – |
| **Release** | white glint on the skimmer; white ring snaps onto the marker; solid red, thick | **"ting"**, music ducks for 0.3 s | – | – | – |
| Leap / throw / slide / rush | scale ×1.35 arc + shadow / sfenj arcs with its ground shadow / afterimages / dust | whoosh | – | – | – |
| You get hit | red flash, red vignette | thud | 6 | 11 | – |
| **Perfect slide** | gold ring, gold sparks, no shake | bright chime | 8 | 0 | "زلقتي عليه!" |
| Stagger | 3 orbiting sfenj, pale tint | dizzy wobble | – | – | "راسي كيدور!" |
| ×2 hit | big gold sparks, "−20 DH" | heavy thwack + coin "ching" | 5 | 6 | "بجوج!" (first one) |
| Drink / end / spill | jug tilts, green ring / green burst / oil puddle | gulps / soft chord / splash | – | – | – / "بصحتك!" / "تكب ليك الزيت!" |
| Phase 2 | roar shockwave (no damage), lanterns flare | growl, music layer 2 | 14 | 16 | existing line |
| Death | existing + **why** | falling stinger | 20 | – | existing + the reason |

**Why you died** (render-side, from the attack that hit; also printed in recorded GIFs, so each agent death in the paper
can be read at a glance). "Wrong way" = the slide direction is more than 45° from every right way of that attack.

| Cause | Line |
|---|---|
| slid before the release | "زربتي! تسنى الحمر" (you rushed! wait for the red) |
| no slide, or slid after the hit | "تعطلتي! زلق ملي يولي حمر" (late! slide when it turns red) |
| slid the wrong way | "غلطتي الجهة!" (wrong way!) |
| no stamina | "ما بقاش عندك النفس!" (out of breath!) |
| hit while drinking | "شربتي قدامو؟!" (you drank in front of him?!) |

## 10. Pacing
![pacing](figures/gdd_v1_pacing.png)

- **Rest beats:** every recovery, every stagger, the phase-2 roar, the moment after a far throw lands.
- **Meaningful choices:**
  - stagger = damage or drink;
  - stamina = greed or safety;
  - near = more pay and more danger, far = less pay;
  - away or through on a sweep;
  - when to use the 2 jugs.

## 11. Exact numbers (new named constants in `game.py`)
| Constant | v0 | v1 |
|---|---|---|
| `SLAM_TELL`, `SWEEP_TELL`, `LUNGE_TELL` | wind 48, 40, 54 | 40, 30, 44 |
| `RELEASE_FRAMES` | – | 21 |
| `DELAY_CHANCE`, `DELAY_MIN`, `DELAY_MAX` | 0.4, 6, 30 | **0.6**, 6, 30 |
| Attack pick | by distance (near 50/50, far 35/65) | **1/3 each at any distance** |
| `SLAM_RADIUS`, `SLAM_LEAP_MAX` | 150 around the boss, – | 85 around the locked spot, 250 (leap ≤ 250, else throw; decided at the release) |
| `SWEEP_RANGE`, `SWEEP_INNER`, half-angle, `SWEEP_STEP_TO` | 185, –, 65°, – | **175, 40**, 65°, **exactly 90** |
| `LUNGE_HIT_RADIUS`, `LUNGE_BACK`, `LUNGE_OVERSHOOT` | 55, –, (228 px charge) | 80, **45**, 200; no max length |
| `LUNGE_LOCK`, `COMBO_CHANCE`, `SLAM_NEAR` | 15, 0.25, 170 | removed |
| `STRING_CHANCE`, `STRING_TELL`, `PHASE2_ROAR` | – | 0.4, 12, 60 |
| `STAGGER_FRAMES`, `STAGGER_DAMAGE_MULT` | – | 48, 2 |
| `ATTACK_COMMIT` | 0 | 12, with a queued slide |
| `DRINK_FRAMES`, `DRINK_MOVE_FACTOR`, `DRINK_PUNISH_RANGE` | instant | 45, 0.3, 200 |
| Unchanged | | the player kit (except the commit), boss HP 100, chase 90 px/s, recovery 30-60, `PHASE2_RATE` 0.65, arena 960 × 540, 60 FPS |

**New `State` fields:** `drink`, `slide_queued`, `sx` and `sy` (the boss's position at the release start, for the leap,
the slide, and the lunge box), `string_left`, `roared`. `boss_hold`, `tx`/`ty` (the marker point), `ax`/`ay` (the aim)
are kept.

The arena stays an empty courtyard **on purpose**: no hazards, nothing competing with the one skill.

**Known edge:** if a wall blocks the sweep's step back (you are at contact near a wall), he ends closer than 90 px and the
diagonal walk-out (G4) can come back. This is rare, and the free share in `plan.md` would show it.

## 12. Art and audio
### 12.1 Camera angle: top-down stays
| | Top-down (today) | 3/4 view | Side view |
|---|---|---|---|
| Ground shapes (circle, cone, box) | exact; **drawn = hitbox** | circles become ovals | can't show a 2D arena |
| Leap and throw height | shadow + scale (clear) | height and depth mix up | 1D movement only |
| Your sprites | already top-down | all redrawn | all redrawn |
| The RL env | headless: the angle doesn't matter | same | changes the game |

**Verdict:** top-down is the best angle. It is the only one where the drawn shape is exactly the hitbox. Depth comes from
soft shadows, scale for height (leap, thrown sfenj), and the boss poses.

### 12.2 Style and assets
Keep the look: a top-down riad courtyard at night, thick black outlines, warm embers on cool blue stone, your bold cartoon
sprites. **Everything is original:** your drawings, or drawn by code (pygame), with sounds made by code (numpy +
`wave`). Nothing is downloaded. **Every marker is drawn where the hit will be:** the sweep band at his slide-end
position, the lunge box from behind his back to 200 px past you, the slam circle on the locked spot.

| # | Asset | Made from | Priority |
|---|---|---|---|
| 1 | Sfenj-ring marker, 85 px (tracking: dashed, turning; locked: thick, solid, inner ring) | code | 1 |
| 2 | Tracking / locked sweep band (40-175 px, at the slide end) and lunge box | code | 1 |
| 3 | Release glint + snapping white ring | code | 1 |
| 4 | Leap: scale arc + sliding ground shadow | code + `boss.png` | 1 |
| 5 | Thrown sfenj: `sfenj.png` ×2.5, spinning on an arc, its shadow moving straight to the target; hot-oil splash ring on landing | `sfenj.png` + code | 1 |
| 6 | Perfect-slide gold ring and sparks | code | 1 |
| 7 | Stagger: 3 orbiting sfenj, pale tint | `sfenj.png` + code | 1 |
| 8 | Slide-in and rush afterimages and dust (they must make long dashes read) | code, existing | 1 |
| 9 | Drink ring, jug tilt, oil-spill puddle | code, existing oil decal | 2 |
| 10 | Roar shockwave, lantern flare | code | 2 |
| 11 | "Why you died" line | code | 2 |
| 12 | Optional, **if you want to draw them:** `boss_throw.png`, `boss_stagger.png`, `player_drink.png` | you | 3 |

### 12.3 Darija lines for `config.py` (please fix my wording)
| Name | Text | When |
|---|---|---|
| `SLAM` (changed) | "سفنجة سخونة!" | slam tell (leap or throw) |
| `SWEEP` (kept) | "حيد من الطريق!" | sweep tell |
| `LUNGE` (kept text, moved) | "جاي عندك!" | lunge tell |
| `STRING` | "ثلاثة بدرهم!" | phase-2 string |
| `PERFECT` | "زلقتي عليه!" | perfect slide |
| `STAGGER` | "راسي كيدور!" | stagger |
| `DOUBLE` | "بجوج!" | first ×2 hit |
| `DRINK_PUNISH` | "كتشرب قدامي؟!" | drinking near him |
| `DRINK_SPILLED` / `DRINK_DONE` | "تكب ليك الزيت!" / "بصحتك!" | spill / end of drink |
| `WHY_EARLY`, `WHY_LATE`, `WHY_WRONG_WAY`, `WHY_STAMINA`, `WHY_DRINK` | sec. 9 | death |

### 12.4 Audio (render and `play.py` only)
- **Rule:** each attack is recognizable by sound alone. The "ting" means "now". There is silence during the hold.
- **Music, made by code** (Gnawa-flavored): darbuka at 96 BPM and a plucked guembri-style bass (Karplus-Strong
  synthesis). Phase 2 adds qraqeb (metal castanets) and a drone.
- **SFX, made by code** (`assets/make_sounds.py`, 22050 Hz mono):

  | Priority | Sounds |
  |---|---|
  | 1 | `release` (ting), `perfect` (chime), `stagger` (wobble), `tell_slam` / `tell_sweep` / `tell_lunge` (scrape / sizzle / stomps) |
  | 2 | `land`, `throw`, `swing`, `rush`, `hit_boss`, `hit_boss_x2`, `hit_player`, `drink`, `drink_done`, `spill` |
  | 3 | `roar`, `victory`, `death` |

- Up to 3 pitch variations per hit sound.
- **Optional:** you record the boss's shouts with your own voice.

## 13. Measurement contract and requests to the main session
**`game.py` guarantees:**
- Every boss hit sets `s.hurt = HURT_FLASH`, and only boss hits do.
- All hit checks and the perfect-slide check call `g.invincible(s)`.
- The boss is `"idle"` between attacks. New states: `"release"` (exactly `RELEASE_FRAMES`) and `"stagger"`.
- **Every attack hits on the first `"attack"` frame** (lunge and throw included).
- `boss_hold` is set at the start of the tell.
- Each slam of the string goes through `"idle"`.
- Pure Python, frame-based, deterministic, no pygame in `game.py`.

**Requests for `boss_env.py` and the tools** (I don't touch them):
1. Boss state one-hot: idle / wind / release / attack / stagger. Kind one-hot stays at 3, and is **0 while idle** (M1).
2. Wind-up progress capped at 1 during the hold. Never show the hold length or the time spent in it (G12).
3. New inputs: release progress, stagger left, drink left, the marker point, the boss's slide/leap end point for the
   sweep and slam, leaps left in a string, spoon-commit frames left, and slide queued.
4. While drinking, the blocked actions do nothing (count them like H2). A slide during the commit is queued, not lost.
5. `dodge_stats.py`: the late window = 21 frames; the boss moves during the release (copy the whole State); a throw hits
   on the same frame as the others.
6. **Gate 1:** add the away / sideways / through habit dodgers (sec. 4.3). Each ≤ 10 % and clearly below rule-based.
7. Rule-based v1, on the release:
   - slide the right way for the kind: any way for the slam, away or through for the sweep, sideways for the lunge;
   - hit twice in a stagger when close;
   - drink in a stagger or right after a far throw;
   - never start a spoon hit more than about 9 frames into a release.
8. Check that 90 s is still enough: phase-1 tells are longer and holds are more common.

## 14. Playtest plan (you, with `play.py`)
Fixed seed: `.venv\Scripts\python.exe play.py 7`. **Tab** = debug panel. After each step: 5-10 fights, then 3 marks from
1 to 5 (readable, fair, fun) and one line: "I died because …".

| Step | Try this | It works if |
|---|---|---|
| M1 anatomy + markers | watch 20 attacks without fighting; then slide only on red | tracking vs locked is clear even in grayscale (`--gray` debug flag) |
| M2 attacks + throw + picks | stand still; run far away; hide in a corner; slide the wrong way | standing still and running away always get hit; the wrong way only works with exact timing; long dashes read as dashes |
| M3 stagger | slide through vs away, close vs far | close gives two "−20 DH", far gives 0-1 |
| M4 spoon commit | hit late in a tell; press slide during your hit | greed is punished; the queued slide always fires |
| M5 drinking | drink near him / in a stagger / far after a throw | punished / safe / safe |
| M6 phase 2 | reach 50 HP | the roar is a breath; the string is survivable with stamina left |
| M7 sound + death reason | eyes half closed; die on purpose four ways | the "ting" alone is enough; the reason on screen is right |

**Final test:** 10 practice fights, then 10 counted fights. Target 30-90 % wins. This is also the paper's human score
(M5).

## 15. Decisions for you
| # | Decision | My advice |
|---|---|---|
| D1 | Release 21 frames (V1_PLAN said 12) | Yes |
| D2 | Moveset: slam = leap ≤ 250 px / throw farther; sweep band 40-175 px after a slide to exactly 90; lunge box 45 px behind him to 200 past you; one beat | Yes (all checked: sec. 0) |
| D3 | **Picks 1/3 each at any distance** (was by distance) | Yes: it closes the far-away gap and makes kinds unpredictable |
| D4 | Reading pays + 3 habit dodgers in gate 1 | Yes |
| D5 | Spoon commit 12 frames with a queued slide | Yes |
| D6 | Phase 2 string + roar; random combos removed | Yes |
| D7 | Holds on 60 %; drink 45 f, spilled by a hit | Yes |
| D8 | Extras: SFX, "why you died" (also in GIFs), `--gray`, music | Yes for SFX priority 1 and the death reason; music last |

**Build order** (you play after each): M1 anatomy + markers → M2 attacks + throw + picks → M3 stagger → M4 spoon commit
→ M5 drink → M6 phase 2 → M7 sound + death reason. After each step I rerun the geometry check against the real
`game.py`, so the numbers in sec. 0 stay true. Files: `game.py`, `render.py`, `art.py`, `config.py`, `play.py`,
`assets/`. No commits, no branch switch. I don't touch `implementation/`, `boss_env.py` or `REPORT.md`.

## 16. Known risks
- **21 frames may make the game easier for agents too.** Gate 1 decides. Tune the holds and phase-2 tells, never the
  release.
- **The slam accepts any direction**, so "reading" rests on sweep vs lunge (sec. 4.3). If gate 1's habit dodgers come
  too close to rule-based, the next step is to make the slam directional too (for example a ring-shaped landing).
- **Pre-rolls** on attacks without a hold (G16) can lower the late share. Knob: `DELAY_CHANCE` 0.6 → 0.7.
- **The spoon commit may slow learning.** If PPO stalls, `ATTACK_COMMIT` 12 → 6.
- **Long dashes (up to 45 px a frame)** must be readable; playtest M2.
- **Wall edge case** for the sweep (sec. 11).
- Many changes at once: v1 is a new environment version, not an ablation (already accepted in V1_PLAN).

## 17. Sources
- `game-design`, `game-art`, `game-audio`, `2d-games` skills: github.com/sickn33/agentic-awesome-skills (`skills/game-development/`)
- Zhang, *Anatomy of an Enemy Attack in Dark Souls 3*, Game Developer, 2022
- Stout, *Enemy Attacks and Telegraphing*, Game Developer, 2015
- Birkhead, *Boss Design: Tips from a Combat Designer*, Game Developer, 2011
- *Salt & Steel* boss design doc
- Wayline, *The Art of the Fakeout in Combat Design*, 2025
- Scoutski, *Boss design* dev log, 2025
- *Enemy intent telegraph* (game-mechanics notes)
- Jonasson and Purho, *Juice it or lose it*, GDC 2012; Pichlmair and Johansen, game feel survey (arXiv 2011.09201)
