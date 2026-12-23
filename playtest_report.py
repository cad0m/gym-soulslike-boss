"""Report on the fights saved by play.py: python playtest_report.py [folder]   (default: playtests/)

Each fight is replayed from its seed and inputs (game.py is deterministic), then summarised:
- every boss attack: kind, phase, outcome (hit / rolled = the i-frames saved you / walked = avoided without a slide /
  slid out = avoided by a slide that left the danger / free), when you slid (frames after the release; negative = before);
- your swings and how many landed, stuns, drinks (finished / spilled), damage dealt;
- why each lost fight was lost (the attack that killed you and what you did).
"""

import copy
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import game as g

OUTCOMES = ("walked", "rolled", "slid out", "free", "hit")


def iframes_saved(s):
    """Was the player inside an active hitbox on this frame, but invincible?"""
    return s.boss_state == "attack" and not s.boss_hit_done and g.invincible(s) and g.in_hitbox(s, s.px, s.py)


def hit_if_still(t):
    """Replay the current attack with the player standing still: True if it would hit."""
    t.hp = 10_000
    # not t.result: the fight can end on the very frame an attack starts, and a finished fight never moves again
    while not t.result and (t.boss_state in ("wind", "release") or (t.boss_state == "attack" and not t.boss_hit_done)):
        g.update(t, 0, 0, False, False, False)
        if t.hurt == g.HURT_FLASH:
            return True
    return False


def replay(record):
    s = g.new_game(record["seed"], record.get("level", g.FULL_FIGHT))
    attacks = []
    drinks, actions = Counter(), Counter(swings=0, landed=0, stuns=0)
    cur = None
    for move_x, move_y, roll, attack, heal in record["inputs"]:
        prev = copy.copy(s)
        g.update(s, move_x, move_y, bool(roll), bool(attack), bool(heal))
        if prev.boss_state in ("idle", "stagger") and s.boss_state == "wind":
            free = not hit_if_still(copy.deepcopy(s))  # from the start of the tell
            cur = {"kind": s.boss_kind, "phase": g.phase(s), "string": s.string_left > 0, "free": free,
                   "lock": None, "slide": None, "stamina_at_lock": None, "drinking": False, "saved": False}
        if cur is not None:
            if prev.boss_state == "wind" and s.boss_state == "release":
                cur["lock"] = s.frame
                cur["release"] = s.boss_timer_total
                cur["stamina_at_lock"] = s.stamina
            if s.roll == g.ROLL_FRAMES and prev.roll != g.ROLL_FRAMES and cur["slide"] is None:
                cur["slide"] = s.frame
            if s.drink > 0:
                cur["drinking"] = True
            # a lunge has one hit frame, already over in s: judge it where the player stands now
            missed_lunge = s.boss_kind == "lunge" and prev.boss_state == "release" and s.boss_state == "stagger"
            cur["saved"] = cur["saved"] or iframes_saved(s) or (missed_lunge and g.invincible(s))
            hit = s.hurt == g.HURT_FLASH
            if hit or s.boss_state in ("idle", "stagger"):
                if hit:
                    cur["outcome"] = "hit"
                elif cur["saved"]:
                    cur["outcome"] = "rolled"
                elif cur["free"]:
                    cur["outcome"] = "free"
                else:
                    cur["outcome"] = "walked" if cur["slide"] is None else "slid out"
                attacks.append(cur)
                cur = None
        actions["stuns"] += s.boss_state == "stagger" != prev.boss_state
        actions["swings"] += s.attack == g.ATTACK_FRAMES
        actions["landed"] += s.boss_hp < prev.boss_hp
        if s.flasks < prev.flasks:
            drinks["started"] += 1
        if prev.drink > 0 and s.drink == 0:
            drinks["finished" if s.hp > prev.hp else "spilled"] += 1
        if s.result:
            break
    return s, attacks, drinks, actions


def timing(a):
    """When you slid, in frames after the lock (negative = before the red); None = no slide."""
    if a["slide"] is None:
        return None
    if a["lock"] is None:
        return -99
    return a["slide"] - a["lock"]


def death_cause(attacks):
    a = attacks[-1] if attacks else None
    if a is None or a["outcome"] != "hit":
        return "burned: too long without hitting him"
    t = timing(a)
    if a["drinking"]:
        why = "hit while drinking"
    elif t is None:
        why = "no stamina for a slide" if (a["stamina_at_lock"] or 0) < g.ROLL_COST else "no slide, and did not walk clear"
    elif t < 0:
        why = "slid too early (before the red)"
    else:
        why = f"slid {t} frames after the lock (the hit came {a['release']} frames after it)"
    return f"{a['kind']} (phase {a['phase']}): {why}"


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "playtests"
    files = sorted(folder.glob("*.json"))
    if not files:
        print(f"no fights in {folder}")
        return
    rule_hash = None
    totals = Counter()
    slide_times = {"rolled": [], "slid out": [], "hit": []}
    causes = Counter()
    for f in files:
        record = json.loads(f.read_text())
        rule_hash = rule_hash or hashlib.sha256(Path(g.__file__).read_bytes()).hexdigest()[:16]
        if record["game_sha256"] != rule_hash:  # replaying it on today's rules would tell nothing
            totals["other rules"] += 1
            continue
        s, attacks, drinks, actions = replay(record)
        out = Counter(a["outcome"] for a in attacks)
        ok = (s.result or record["result"]) == record["result"] and s.boss_hp == record["boss_hp"]
        print(f"{f.name}: {record['result']}, {record['frames'] / g.FPS:.1f} s, your HP {s.hp}, boss HP {s.boss_hp}"
              f"{'' if ok else '  REPLAY MISMATCH'}")
        print(f"   attacks {len(attacks)}: {', '.join(f'{key} {out[key]}' for key in OUTCOMES)} |"
              f" swings {actions['swings']}, landed {actions['landed']}, stuns {actions['stuns']} | drinks {dict(drinks)}")
        if record["result"] == "dead":
            cause = death_cause(attacks)
            causes[cause.split(":")[1].strip().split(" (")[0] if ":" in cause else cause] += 1
            print(f"   died to: {cause}")
        totals["fights"] += 1
        totals[record["result"]] += 1
        for key in OUTCOMES:
            totals[key] += out[key]
        totals.update(actions)
        for a in attacks:
            t = timing(a)
            if t is not None and a["outcome"] in slide_times:
                slide_times[a["outcome"]].append(t)
            if a["outcome"] == "hit":
                totals[f"hit by {a['kind']}"] += 1
                totals["hit, " + ("no slide" if t is None else "early" if t < 0 else "late")] += 1
    n = totals["fights"]
    if totals["other rules"]:
        print(f"skipped {totals['other rules']} fights played on other rules (game.py has changed since)")
    seen = sum(totals[key] for key in OUTCOMES)
    print(f"\n=== {n} fights: {totals['victory']} won, {totals['dead']} lost, "
          f"{n - totals['victory'] - totals['dead']} restarted or quit")
    if seen:
        print("attacks: " + ", ".join(f"{key} {totals[key] / seen:.0%}" for key in OUTCOMES)
              + f"; swings {totals['swings']}, landed {totals['landed']}, stuns {totals['stuns']}")
    print("hits by kind:", {k[7:]: v for k, v in totals.items() if k.startswith("hit by ")})
    print("hits by timing:", {k[5:]: v for k, v in totals.items() if k.startswith("hit, ")})
    for key, times in slide_times.items():
        if times:
            times.sort()
            print(f"slide timing on '{key}': median {times[len(times) // 2]} frames after the lock "
                  f"(range {times[0]}..{times[-1]}, {len(times)} slides)")
    if causes:
        print("deaths:", dict(causes))


if __name__ == "__main__":
    main()
