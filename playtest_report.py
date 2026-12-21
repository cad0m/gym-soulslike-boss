"""Report on the fights saved by play.py: python playtest_report.py [folder]   (default: playtests/)

Each fight is replayed from its seed and inputs (game.py is deterministic), then summarised:
- every boss attack: kind, phase, outcome (hit / perfect dodge / dodged / free), when you slid (frames after the lock;
  negative = before the red, too early) and which way (away from him / sideways / through him);
- poise cracks and stuns, drinks (finished / spilled), damage dealt and taken;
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

def way(s, rx, ry):
    """Slide direction relative to where the boss started his release move."""
    x0, y0 = g.release_start(s)
    ux, uy = g.unit(s.px - x0, s.py - y0)
    along = rx * ux + ry * uy
    if along > 0.7:
        return "away"
    if along < -0.7:
        return "through"
    return "sideways"


def hit_if_still(t):
    """Replay the current attack with the player standing still: True if it would hit."""
    t.hp = 10_000
    while t.boss_state in ("wind", "release") or (t.boss_state == "attack" and not t.boss_hit_done):
        g.update(t, 0, 0, False, False, False)
        if t.hurt == g.HURT_FLASH:
            return True
    return False


def replay(record):
    s = g.new_game(record["seed"])
    attacks = []
    drinks = Counter()
    cur = None
    dealt = 0
    for move_x, move_y, roll, attack, heal in record["inputs"]:
        prev = copy.copy(s)
        g.update(s, move_x, move_y, bool(roll), bool(attack), bool(heal))
        dealt += max(0, prev.boss_hp - s.boss_hp)
        if prev.boss_state in ("idle", "stagger") and s.boss_state == "wind":
            free = not hit_if_still(copy.deepcopy(s))  # from the start of the tell
            cur = {"kind": s.boss_kind, "phase": g.phase(s), "string": s.string_left > 0, "free": free,
                   "lock": None, "slide": None, "way": None, "stamina_at_lock": None, "drinking": False}
        if cur is not None:
            if prev.boss_state == "wind" and s.boss_state == "release":
                cur["lock"] = s.frame
                cur["stamina_at_lock"] = s.stamina
            if s.roll == g.ROLL_FRAMES and prev.roll != g.ROLL_FRAMES and cur["slide"] is None:
                cur["slide"] = s.frame
                cur["slide_way"] = (s.rx, s.ry)
            if s.drink > 0:
                cur["drinking"] = True
            if prev.boss_state == "release" and s.boss_state in ("attack", "stagger"):
                if cur["slide"] is not None:
                    cur["way"] = way(s, *cur["slide_way"])
                if s.hurt == g.HURT_FLASH:
                    cur["outcome"] = "hit"
                elif s.boss_state == "stagger" or s.poise > prev.poise:
                    cur["outcome"] = "perfect"
                elif cur["free"]:
                    cur["outcome"] = "free"
                else:
                    cur["outcome"] = "dodged"
                cur["stun"] = s.boss_state == "stagger"
                attacks.append(cur)
                cur = None
        if s.flasks < prev.flasks:
            drinks["started"] += 1
        if prev.drink > 0 and s.drink == 0:
            drinks["finished" if s.hp > prev.hp else "spilled"] += 1
        if s.result:
            break
    return s, attacks, drinks, dealt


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
        return "unknown"
    t = timing(a)
    if a["drinking"]:
        why = "hit while drinking"
    elif t is None:
        why = "no stamina for a slide" if (a["stamina_at_lock"] or 0) < g.ROLL_COST else "no slide before the hit (missed it or too slow)"
    elif t < 0:
        why = "slid too early (before the red)"
    else:
        why = f"slid {t} frames after the lock (the hit came {g.KINDS[a['kind']][2]} frames after it)"
    return f"{a['kind']} (phase {a['phase']}): {why}"


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "playtests"
    files = sorted(folder.glob("*.json"))
    if not files:
        print(f"no fights in {folder}")
        return
    rule_hash = None
    totals = Counter()
    slide_times = {"perfect": [], "dodged": [], "hit": []}
    causes = Counter()
    for f in files:
        record = json.loads(f.read_text())
        rule_hash = rule_hash or hashlib.sha256(Path(g.__file__).read_bytes()).hexdigest()[:16]
        note = "" if record["game_sha256"] == rule_hash else "  (played on other rules: replay may differ)"
        s, attacks, drinks, dealt = replay(record)
        out = Counter(a["outcome"] for a in attacks)
        stuns = sum(a["stun"] for a in attacks)
        ok = (s.result or record["result"]) == record["result"] and s.boss_hp == record["boss_hp"]
        print(f"{f.name}: {record['result']}, {record['frames'] / g.FPS:.1f} s, your HP {s.hp}, boss HP {s.boss_hp}"
              f"{'' if ok else '  REPLAY MISMATCH'}{note}")
        print(f"   attacks {len(attacks)}: perfect {out['perfect']}, dodged {out['dodged']}, hit {out['hit']},"
              f" free {out['free']} | stuns {stuns} | damage dealt {dealt} | drinks {dict(drinks)}")
        if record["result"] == "dead":
            cause = death_cause(attacks)
            causes[cause.split(":")[1].strip().split(" (")[0] if ":" in cause else cause] += 1
            print(f"   died to: {cause}")
        totals["fights"] += 1
        totals[record["result"]] += 1
        for key in ("perfect", "dodged", "hit", "free"):
            totals[key] += out[key]
        totals["stuns"] += stuns
        for a in attacks:
            t = timing(a)
            if t is not None and a["outcome"] in slide_times:
                slide_times[a["outcome"]].append(t)
            if a["outcome"] == "hit":
                totals[f"hit by {a['kind']}"] += 1
                totals["hit, " + ("no slide" if t is None else "early" if t < 0 else "late")] += 1
    n = totals["fights"]
    seen = totals["perfect"] + totals["dodged"] + totals["hit"] + totals["free"]
    print(f"\n=== {n} fights: {totals['victory']} won, {totals['dead']} lost, "
          f"{n - totals['victory'] - totals['dead']} restarted or quit")
    if seen:
        print(f"attacks: perfect {totals['perfect'] / seen:.0%}, dodged {totals['dodged'] / seen:.0%}, "
              f"hit {totals['hit'] / seen:.0%}, free {totals['free'] / seen:.0%}; stuns {totals['stuns']}")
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
