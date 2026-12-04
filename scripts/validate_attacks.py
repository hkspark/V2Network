"""
Standalone validation for attacks.py.

Runs each attack's forged BSMs through the REAL pipeline logic imported from the
team's kalman_ttc.py (SimpleKalmanTracker, calculate_ttc, compute_ttc_criticality),
with traci stubbed so no SUMO is needed. Confirms:

    A0  position jump  -> flagged by the Kalman gate (caught)
    A1  drift          -> slips under the 20 m gate (evades) while apparent
                          distance to the ego shrinks
    A2  collision ghost-> passes the gate (innovation ~0) AND scores >= 0.70
                          criticality with TTC <= claimed
"""
import sys
import types
import math
from pathlib import Path

# ---- stub traci so kalman_ttc imports cleanly without SUMO ----
sys.modules["traci"] = types.ModuleType("traci")

REPO_SCRIPTS = Path("/home/claude/repo_inspect/V2Network/scripts")
sys.path.insert(0, str(REPO_SCRIPTS))   # import the team's real pipeline code
sys.path.insert(0, "/home/claude/work")  # import attacks.py under test

from kalman_ttc import (                       # noqa: E402  (real pipeline code)
    SimpleKalmanTracker,
    calculate_ttc,
    compute_ttc_criticality,
    BSM_RESIDUAL_THRESHOLD,
    CRITICALITY_THRESHOLD,
)
import attacks                                  # noqa: E402


def moving_ego(step_idx, dt=0.1):
    """A simple ego: cruising east at 20 m/s along y=0."""
    return {"x": 20.0 * dt * step_idx, "y": 0.0, "vx": 20.0, "vy": 0.0}


def run(attacker, n_steps=60, dt=0.1):
    """Feed an attacker's forged BSMs through the real tracker + scorer."""
    trackers = {}
    rows = []
    for step_idx in range(n_steps):
        now = step_idx * dt
        ego = moving_ego(step_idx, dt)
        for bsm in attacker.step(now, step_idx, ego):
            sid = bsm["sender"]
            rx, ry = bsm["reported_x"], bsm["reported_y"]
            rvx, rvy = bsm["reported_vx"], bsm["reported_vy"]
            if sid not in trackers:
                trackers[sid] = SimpleKalmanTracker(rx, ry, rvx, rvy, dt=dt)
                continue  # first observation can't be evaluated (pipeline rule)
            res = trackers[sid].update(rx, ry, rvx, rvy)
            st = res["state"]
            ttc = calculate_ttc(st[0], st[1], st[2], st[3],
                                ego["x"], ego["y"], ego["vx"], ego["vy"])
            crit, score = compute_ttc_criticality(
                ttc["distance"], ttc["ttc"], ttc["closing_speed"])
            rows.append({
                "sender": sid,
                "residual": res["position_residual"],
                "suspicious": res["suspicious"],
                "ttc": ttc["ttc"],
                "distance": ttc["distance"],
                "criticality": score,
                "critical": crit,
            })
    return rows


def summarize(name, rows):
    n = len(rows)
    if n == 0:
        print(f"{name}: no evaluated messages")
        return
    caught = sum(r["suspicious"] for r in rows)
    passed = [r for r in rows if not r["suspicious"]]
    crit_passed = sum(r["critical"] for r in passed)
    finite_ttc = [r["ttc"] for r in passed if math.isfinite(r["ttc"])]
    print(f"\n{name}")
    print(f"  evaluated messages      : {n}")
    print(f"  flagged by Kalman gate  : {caught}/{n}  ({100*caught/n:.1f}%)")
    print(f"  passed the gate         : {len(passed)}")
    print(f"  of those, >=0.70 crit   : {crit_passed}")
    if finite_ttc:
        print(f"  min TTC among passed    : {min(finite_ttc):.2f} s")
    res = [r["residual"] for r in rows]
    print(f"  residual min/median/max : "
          f"{min(res):.1f} / {sorted(res)[len(res)//2]:.1f} / {max(res):.1f} m")


print(f"gate threshold = {BSM_RESIDUAL_THRESHOLD} m   "
      f"criticality threshold = {CRITICALITY_THRESHOLD}")

# A0 — expect almost everything flagged
a0 = attacks.make_attacker("A0", n_ghosts=3, beacons_per_step=2, jump_m=80.0, seed=1)
r0 = run(a0)
summarize("A0 position_jump (expect: caught)", r0)

# A1 — sweep delta_m to show the gate's filtering rate falling (H2)
print("\nA1 drift — delta_m sweep (expect: catch rate falls as delta shrinks)")
a1_rates = {}
for delta in (30.0, 20.0, 12.0, 6.0, 3.0, 1.0):
    a1 = attacks.make_attacker("A1", n_ghosts=3, beacons_per_step=1,
                               delta_m=delta, seed=1)
    rr = run(a1)
    caught = sum(r["suspicious"] for r in rr) / max(len(rr), 1)
    a1_rates[delta] = caught
    print(f"  delta={delta:5.1f} m  ->  caught by gate: {100*caught:5.1f}%")
# detail at a stealthy delta
a1 = attacks.make_attacker("A1", n_ghosts=3, beacons_per_step=1, delta_m=3.0, seed=1)
r1 = run(a1)
summarize("A1 drift @ delta=3 (expect: evades gate)", r1)
g = "atk_a1_0"
d = [row["distance"] for row in r1 if row["sender"] == g]
if d:
    print(f"  apparent distance of {g}: {d[0]:.0f} m -> {d[-1]:.0f} m "
          f"(ego sees it closing)")

# A2 — expect pass the gate AND high criticality
a2 = attacks.make_attacker("A2", n_ghosts=3, beacons_per_step=1,
                           claimed_ttc=3.0, spawn_range=90.0, seed=1)
r2 = run(a2)
summarize("A2 collision_ghost (expect: evades + critical)", r2)

# ---- assertions: fail loudly if an attack doesn't behave as specified ----
def rate(rows, key):
    return sum(r[key] for r in rows) / max(len(rows), 1)

assert rate(r0, "suspicious") > 0.8, "A0 should be caught by the Kalman gate"
assert a1_rates[3.0] < 0.1, "A1 at small delta should slip under the gate"
assert a1_rates[30.0] > 0.5, "A1 at delta>gate should be mostly caught"
a2_pass = [r for r in r2 if not r["suspicious"]]
assert len(a2_pass) / len(r2) > 0.8, "A2 should pass the gate"
assert sum(r["critical"] for r in a2_pass) > 0, "A2 should score as critical"
print("\nALL CHECKS PASSED")
