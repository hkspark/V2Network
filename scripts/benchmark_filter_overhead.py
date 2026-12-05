"""
scripts/benchmark_filter_overhead.py
====================================
Metric 9 (Table 2): filter overhead.

Measures the per-message processing time of the receiver-side filter stages and
compares it with the per-message signature-verification time the paper quotes
(0.4 ms at K = 2,500 BSM/s). This is a SEPARATE micro-benchmark, not part of a
simulation run, so it never touches SUMO.

Stages timed (from kalman_ttc.py, the full pipeline):
  * stage 2  Kalman gate   : tracker.predict() + tracker.evaluate()
  * stage 3  criticality    : calculate_ttc() + heading/lane + compute_ttc_criticality()
Stage 1 (coarse pre-filter) is not implemented in the current pipeline, so it is
reported as not-implemented rather than timed.

Run:  python3 scripts/benchmark_filter_overhead.py --n 200000
"""
import sys
import types
import math
import time
import argparse
import random

# kalman_ttc imports traci at module load; the benchmark does not need SUMO, so
# stub traci if it is not installed in this environment.
try:
    import traci  # noqa: F401
except Exception:
    sys.modules["traci"] = types.ModuleType("traci")

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kalman_ttc import (
    SimpleKalmanTracker, calculate_ttc, compute_ttc_criticality,
    calculate_heading_alignment, calculate_lane_relevance,
)

VERIFY_MS_AT_2500 = 0.4   # paper's per-message verification time at K = 2,500


def benchmark(n=200000, seed=0):
    rng = random.Random(seed)
    ego = {"x": 0.0, "y": 0.0, "vx": 20.0, "vy": 0.0, "heading": 90.0,
           "road_id": "r0", "lane_index": 0}

    # one warm tracker to time predict+evaluate against
    tr = SimpleKalmanTracker(50.0, 1.0, 18.0, 0.0, dt=0.1)

    # ---- stage 2: Kalman gate (predict + evaluate) ----
    t0 = time.perf_counter()
    for _ in range(n):
        mx = 50.0 + rng.uniform(-2, 2)
        my = 1.0 + rng.uniform(-2, 2)
        tr.predict()
        tr.evaluate(mx, my, 18.0, 0.0)
    t_gate = time.perf_counter() - t0

    # ---- stage 3: criticality (ttc + heading + lane + score) ----
    t0 = time.perf_counter()
    for _ in range(n):
        sx = rng.uniform(5, 150)
        r = calculate_ttc(sx, 1.0, 18.0, 0.0, ego["x"], ego["y"], ego["vx"], ego["vy"])
        ha = calculate_heading_alignment(90.0, ego["heading"])
        lr = calculate_lane_relevance("r0", 0, ego["road_id"], ego["lane_index"])
        compute_ttc_criticality(r["distance"], r["ttc"], r["closing_speed"], ha, lr)
    t_crit = time.perf_counter() - t0

    gate_us = t_gate / n * 1e6
    crit_us = t_crit / n * 1e6
    total_us = gate_us + crit_us

    print(f"Messages timed per stage : {n:,}")
    print(f"Stage 1 pre-filter       : not implemented in current pipeline")
    print(f"Stage 2 Kalman gate      : {gate_us:8.3f} us/msg")
    print(f"Stage 3 criticality      : {crit_us:8.3f} us/msg")
    print(f"Filter total (stages 2-3): {total_us:8.3f} us/msg  "
          f"= {total_us/1000:.4f} ms/msg")
    print(f"Verification (ref)       : {VERIFY_MS_AT_2500:8.3f} ms/msg  (K=2,500)")
    ratio = (total_us / 1000.0) / VERIFY_MS_AT_2500
    print(f"Filter / verification    : {ratio:8.4f}x  "
          f"({'filtering is cheaper' if ratio < 1 else 'filtering costs more'})")
    return {"gate_us": gate_us, "crit_us": crit_us, "total_us": total_us,
            "verify_ms": VERIFY_MS_AT_2500, "ratio": ratio}


def main():
    ap = argparse.ArgumentParser(description="Metric 9: filter overhead benchmark")
    ap.add_argument("--n", type=int, default=200000, help="messages to time per stage")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    benchmark(args.n, args.seed)


if __name__ == "__main__":
    main()
