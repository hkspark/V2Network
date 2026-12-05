#!/usr/bin/env python3
"""
scripts/run_experiments.py
==========================
Runs the full E1-E8 experiment plan from the draft paper (Table 3) and collects
everything the final report needs into results/.

Table 3 recap:
  E1 Reproduce FCFS baseline            FCFS         prototype scenario, A0
  E2 Reproduce Kalman validation        Kalman-only  prototype scenario, A0
  E3 Reproduce TTC-only weakness        TTC-only     prototype scenario, A0
  E4 Reproduce Kalman-assisted TTC      Kalman-TTC   prototype scenario, A0
  E5 Reproduce full pipeline vs FCFS    FCFS+KTTC    prototype scenario, A0
  E6 Normal overload                    all four     three densities, no attack
  E7 Attack evaluation                  all four     mid density, A1/A2 at several rates
  E8 Break-down analysis                FCFS+KTTC    sweep density / rate / K / Kalman threshold

There is no "E9": the "9" in the draft is METRIC 9 (filter overhead), which is a
separate micro-benchmark, not a simulation. This script runs it at the end
(benchmark_filter_overhead.py) unless --no-benchmark is given.

Each policy run already appends a row to results/runs.csv and writes a
<run>_messages.csv (via attack_support.RunMetrics). This script additionally:
  * repeats each run with fixed seeds (--runs) for confidence intervals,
  * writes results/experiments_summary.csv (tidy, one row per run),
  * writes results/breakdown_points.csv for the E8 sweeps (first swept value
    whose mean critical-miss rate exceeds 1%),
  * writes results/param_register.json (Objective 2 parameter register),
  * runs the metric-9 benchmark into results/filter_overhead.csv.

Densities (E6, E8) need SUMO route files with different insertion rates. This
script looks for maps/config_low.sumocfg, maps/config.sumocfg (mid), and
maps/config_high.sumocfg. If a density file is missing it falls back to
config.sumocfg and tags the row so you know the density was not really varied.

Examples:
  python3 scripts/run_experiments.py --runs 5                 # full plan
  python3 scripts/run_experiments.py --only E1,E2,E3,E4,E5    # reproduction only
  python3 scripts/run_experiments.py --only E7 --runs 5       # attack evaluation
  python3 scripts/run_experiments.py --quick                  # fast smoke (short sim)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
BASE = SCRIPTS.parent
MAPS = BASE / "maps"
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)

import fcfs
import ttc
import kalman
import kalman_ttc

POLICIES = {
    "FCFS": fcfs,
    "Kalman": kalman,
    "TTC": ttc,
    "Kalman-TTC": kalman_ttc,
}

# density label -> SUMO config file (fall back to config.sumocfg if absent)
DENSITY_FILES = {
    "low": "config_low.sumocfg",
    "mid": "config.sumocfg",
    "high": "config_high.sumocfg",
}

# A0 is the prototype's 50 Hz flood attacker (beacons_per_step 5 = 50 Hz at 0.1 s).
PROTOTYPE_A0 = {"n_ghosts": 20, "beacons_per_step": 5}

# A1/A2 are stealth attacks: they evade only at a LOW transmission rate. A high
# beacon rate floods their own Kalman track and over-converges the filter, so the
# gate catches them. Their baseline is therefore 10 Hz (beacons_per_step = 1); the
# transmission rate is then swept as its own variable (sweep_var "tx_rate_hz").
A1_BASE = {"n_ghosts": 20, "beacons_per_step": 1, "delta_m": 3.0}
A2_BASE = {"n_ghosts": 20, "beacons_per_step": 1, "claimed_ttc": 3.0}


def attack_base(attack):
    """Default parameters for an attack (a fresh dict each call)."""
    return {"A0": dict(PROTOTYPE_A0),
            "A1": dict(A1_BASE),
            "A2": dict(A2_BASE)}.get(attack, {})


def resolve_config(density):
    f = MAPS / DENSITY_FILES[density]
    if f.exists():
        return str(f), density
    return str(MAPS / "config.sumocfg"), f"{density}(fallback)"


def run_one(policy, name, k, attack_id, attack_params, seed,
            density="mid", sim_end=None, kalman_threshold=None):
    """Run a single policy/scenario and return its summary row."""
    mod = POLICIES[policy]
    cfg, dtag = resolve_config(density)

    saved_sim_end = mod.SIM_END
    saved_thr = getattr(mod, "BSM_RESIDUAL_THRESHOLD", None)
    if sim_end is not None:
        mod.SIM_END = sim_end
    if kalman_threshold is not None and hasattr(mod, "BSM_RESIDUAL_THRESHOLD"):
        mod.BSM_RESIDUAL_THRESHOLD = kalman_threshold
    try:
        s = mod.run_experiment(name=name, verify_capacity_k=k,
                               attack_id=attack_id,
                               attack_params=attack_params or {},
                               seed=seed, config_path=cfg)
    finally:
        mod.SIM_END = saved_sim_end
        if saved_thr is not None:
            mod.BSM_RESIDUAL_THRESHOLD = saved_thr

    s["policy"] = policy
    s["density"] = dtag
    s["seed"] = seed
    s["k_per_step"] = k
    s["kalman_threshold"] = kalman_threshold if kalman_threshold is not None else saved_thr
    return s


# ---------------------------------------------------------------------------
# experiment definitions: each returns a list of run-spec dicts
# ---------------------------------------------------------------------------
def specs_E1_E5():
    """E1-E5: reproduce the prototype's five experiments, prototype scenario + A0."""
    out = []
    out.append(dict(exp="E1", policy="FCFS", k=2, attack="A0", params=PROTOTYPE_A0))
    out.append(dict(exp="E2", policy="Kalman", k=2, attack="A0", params=PROTOTYPE_A0))
    out.append(dict(exp="E3", policy="TTC", k=2, attack="A0", params=PROTOTYPE_A0))
    out.append(dict(exp="E4", policy="Kalman-TTC", k=2, attack="A0", params=PROTOTYPE_A0))
    # E5: full pipeline vs FCFS, side by side
    out.append(dict(exp="E5", policy="FCFS", k=2, attack="A0", params=PROTOTYPE_A0))
    out.append(dict(exp="E5", policy="Kalman-TTC", k=2, attack="A0", params=PROTOTYPE_A0))
    return out


def specs_E6():
    """E6: all four policies, three densities, no attack."""
    out = []
    for policy in POLICIES:
        for density in ("low", "mid", "high"):
            out.append(dict(exp="E6", policy=policy, k=2, attack="none",
                            params={}, density=density))
    return out


def _with(attack, **overrides):
    """Attack base params with overrides applied."""
    p = attack_base(attack)
    p.update(overrides)
    return p


def specs_E7(beacon_grid):
    """E7: all four policies, mid density, A1 and A2 across transmission rates.
    The attacker rate is the per-sender beacon rate (beacons_per_step); rate in Hz
    is beacons_per_step * 10 (one step = 0.1 s)."""
    out = []
    for policy in POLICIES:
        for attack in ("A1", "A2"):
            for b in beacon_grid:
                out.append(dict(exp="E7", policy=policy, k=2, attack=attack,
                                params=_with(attack, beacons_per_step=b),
                                density="mid",
                                sweep_var="tx_rate_hz", sweep_val=b * 10))
    return out


def specs_E8(beacon_grid, k_grid, thr_grid, delta_grid):
    """E8: FCFS and Kalman-TTC, sweep one variable at a time."""
    out = []
    policies = ["FCFS", "Kalman-TTC"]

    # density sweep (A2 at its stealth baseline)
    for policy in policies:
        for density in ("low", "mid", "high"):
            out.append(dict(exp="E8", policy=policy, k=2, attack="A2",
                            params=_with("A2"), density=density,
                            sweep_var="density", sweep_val=density))

    # transmission-rate sweep (A2): higher rate -> easier to catch
    for policy in policies:
        for b in beacon_grid:
            out.append(dict(exp="E8", policy=policy, k=2, attack="A2",
                            params=_with("A2", beacons_per_step=b), density="mid",
                            sweep_var="tx_rate_hz", sweep_val=b * 10))

    # verifier-capacity K sweep (A2) -- per-step K; per-second = K / 0.1
    for policy in policies:
        for k in k_grid:
            out.append(dict(exp="E8", policy=policy, k=k, attack="A2",
                            params=_with("A2"), density="mid",
                            sweep_var="k_per_step", sweep_val=k))

    # drift-step delta sweep (Kalman-TTC vs A1): H2 -- filtering falls as delta drops
    for d in delta_grid:
        out.append(dict(exp="E8", policy="Kalman-TTC", k=2, attack="A1",
                        params=_with("A1", delta_m=d), density="mid",
                        sweep_var="delta_m", sweep_val=d))

    # Kalman-threshold sweep (Kalman-TTC vs A1): catch-drift vs false-discard trade-off
    for thr in thr_grid:
        out.append(dict(exp="E8", policy="Kalman-TTC", k=2, attack="A1",
                        params=_with("A1"), density="mid",
                        sweep_var="kalman_threshold", sweep_val=thr,
                        kalman_threshold=thr))
    return out


def breakdown_points(df):
    """For each E8 sweep (policy, sweep_var), the first swept value whose mean
    m1_critical_miss_rate_pct exceeds 1%."""
    rows = []
    e8 = df[(df["exp"] == "E8") & df["sweep_var"].notna()]
    for (policy, var), grp in e8.groupby(["policy", "sweep_var"]):
        agg = grp.groupby("sweep_val")["m1_critical_miss_rate_pct"].mean()
        # keep natural order where values are numeric; density stays label order
        try:
            agg = agg.reindex(sorted(agg.index, key=lambda v: float(v)))
        except (TypeError, ValueError):
            pass
        bp = None
        for val, miss in agg.items():
            if miss > 1.0:
                bp = val
                break
        rows.append({"policy": policy, "sweep_var": var,
                     "breakdown_value": bp,
                     "note": "first swept value with mean critical-miss > 1%"})
    return pd.DataFrame(rows)


def param_register():
    """Objective 2: record every parameter the pipeline uses, with its source."""
    kt = kalman_ttc
    return {
        "step_length_s": kt.STEP_LENGTH,
        "deadline_s": kt.DEADLINE,
        "sim_end_s": kt.SIM_END,
        "bsm_residual_threshold_m": kt.BSM_RESIDUAL_THRESHOLD,
        "nis_threshold": 13.2767,
        "ttc_horizon_s": kt.TTC_HORIZON,
        "collision_distance_m": kt.COLLISION_DISTANCE_M,
        "max_criticality_range_m": kt.MAX_CRITICALITY_RANGE,
        "criticality_threshold_tau_h": kt.CRITICALITY_THRESHOLD,
        "max_closing_speed_mps": kt.MAX_CLOSING_SPEED_MPS,
        "criticality_weights": {"ttc": 0.35, "distance": 0.25, "closing": 0.15,
                                "heading": 0.15, "lane": 0.10},
        "kalman_P0_diag": [4.0, 4.0, 9.0, 9.0],
        "kalman_R_diag": [2.5 ** 2, 2.5 ** 2, 1.5 ** 2, 1.5 ** 2],
        "kalman_accel_std": 3.0,
        "ground_truth_ttc_horizon_s": 3.0,
        "ground_truth_distance_m": 15.0,
        "prototype_A0_load": PROTOTYPE_A0,
        "note": "k is per simulation step; per-second = k / step_length",
    }


def main():
    ap = argparse.ArgumentParser(description="Run the E1-E8 experiment plan")
    ap.add_argument("--only", default=None,
                    help="comma-separated subset, e.g. E1,E5,E7 (default: all)")
    ap.add_argument("--runs", type=int, default=3, help="repeats per run (seeds)")
    ap.add_argument("--seed", type=int, default=0, help="base seed")
    ap.add_argument("--sim-end", type=float, default=None,
                    help="override SIM_END seconds (default: each script's 300)")
    ap.add_argument("--quick", action="store_true",
                    help="fast smoke: short sim, small grids, 1 run")
    ap.add_argument("--no-benchmark", action="store_true",
                    help="skip the metric-9 filter-overhead benchmark")
    args = ap.parse_args()

    want = set(args.only.split(",")) if args.only else {"E1", "E2", "E3", "E4", "E5",
                                                        "E6", "E7", "E8"}
    runs = 1 if args.quick else args.runs
    sim_end = 20.0 if args.quick else args.sim_end

    # transmission-rate sweep is over beacons_per_step (rate Hz = value * 10)
    beacon_grid = [1, 5] if args.quick else [1, 2, 5, 10]
    k_grid = [10, 2] if args.quick else [10, 5, 3, 2, 1]
    thr_grid = [10, 20] if args.quick else [5, 10, 15, 20, 25, 30, 35, 40]
    delta_grid = [2, 12] if args.quick else [1, 2, 3, 6, 12, 20]

    # assemble run specs
    specs = []
    if {"E1", "E2", "E3", "E4", "E5"} & want:
        specs += [s for s in specs_E1_E5() if s["exp"] in want]
    if "E6" in want:
        specs += specs_E6()
    if "E7" in want:
        specs += specs_E7(beacon_grid)
    if "E8" in want:
        specs += specs_E8(beacon_grid, k_grid, thr_grid, delta_grid)

    total = len(specs) * runs
    print(f"Planned runs: {len(specs)} specs x {runs} repeats = {total}")
    if sim_end is None:
        print("Using each script's SIM_END (300 s). This can take a long time; "
              "use --quick for a smoke test or --only to subset.")
    print()

    all_rows = []
    done = 0
    t_start = time.time()
    for spec in specs:
        for r in range(runs):
            seed = args.seed + r
            density = spec.get("density", "mid")
            tag = f"{spec['exp']}_{spec['policy']}_{spec['attack']}"
            if spec.get("sweep_var"):
                tag += f"_{spec['sweep_var']}={spec['sweep_val']}"
            if density != "mid":
                tag += f"_{density}"
            run_name = f"{tag}_seed{seed}"
            done += 1
            print(f"[{done}/{total}] {run_name}")
            summary = run_one(
                policy=spec["policy"], name=run_name, k=spec["k"],
                attack_id=spec["attack"], attack_params=spec["params"],
                seed=seed, density=density, sim_end=sim_end,
                kalman_threshold=spec.get("kalman_threshold"),
            )
            summary["exp"] = spec["exp"]
            summary["attack"] = spec["attack"]
            summary["sweep_var"] = spec.get("sweep_var")
            summary["sweep_val"] = spec.get("sweep_val")
            all_rows.append(summary)

    df = pd.DataFrame(all_rows)
    df.to_csv(RESULTS / "experiments_summary.csv", index=False)
    print(f"\nWrote results/experiments_summary.csv ({len(df)} rows)")

    if "E8" in want and not df.empty:
        bp = breakdown_points(df)
        bp.to_csv(RESULTS / "breakdown_points.csv", index=False)
        print(f"Wrote results/breakdown_points.csv ({len(bp)} sweeps)")

    (RESULTS / "param_register.json").write_text(json.dumps(param_register(), indent=2))
    print("Wrote results/param_register.json")

    if not args.no_benchmark:
        try:
            import benchmark_filter_overhead as bench
            print("\nMetric 9 - filter overhead benchmark:")
            res = bench.benchmark(n=20000 if args.quick else 200000, seed=args.seed)
            pd.DataFrame([res]).to_csv(RESULTS / "filter_overhead.csv", index=False)
            print("Wrote results/filter_overhead.csv")
        except Exception as e:
            print(f"(benchmark skipped: {e})")

    print(f"\nDone in {time.time() - t_start:.1f}s. "
          f"Per-run detail is in results/runs.csv and *_messages.csv.")


if __name__ == "__main__":
    main()
