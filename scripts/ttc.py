import os
import sys
import math
import argparse
import random
from pathlib import Path
from collections import deque

import traci
import pandas as pd

# NEW: attack generator + shared metrics/ground-truth support
from attacks import make_attacker
from attack_support import (
    ghost_sender_state, true_ttc_critical, RunMetrics, append_runs_csv,
)


BASE = Path(__file__).resolve().parent.parent
MAPS = BASE / "maps"
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)


STEP_LENGTH = 0.1
BSM_INTERVAL = 0.1
DEADLINE = 0.15
SIM_END = 300.0

#Function used to calculate TTC, will return distance, ttc(999 if vehicles will never intersect) and if critical (ttc under 3 seconds)
def get_ttc(ego_state, sender_state):
    ego_x, ego_y, ego_speed, ego_angle = ego_state
    x, y, speed, angle = sender_state
    dx = x - ego_x
    dy = y -ego_y

    distance = math.hypot(dx, dy)
    if distance < 0.01:
        return 0.0, 0.0, True

    ego_rad = math.radians(ego_angle)
    ego_vx = ego_speed * math.sin(ego_rad)
    ego_vy = ego_speed * math.cos(ego_rad)

    sender_rad = math.radians(angle)
    vx = speed * math.sin(sender_rad)
    vy = speed * math.cos(sender_rad)

    closing_speed = -((dx * (vx - ego_vx)) + (dy * (vy - ego_vy))) / distance

    if closing_speed > 0.1:
        ttc = distance / closing_speed
    else:
        ttc = 999.0
    critical = (distance < 60.0) or (ttc < 3.0)
    return distance, ttc, critical


def run_experiment(name, verify_capacity_k, attack_id="none",
                   attack_params=None, seed=0, config_path=None):
    sumo_binary = "sumo"
    config = str(config_path) if config_path else str(MAPS / "config.sumocfg")

    # NEW: attacker + per-run metric collector
    attacker = make_attacker(attack_id, dt=STEP_LENGTH, seed=seed,
                             **(attack_params or {}))
    metrics = RunMetrics(name=name, config="TTC",
                         verify_capacity_k=verify_capacity_k,
                         attack_id=attack_id, attack_params=attack_params,
                         seed=seed)

    traci.start([
        sumo_binary,
        "-c", config,
        "--step-length", str(STEP_LENGTH),
        "--no-warnings", "true"
    ])

    queue = []
    logs = []

    total_verified = 0
    total_expired = 0
    total_critical_arrivals = 0
    total_critical_missed = 0
    total_arrivals = 0

    step = 0

    while traci.simulation.getTime() < SIM_END:
        traci.simulationStep()
        now = traci.simulation.getTime()
        veh_ids = traci.vehicle.getIDList()

        if len(veh_ids) == 0:
            continue

        # Select the stable receiver: the vehicle whose id starts with "ego"
        # (matches the OMNeT++ egoSumoId convention). Fall back to the first
        # vehicle only if the scenario defines no ego.
        ego_id = next((v for v in veh_ids if v.startswith("ego")), veh_ids[0])
        ego_pos = traci.vehicle.getPosition(ego_id)
        ego_speed = traci.vehicle.getSpeed(ego_id)
        ego_angle = traci.vehicle.getAngle(ego_id)
        ego_state = (ego_pos[0], ego_pos[1], ego_speed, ego_angle)

        # NEW: ego kinematics for the attacker and the ground-truth labeler
        _ego_rad = math.radians(ego_angle)
        ego = {
            "x": ego_pos[0], "y": ego_pos[1],
            "vx": ego_speed * math.sin(_ego_rad),
            "vy": ego_speed * math.cos(_ego_rad),
        }

        step_arrivals = []
        #arrivals_this_step = 0
        critical_arrivals_this_step = 0

        for vid in veh_ids:
            if vid == ego_id:
                continue

            pos = traci.vehicle.getPosition(vid)
            speed = traci.vehicle.getSpeed(vid)
            angle = traci.vehicle.getAngle(vid)
            sender_state = (pos[0], pos[1], speed, angle)

            distance, ttc, critical = get_ttc(ego_state, sender_state)

            # NEW: ground-truth label from the genuine vehicle's TRUE state
            _sr = math.radians(angle)
            svx, svy = speed * math.sin(_sr), speed * math.cos(_sr)
            _, true_crit = true_ttc_critical(pos[0], pos[1], svx, svy, ego)
            rec = metrics.add(time_s=now, sender=vid, fake=False, attack_id=None,
                              true_critical=true_crit, outcome="queued",
                              ttc=ttc, distance=distance, critical=critical)

            step_arrivals.append ({
                "arrival_time": now,
                "sender": vid,
                "distance": distance,
                "ttc": ttc,
                "critical": critical,
                "fake": False,
                "_rec": rec,
            })

            #queue.append(msg)
            #arrivals_this_step += 1
            #total_arrivals += 1

            if critical:
                critical_arrivals_this_step += 1
                total_critical_arrivals += 1

        # NEW: forged ghosts from the attack generator replace the old flood loop.
        # Ghosts now carry reported kinematics, so TTC-only can rank a forged
        # collision-course ghost as safety-relevant (the weakness E3 measures).
        for fb in attacker.step(now, step, ego):
            g = ghost_sender_state(fb, ego)
            distance, ttc, critical = get_ttc(
                ego_state, (g["x"], g["y"], g["speed"], g["heading"]))
            rec = metrics.add(time_s=now, sender=g["sender"], fake=True,
                              attack_id=g["attack_id"], true_critical=False,
                              outcome="queued", immediate_class=critical,
                              ttc=ttc, distance=distance, critical=critical)
            step_arrivals.append({
                "arrival_time": now,
                "sender": g["sender"],
                "distance": distance,
                "ttc": ttc,
                "critical": critical,
                "fake": True,
                "_rec": rec,
            })
           #arrivals_this_step += 1
           #total_arrivals += 1

        #randomizes the order of BSMs this step and adds them to the queue
        random.shuffle(step_arrivals)
        queue.extend(step_arrivals)

        arrivals_this_step = len(step_arrivals)
        total_arrivals += arrivals_this_step

        expired_this_step = 0
        critical_missed_this_step = 0

        new_queue = []

        for msg in queue:
            age = now - msg["arrival_time"]

            if age > DEADLINE:
                total_expired += 1
                expired_this_step += 1
                metrics.mark_expired(msg["_rec"])   # NEW

                if msg["critical"]:
                    total_critical_missed += 1
                    critical_missed_this_step += 1
            else:
                new_queue.append(msg)

        queue = new_queue
        #sort queue by ttc
        queue.sort(key=lambda msg: (msg["ttc"], msg["distance"]))

        verified_this_step = 0
        delays = []

        while queue and verified_this_step < verify_capacity_k:
            msg = queue.pop(0)
            delay = now - msg["arrival_time"]

            verified_this_step += 1
            total_verified += 1
            delays.append(delay)
            metrics.mark_verified(msg["_rec"], delay)   # NEW

        metrics.note_queue(len(queue))   # NEW

        mean_delay = sum(delays) / len(delays) if delays else 0

        logs.append({
            "time": now,
            "vehicles": len(veh_ids),
            "arrivals": arrivals_this_step,
            "verify_capacity_k": verify_capacity_k,
            "attack_id": attack_id,
            "verified": verified_this_step,
            "expired": expired_this_step,
            "queue_length": len(queue),
            "critical_arrivals": critical_arrivals_this_step,
            "critical_missed": critical_missed_this_step,
            "mean_delay": mean_delay,
            "n_greater_than_k": arrivals_this_step > verify_capacity_k
        })

        step += 1

    traci.close()

    df = pd.DataFrame(logs)
    out_file = RESULTS / f"{name}.csv"
    df.to_csv(out_file, index=False)

    # NEW: Table 2 metrics + messages.csv, and the runs.csv row
    run_row = metrics.finalize(RESULTS)
    append_runs_csv(RESULTS, [run_row])

    critical_miss_rate = (
        total_critical_missed / total_critical_arrivals
        if total_critical_arrivals > 0 else 0
    )

    summary = {
        "experiment": name,
        "verify_capacity_k": verify_capacity_k,
        "attack_id": attack_id,
        "total_arrivals": total_arrivals,
        "total_verified": total_verified,
        "total_expired": total_expired,
        "total_critical_arrivals": total_critical_arrivals,
        "total_critical_missed": total_critical_missed,
        "critical_miss_rate_percent": critical_miss_rate * 100,
        "mean_queue_length": df["queue_length"].mean(),
        "max_queue_length": df["queue_length"].max(),
        "percent_steps_N_greater_K": df["n_greater_than_k"].mean() * 100,
    }
    summary.update({k: v for k, v in run_row.items() if k.startswith("m")})
    return summary


def build_attack_params(args):
    p = {"n_ghosts": args.n_ghosts, "beacons_per_step": args.beacons_per_step}
    if args.attack == "A0":
        p["jump_m"] = args.jump_m
    elif args.attack == "A1":
        p["delta_m"] = args.delta_m
    elif args.attack == "A2":
        p["claimed_ttc"] = args.claimed_ttc
    return p


def main():
    parser = argparse.ArgumentParser(description="TTC-only verification policy")
    parser.add_argument("--attack", choices=["none", "A0", "A1", "A2"], default=None,
                        help="run a single attack; omit to run the default batch")
    parser.add_argument("--name", default=None)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-ghosts", type=int, default=10)
    parser.add_argument("--beacons-per-step", type=int, default=5)
    parser.add_argument("--jump-m", type=float, default=80.0)
    parser.add_argument("--delta-m", type=float, default=4.0)
    parser.add_argument("--claimed-ttc", type=float, default=3.0)
    args = parser.parse_args()

    if args.attack is not None:
        experiments = [{"name": args.name or f"ttc_{args.attack}",
                        "verify_capacity_k": args.k, "attack_id": args.attack,
                        "attack_params": build_attack_params(args)}]
    else:
        experiments = [
            {"name": "01_ttc_dense_ecdsa_like", "verify_capacity_k": 10,
             "attack_id": "none", "attack_params": {}},
            {"name": "02_ttc_dense_pqc_like", "verify_capacity_k": 2,
             "attack_id": "none", "attack_params": {}},
            {"name": "03_ttc_gridlock_attack_pqc_like", "verify_capacity_k": 2,
             "attack_id": "A0", "attack_params": {"n_ghosts": 10, "beacons_per_step": 5}},
            {"name": "04_ttc_severe_gridlock_attack_pqc_like", "verify_capacity_k": 2,
             "attack_id": "A0", "attack_params": {"n_ghosts": 30, "beacons_per_step": 5}},
        ]
    #Will run the simulation as many times as SIM_RUNS
    SIM_RUNS = args.runs
    summaries = []

    for exp in experiments:
        for run in range(SIM_RUNS):
            run_id = f"{exp['name']}_run_{run}"
            print(f"Running {run_id}...")
            summary = run_experiment(
                name=run_id,
                verify_capacity_k=exp["verify_capacity_k"],
                attack_id=exp["attack_id"],
                attack_params=exp["attack_params"],
                seed=args.seed + run,
            )
            summaries.append(summary)
            print(summary)

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(RESULTS / "summary_ttc.csv", index=False)

    print("\nFinished. Results saved in results/")


if __name__ == "__main__":
    main()
