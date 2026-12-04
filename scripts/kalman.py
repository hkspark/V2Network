import os
import sys
import math
import argparse
from pathlib import Path
from collections import deque
import heapq

import traci
import pandas as pd
import numpy as np

# NEW: attack generator + shared metrics/ground-truth support
from attacks import make_attacker
from attack_support import (
    ghost_sender_state, true_ttc_critical, RunMetrics, append_runs_csv,
)


BASE = Path(__file__).resolve().parent.parent
MAPS = BASE / "maps"
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)


#Interval of each step
STEP_LENGTH = 0.1
#Time before message expires
DEADLINE = 0.15
#Entire simulation end
SIM_END = 300.0
#Threshold for Kalman detection calculation
BSM_RESIDUAL_THRESHOLD = 20.0


class SimpleKalmanTracker:
    """
    Constant-velocity Kalman filter.

    State: [x, y, vx, vy]
    Measurement: [x, y, vx, vy]
    """

    def __init__(
        self,
        initial_x,
        initial_y,
        initial_vx,
        initial_vy,
        dt=0.1
    ):
        self.dt = dt

        #matrix of initial position of vehicle (x, y, velocity x, velocity y)
        self.x = np.array([
            initial_x,
            initial_y,
            initial_vx,
            initial_vy
        ], dtype=float)

        #Initial covariance matrix (uncertainty in data)
        self.P = np.diag([4.0, 4.0, 9.0, 9.0])

        # Measurement noise covariance (standard deviation of actual)
        self.R = np.diag([
            2.5 ** 2,
            2.5 ** 2,
            1.5 ** 2,
            1.5 ** 2
        ])

        # Acceleration process-noise standard deviation
        self.accel_std = 3.0

    def predict(self, dt=None):
        if dt is None:
            dt = self.dt

        #state transition matrix
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=float)

        q = self.accel_std ** 2

        q_block = np.array([
            [dt ** 4 / 4, dt ** 3 / 2],
            [dt ** 3 / 2, dt ** 2]
        ]) * q

        self.Q = np.zeros((4, 4))

        # Position/velocity noise for x
        self.Q[np.ix_([0, 2], [0, 2])] = q_block

        # Position/velocity noise for y
        self.Q[np.ix_([1, 3], [1, 3])] = q_block

        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        return self.x.copy()

    def update(self, meas_x, meas_y, meas_vx, meas_vy):
        """
        Predict, calculate innovation and NIS, then update only
        if the measurement passes the statistical gate.
        """
        predicted_state = self.predict()

        z = np.array([
            meas_x,
            meas_y,
            meas_vx,
            meas_vy
        ], dtype=float)

        H = np.eye(4)

        innovation = z - (H @ predicted_state)

        S = H @ self.P @ H.T + self.R

        # NIS: innovation.T * inverse(S) * innovation
        nis = float(
            innovation.T @ np.linalg.solve(S, innovation)
        )

        position_residual = float(
            np.linalg.norm(innovation[:2])
        )

        # 4 degrees of freedom, approximately 99% confidence
        nis_threshold = 13.2767

        suspicious_nis = nis > nis_threshold

        suspicious_pos = position_residual > BSM_RESIDUAL_THRESHOLD

        suspicious = suspicious_pos or suspicious_nis

        if not suspicious:
            K = self.P @ H.T @ np.linalg.inv(S)

            self.x = predicted_state + K @ innovation

            I = np.eye(4)

            # Joseph form covariance update for numerical stability
            self.P = (
                (I - K @ H) @ self.P @ (I - K @ H).T
                + K @ self.R @ K.T
            )
            return {
                "nis": nis,
                "threshold": BSM_RESIDUAL_THRESHOLD,
                "position_residual": position_residual,
                "suspicious": suspicious,
                "state": self.x.copy()
            }
        else:
            return {
                "nis": nis,
                "position_residual": position_residual,
                "suspicious": True
            }


def is_critical(ego_state, sender_state):
    ego_x, ego_y, ego_speed = ego_state
    x, y, speed = sender_state

    #distance = abs(x - ego_x)
    #changed distance to accurately measure using x and y cordinates
    distance = math.hypot(x - ego_x, y - ego_y)
    relative_speed = max(speed - ego_speed, 0.1)
    ttc = distance / relative_speed

    return distance < 60 or ttc < 3.0


def compute_kalman_priority(residual, nis):
    """
    Pure Kalman-based priority without TTC or kinematic distance.
    Lower score = higher priority in the min-heap.
    """
    # Flag as critical if position residual exceeds threshold (or NIS > 95% chi-square)
    is_crit = residual < 5

    # Pure Kalman score based on innovation residual and NIS
    risk_score = (residual * 10.0) + nis
    return is_crit, risk_score


def run_experiment(name, verify_capacity_k, attack_id="none",
                   attack_params=None, seed=0, config_path=None):
    sumo_binary = "sumo"
    config = str(config_path) if config_path else str(MAPS / "config.sumocfg")

    # NEW: attacker + per-run metric collector
    attacker = make_attacker(attack_id, dt=STEP_LENGTH, seed=seed,
                             **(attack_params or {}))
    metrics = RunMetrics(name=name, config="Kalman",
                         verify_capacity_k=verify_capacity_k,
                         attack_id=attack_id, attack_params=attack_params,
                         seed=seed)

    traci.start(
        [
            sumo_binary,
            "-c",
            config,
            "--step-length",
            str(STEP_LENGTH),
            "--no-warnings",
            "true",
        ]
    )

    # Priority queue stores items as: (priority_score, insertion_counter, msg)
    priority_queue = []
    trackers = {}  # Map of sender_id -> SimpleKalmanTracker
    logs = []

    total_verified = 0
    total_expired = 0
    total_arrivals = 0
    total_critical_arrivals = 0
    total_critical_missed = 0
    counter = 0
    step = 0

    total_forged_bsms = 0
    total_forged_bsms_detected = 0
    total_false_alarms = 0
    total_legitimate_bsms = 0

    true_positives = 0
    false_positives = 0
    true_negatives = 0
    false_negatives = 0

    while traci.simulation.getTime() < SIM_END:
        traci.simulationStep()
        now = traci.simulation.getTime()
        veh_ids = traci.vehicle.getIDList()

        if len(veh_ids) == 0:
            step += 1
            continue

        # Select the stable receiver: the vehicle whose id starts with "ego"
        # (matches the OMNeT++ egoSumoId convention). Fall back to the first
        # vehicle only if the scenario defines no ego.
        ego_id = next((v for v in veh_ids if v.startswith("ego")), veh_ids[0])
        ego_pos = traci.vehicle.getPosition(ego_id)
        ego_speed = traci.vehicle.getSpeed(ego_id)
        ego_angle = math.radians(traci.vehicle.getAngle(ego_id))
        ego_state = (ego_pos[0], ego_pos[1], ego_speed)
        ego = {
            "x": ego_pos[0], "y": ego_pos[1],
            "vx": ego_speed * math.sin(ego_angle),
            "vy": ego_speed * math.cos(ego_angle),
        }

        arrivals_this_step = 0
        forged_detected_this_step = 0
        false_alarms_this_step = 0
        critical_arrivals_this_step = 0

        # NEW: build sender observations = genuine vehicles + forged ghosts.
        # Ghosts are independent senders with their own Kalman track, which is
        # what lets A1/A2 pass the gate; the old attacked_ids hijack is gone.
        senders = []
        for vid in veh_ids:
            if vid == ego_id:
                continue
            pos = traci.vehicle.getPosition(vid)
            speed = traci.vehicle.getSpeed(vid)
            angle = math.radians(traci.vehicle.getAngle(vid))
            senders.append({
                "sender": vid, "x": pos[0], "y": pos[1],
                "vx": speed * math.sin(angle), "vy": speed * math.cos(angle),
                "speed": speed, "fake": False, "attack_id": None,
            })
        for fb in attacker.step(now, step, ego):
            g = ghost_sender_state(fb, ego)
            senders.append({
                "sender": g["sender"], "x": g["x"], "y": g["y"],
                "vx": g["vx"], "vy": g["vy"], "speed": g["speed"],
                "fake": True, "attack_id": g["attack_id"],
            })

        # Process each sender's BSM (core Kalman logic unchanged).
        for s in senders:
            vid = s["sender"]
            actual_x, actual_y = s["x"], s["y"]
            actual_vx, actual_vy = s["vx"], s["vy"]
            sender_state = (actual_x, actual_y, s["speed"])
            is_forged_sender = s["fake"]

            # ground-truth critical label (metrics only; pipeline never reads it)
            if is_forged_sender:
                gt_critical = False
            else:
                _, gt_critical = true_ttc_critical(
                    actual_x, actual_y, actual_vx, actual_vy, ego)

            critical = is_critical(ego_state, sender_state)

            if critical and not is_forged_sender:
                critical_arrivals_this_step += 1
                total_critical_arrivals += 1

            # Initialize the sender's Kalman tracker.
            # The first observation establishes the baseline (not evaluated/queued).
            if vid not in trackers:
                trackers[vid] = SimpleKalmanTracker(
                    actual_x, actual_y, actual_vx, actual_vy, dt=STEP_LENGTH)
                continue

            is_forged = is_forged_sender
            result = trackers[vid].update(actual_x, actual_y, actual_vx, actual_vy)

            nis = result["nis"]
            residual = result["position_residual"]
            detected = result["suspicious"]

            # Detection counters (unchanged).
            if is_forged:
                total_forged_bsms += 1
                if detected:
                    true_positives += 1
                    total_forged_bsms_detected += 1
                    forged_detected_this_step += 1
                    classification = "true_positive"
                else:
                    false_negatives += 1
                    classification = "false_negative"
            else:
                total_legitimate_bsms += 1
                if detected:
                    false_positives += 1
                    total_false_alarms += 1
                    false_alarms_this_step += 1
                    classification = "false_positive"
                else:
                    true_negatives += 1
                    classification = "true_negative"

            # Reject suspicious messages before queue insertion.
            if detected:
                # NEW: metric record — discarded by the Kalman gate (stage 2)
                metrics.add(time_s=now, sender=vid, fake=is_forged,
                            attack_id=s["attack_id"], true_critical=gt_critical,
                            outcome="discarded", discard_stage="kalman_gate",
                            immediate_class=False, classification=classification,
                            nis=nis, residual=residual, detected=True,
                            critical=critical)
                arrivals_this_step += 1
                total_arrivals += 1
                continue

            msg = {
                "arrival_time": now,
                "sender": vid,
                "fake": is_forged,
                "critical": critical,
                "residual": residual,
                "nis": nis,
                "detected": detected,
            }
            # NEW: metric record — entered the queue (Kalman-only has no critical class)
            rec = metrics.add(time_s=now, sender=vid, fake=is_forged,
                              attack_id=s["attack_id"], true_critical=gt_critical,
                              outcome="queued", discard_stage=None,
                              immediate_class=False, classification=classification,
                              nis=nis, residual=residual, detected=False,
                              critical=critical)
            msg["_rec"] = rec

            heapq.heappush(priority_queue, (counter, msg))

            counter += 1
            arrivals_this_step += 1
            total_arrivals += 1

        # -------------------------------------------------
        # Queue processing happens ONCE per simulation step.
        # -------------------------------------------------
        verified_this_step = 0
        expired_this_step = 0
        critical_missed_this_step = 0
        delays = []

        valid_queue = []

        while priority_queue:
            cnt, msg = heapq.heappop(priority_queue)
            age = now - msg["arrival_time"]

            if age > DEADLINE:
                total_expired += 1
                expired_this_step += 1
                metrics.mark_expired(msg["_rec"])   # NEW

                if msg["critical"]:
                    total_critical_missed += 1
                    critical_missed_this_step += 1
            else:
                heapq.heappush(valid_queue, (cnt, msg))

        priority_queue = valid_queue

        # Verify up to K messages per simulation step.
        while priority_queue and verified_this_step < verify_capacity_k:
            cnt, msg = heapq.heappop(priority_queue)
            delay = now - msg["arrival_time"]

            verified_this_step += 1
            total_verified += 1
            delays.append(delay)
            metrics.mark_verified(msg["_rec"], delay)   # NEW

        metrics.note_queue(len(priority_queue))   # NEW

        mean_delay = (sum(delays) / len(delays) if delays else 0)

        logs.append({
            "time": now,
            "vehicles": len(veh_ids),
            "arrivals": arrivals_this_step,
            "verify_capacity_k": verify_capacity_k,
            "attack_id": attack_id,
            "verified": verified_this_step,
            "critical_arrivals": critical_arrivals_this_step,
            "critical_missed": critical_missed_this_step,
            "expired": expired_this_step,
            "queue_length": len(priority_queue),
            "mean_delay": mean_delay,
            "n_greater_than_k": arrivals_this_step > verify_capacity_k,
            "forged_bsms_detected": forged_detected_this_step,
            "false_alarms": false_alarms_this_step,
        })
        step += 1

    traci.close()

    df = pd.DataFrame(logs)
    out_file = RESULTS / f"{name}_kalman.csv"
    df.to_csv(out_file, index=False)

    # NEW: Table 2 metrics + messages.csv + runs.csv row
    run_row = metrics.finalize(RESULTS)
    append_runs_csv(RESULTS, [run_row])

    critical_miss_rate = (
        total_critical_missed / total_critical_arrivals
        if total_critical_arrivals > 0 else 0
    )

    summary = {
        "experiment": f"{name}_kalman",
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
        "total_forged_bsms": total_forged_bsms,
        "forged_bsms_detected": total_forged_bsms_detected,
        "forged_detection_rate_percent": (
            total_forged_bsms_detected / total_forged_bsms * 100
            if total_forged_bsms > 0 else 0
        ),
        "false_alarms": total_false_alarms,
        "total_legitimate_bsms": total_legitimate_bsms,
        "false_alarm_rate_percent": (
            total_false_alarms / total_legitimate_bsms * 100
            if total_legitimate_bsms > 0 else 0
        ),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "true_negatives": true_negatives,
        "false_negatives": false_negatives,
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
    parser = argparse.ArgumentParser(description="Kalman-only verification policy")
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
        experiments = [{"name": args.name or f"kalman_{args.attack}",
                        "verify_capacity_k": args.k, "attack_id": args.attack,
                        "attack_params": build_attack_params(args)}]
    else:
        experiments = [
            {"name": "01_dense_ecdsa_like", "verify_capacity_k": 10,
             "attack_id": "none", "attack_params": {}},
            {"name": "02_dense_pqc_like", "verify_capacity_k": 2,
             "attack_id": "none", "attack_params": {}},
            {"name": "03_gridlock_attack_pqc_like", "verify_capacity_k": 2,
             "attack_id": "A0", "attack_params": {"n_ghosts": 10, "beacons_per_step": 5}},
            {"name": "04_severe_gridlock_attack_pqc_like", "verify_capacity_k": 2,
             "attack_id": "A0", "attack_params": {"n_ghosts": 30, "beacons_per_step": 5}},
        ]

    summaries = []
    for exp in experiments:
        for run in range(args.runs):
            run_id = exp["name"] if args.runs == 1 else f"{exp['name']}_run_{run}"
            print(f"Running Kalman Policy Experiment: {run_id}...")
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
    summary_df.to_csv(RESULTS / "kalman_summary.csv", index=False)

    print("\nKalman experiments finished. Results saved in results/")


if __name__ == "__main__":
    main()
