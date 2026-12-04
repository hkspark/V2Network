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


STEP_LENGTH = 0.1
DEADLINE = 0.15
SIM_END = 300.0
BSM_RESIDUAL_THRESHOLD = 20.0
# TTC and criticality configuration
COLLISION_DISTANCE_M = 2.5
TTC_HORIZON = 3.0
MAX_CRITICALITY_RANGE = 15.0
CRITICALITY_THRESHOLD = 0.70
MAX_CLOSING_SPEED_MPS = 30.0
TTC_DISCREPANCY_THRESHOLD = 1.0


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

        self.x = np.array([
            initial_x,
            initial_y,
            initial_vx,
            initial_vy
        ], dtype=float)

        self.P = np.diag([4.0, 4.0, 9.0, 9.0])

        # Measurement noise covariance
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

    
    def evaluate(self, meas_x, meas_y, meas_vx, meas_vy):
        """
        Evaluate a BSM against the already-predicted state.
        Does not perform another prediction or update the track.
        """

        z = np.array([
            meas_x,
            meas_y,
            meas_vx,
            meas_vy
        ], dtype=float)

        H = np.eye(4)

        innovation = z - (H @ self.x)

        S = H @ self.P @ H.T + self.R

        nis = float(
            innovation.T @ np.linalg.solve(S, innovation)
        )

        position_residual = float(
            np.linalg.norm(innovation[:2])
        )

        nis_threshold = 13.2767

        residual_flag = (
            position_residual > BSM_RESIDUAL_THRESHOLD
        )

        nis_flag = nis > nis_threshold

        suspicious = residual_flag or nis_flag

        return {
            "nis": nis,
            "nis_threshold": nis_threshold,
            "position_residual": position_residual,
            "residual_flag": residual_flag,
            "nis_flag": nis_flag,
            "suspicious": suspicious,
            "innovation": innovation,
            "S": S,
            "H": H,
            "state": self.x.copy()
        }


    def correct(self, result):
        """
        Apply one accepted BSM measurement to the predicted state.
        Call this at most once per sender per simulation step.
        """

        if result["suspicious"]:
            return self.x.copy()

        H = result["H"]
        innovation = result["innovation"]
        S = result["S"]

        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ innovation

        I = np.eye(4)

        self.P = (
            (I - K @ H) @ self.P @ (I - K @ H).T
            + K @ self.R @ K.T
        )

        return self.x.copy()

    
def calculate_heading_alignment(sender_heading, ego_heading):

    angle_difference = abs(sender_heading - ego_heading) % 360

    if angle_difference > 180:
        angle_difference = 360 - angle_difference

    alignment = max(
        0.0,
        math.cos(math.radians(angle_difference))
    )

    return alignment

def calculate_lane_relevance(
    sender_road,
    sender_lane,
    ego_road,
    ego_lane
):

    # Same lane on the same road
    if sender_road == ego_road and sender_lane == ego_lane:
        return 1.0

    # Adjacent lanes on the same road
    if (
        sender_road == ego_road
        and abs(sender_lane - ego_lane) == 1
    ):
        return 0.5

    # Different road or non-adjacent lane
    return 0.0

def compute_ttc_criticality(
    distance,
    ttc,
    closing_speed,
    heading_alignment,
    lane_relevance
):

    # Binary criticality conditions
    is_critical = (
        distance < MAX_CRITICALITY_RANGE
        or ttc < TTC_HORIZON
    )

    # TTC urgency
    if math.isfinite(ttc):
        ttc_score = max(
            0.0,
            min(1.0, 1.0 - (ttc / TTC_HORIZON))
        )
    else:
        ttc_score = 0.0

    # Distance
    distance_score = max(
        0.0,
        min(1.0, 1.0 - (distance / MAX_CRITICALITY_RANGE))
    )

    # Closing speed
    closing_score = max(
        0.0,
        min(1.0, closing_speed / MAX_CLOSING_SPEED_MPS)
    )

    # Composite criticality score
    criticality = (
        0.35 * ttc_score
        + 0.25 * distance_score
        + 0.15 * closing_score
        + 0.15 * heading_alignment
        + 0.10 * lane_relevance
    )

    return is_critical, criticality

def calculate_ttc(
    sender_x,
    sender_y,
    sender_vx,
    sender_vy,
    ego_x,
    ego_y,
    ego_vx,
    ego_vy
):
    """
    Calculate time to collision using relative motion.

    TTC is finite only when the projected closest approach
    is within COLLISION_DISTANCE_M.

    Returns:
        ttc
        distance
        closing_speed
        closest_approach_distance
    """

    rx = sender_x - ego_x
    ry = sender_y - ego_y

    rvx = sender_vx - ego_vx
    rvy = sender_vy - ego_vy

    distance = math.hypot(rx, ry)

    relative_speed_squared = (
        rvx ** 2 + rvy ** 2
    )

    if relative_speed_squared < 1e-9:

        return {
            "ttc": float("inf"),
            "distance": distance,
            "closing_speed": 0.0,
            "cpa_distance": distance
        }

    dot_product = rx * rvx + ry * rvy

    # Positive closing speed means vehicles are approaching.
    closing_speed = -dot_product / max(distance, 1e-9)

    # Time of closest point of approach.
    t_cpa = -dot_product / relative_speed_squared

    if t_cpa <= 0:

        return {
            "ttc": float("inf"),
            "distance": distance,
            "closing_speed": closing_speed,
            "cpa_distance": distance
        }

    cpa_x = rx + rvx * t_cpa
    cpa_y = ry + rvy * t_cpa

    cpa_distance = math.hypot(cpa_x, cpa_y)

    # Only classify as a collision trajectory if the
    # projected separation is within the collision distance.
    if cpa_distance <= COLLISION_DISTANCE_M:
        ttc = t_cpa
    else:
        ttc = float("inf")

    return {
        "ttc": ttc,
        "distance": distance,
        "closing_speed": closing_speed,
        "cpa_distance": cpa_distance
    }


# ---------------------------------------------------------
# TTC CONSISTENCY CHECK
# ---------------------------------------------------------

def compare_ttc(predicted_ttc, reported_ttc):
    """
    Compare TTC based on the Kalman-predicted trajectory
    against TTC based on the received BSM.

    A large discrepancy is a plausibility warning.

    TTC itself is not treated as proof of forgery.
    """

    predicted_finite = math.isfinite(predicted_ttc)
    reported_finite = math.isfinite(reported_ttc)

    if predicted_finite != reported_finite:
        return float("inf"), True

    if not predicted_finite:
        return 0.0, False

    discrepancy = abs(
        predicted_ttc - reported_ttc
    )

    suspicious = (
        discrepancy > TTC_DISCREPANCY_THRESHOLD
    )

    return discrepancy, suspicious


# ---------------------------------------------------------
# CRITICALITY SCORE
# ---------------------------------------------------------

def get_ego_state(ego_id):

    position = traci.vehicle.getPosition(ego_id)

    speed = traci.vehicle.getSpeed(ego_id)

    heading_deg = traci.vehicle.getAngle(ego_id)

    angle = math.radians(heading_deg)

    vx = speed * math.sin(angle)
    vy = speed * math.cos(angle)

    return {
        "x": position[0],
        "y": position[1],
        "vx": vx,
        "vy": vy,
        "heading": heading_deg,
        "road_id": traci.vehicle.getRoadID(ego_id),
        "lane_index": traci.vehicle.getLaneIndex(ego_id)
    }


def run_experiment(name, verify_capacity_k, attack_id="none",
                   attack_params=None, seed=0, config_path=None):
    sumo_binary = "sumo"
    config = str(config_path) if config_path else str(MAPS / "config.sumocfg")

    # NEW: attacker + per-run metric collector
    attacker = make_attacker(attack_id, dt=STEP_LENGTH, seed=seed,
                             **(attack_params or {}))
    metrics = RunMetrics(name=name, config="Kalman-TTC",
                         verify_capacity_k=verify_capacity_k,
                         attack_id=attack_id, attack_params=attack_params,
                         seed=seed)

    traci.start([sumo_binary, "-c", config, "--step-length", str(STEP_LENGTH),
                 "--no-warnings", "true"])

    priority_queue = []
    trackers = {}
    logs = []

    total_verified = 0
    total_expired = 0
    total_critical_arrivals = 0
    total_critical_missed = 0
    total_arrivals = 0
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

        arrivals_this_step = 0
        critical_arrivals_this_step = 0
        forged_detected_this_step = 0
        false_alarms_this_step = 0

        ego = None
        ego_id = None
        if len(veh_ids) > 0:
            # Select the stable receiver: the vehicle whose id starts with "ego"
            # (matches the OMNeT++ egoSumoId convention). Fall back to the first
            # vehicle only if the scenario defines no ego.
            ego_id = next((v for v in veh_ids if v.startswith("ego")), veh_ids[0])
            ego = get_ego_state(ego_id)

        # Build sender observations = genuine vehicles + forged ghosts.
        # Ghosts are independent senders with their own Kalman track (so A1/A2
        # can pass the gate); the old attacked_ids hijack is removed.
        senders = []
        if ego is not None:
            for vid in veh_ids:
                if vid == ego_id:
                    continue
                pos = traci.vehicle.getPosition(vid)
                speed = traci.vehicle.getSpeed(vid)
                heading_deg = traci.vehicle.getAngle(vid)
                angle = math.radians(heading_deg)
                senders.append({
                    "sender": vid, "x": pos[0], "y": pos[1],
                    "vx": speed * math.sin(angle), "vy": speed * math.cos(angle),
                    "heading": heading_deg,
                    "road": traci.vehicle.getRoadID(vid),
                    "lane": traci.vehicle.getLaneIndex(vid),
                    "fake": False, "attack_id": None,
                })
            for fb in attacker.step(now, step, ego):
                g = ghost_sender_state(fb, ego)
                senders.append({
                    "sender": g["sender"], "x": g["x"], "y": g["y"],
                    "vx": g["vx"], "vy": g["vy"], "heading": g["heading"],
                    "road": g["road"], "lane": g["lane"],
                    "fake": True, "attack_id": g["attack_id"],
                })

        for s in senders:
            vid = s["sender"]
            reported_x, reported_y = s["x"], s["y"]
            reported_vx, reported_vy = s["vx"], s["vy"]
            heading_deg = s["heading"]
            sender_road, sender_lane = s["road"], s["lane"]
            is_forged = s["fake"]

            # ground-truth critical label (metrics only; pipeline never reads it)
            if is_forged:
                gt_critical = False
            else:
                _, gt_critical = true_ttc_critical(
                    reported_x, reported_y, reported_vx, reported_vy, ego)

            # First observation initializes the track from the reported state.
            if vid not in trackers:
                trackers[vid] = SimpleKalmanTracker(
                    reported_x, reported_y, reported_vx, reported_vy, dt=STEP_LENGTH)
                continue

            tracker = trackers[vid]
            tracker.predict()
            result = tracker.evaluate(reported_x, reported_y, reported_vx, reported_vy)

            nis = result["nis"]
            residual = result["position_residual"]
            detected = result["suspicious"]

            # Classification counters (unchanged semantics).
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

            # Reject suspicious BSMs at the Kalman gate (stage 2).
            if detected:
                metrics.add(time_s=now, sender=vid, fake=is_forged,
                            attack_id=s["attack_id"], true_critical=gt_critical,
                            outcome="discarded", discard_stage="kalman_gate",
                            immediate_class=False, classification=classification,
                            nis=nis, residual=residual, detected=True)
                arrivals_this_step += 1
                total_arrivals += 1
                continue

            # Accept: update the filter once.
            tracker.correct(result)

            # TTC from the evaluate-time state (same value the prototype used).
            filtered_state = result["state"]
            ttc_result = calculate_ttc(
                sender_x=filtered_state[0], sender_y=filtered_state[1],
                sender_vx=filtered_state[2], sender_vy=filtered_state[3],
                ego_x=ego["x"], ego_y=ego["y"],
                ego_vx=ego["vx"], ego_vy=ego["vy"])

            ttc = ttc_result["ttc"]
            distance = ttc_result["distance"]
            closing_speed = ttc_result["closing_speed"]
            cpa_distance = ttc_result["cpa_distance"]

            heading_alignment = calculate_heading_alignment(
                sender_heading=heading_deg, ego_heading=ego["heading"])
            lane_relevance = calculate_lane_relevance(
                sender_road=sender_road, sender_lane=sender_lane,
                ego_road=ego["road_id"], ego_lane=ego["lane_index"])

            critical, criticality = compute_ttc_criticality(
                distance=distance, ttc=ttc, closing_speed=closing_speed,
                heading_alignment=heading_alignment, lane_relevance=lane_relevance)

            msg = {
                "arrival_time": now,
                "sender": vid,
                "critical": critical,
                "fake": is_forged,
                "residual": residual,
                "nis": nis,
                "ttc": ttc,
                "distance": distance,
                "closing_speed": closing_speed,
                "cpa_distance": cpa_distance,
                "criticality": criticality,
                "detected": detected,
            }
            # metric record — entered the queue; immediate class if C >= tau_h (critical)
            rec = metrics.add(time_s=now, sender=vid, fake=is_forged,
                              attack_id=s["attack_id"], true_critical=gt_critical,
                              outcome="queued", discard_stage=None,
                              immediate_class=bool(critical),
                              classification=classification, nis=nis,
                              residual=residual, detected=False,
                              ttc=ttc, distance=distance, criticality=criticality)
            msg["_rec"] = rec

            heapq.heappush(priority_queue,
                           (0 if critical else 1, -criticality, counter, msg))

            counter += 1
            arrivals_this_step += 1
            total_arrivals += 1

            if critical and not is_forged:
                critical_arrivals_this_step += 1
                total_critical_arrivals += 1

        # -------------------------------------------------
        # Queue processing — once per simulation step.
        # -------------------------------------------------
        verified_this_step = 0
        expired_this_step = 0
        critical_missed_this_step = 0
        delays = []

        valid_queue = []
        while priority_queue:
            priority_class, negative_criticality, cnt, msg = heapq.heappop(priority_queue)
            age = now - msg["arrival_time"]
            if age > DEADLINE:
                total_expired += 1
                expired_this_step += 1
                metrics.mark_expired(msg["_rec"])
                if msg["critical"]:
                    total_critical_missed += 1
                    critical_missed_this_step += 1
            else:
                heapq.heappush(valid_queue,
                               (priority_class, negative_criticality, cnt, msg))
        priority_queue = valid_queue

        while priority_queue and verified_this_step < verify_capacity_k:
            priority_class, negative_criticality, cnt, msg = heapq.heappop(priority_queue)
            delay = now - msg["arrival_time"]
            verified_this_step += 1
            total_verified += 1
            delays.append(delay)
            metrics.mark_verified(msg["_rec"], delay)

        metrics.note_queue(len(priority_queue))

        mean_delay = (sum(delays) / len(delays) if delays else 0)

        logs.append({
            "time": now,
            "arrivals": arrivals_this_step,
            "verified": verified_this_step,
            "expired": expired_this_step,
            "queue_length": len(priority_queue),
            "n_greater_than_k": int(arrivals_this_step > verify_capacity_k),
            "critical_arrivals": critical_arrivals_this_step,
            "critical_missed": critical_missed_this_step,
            "forged_detected": forged_detected_this_step,
            "false_alarms": false_alarms_this_step,
            "mean_delay": mean_delay,
            "mean_criticality": (
                sum(-item[1] for item in priority_queue) / len(priority_queue)
                if priority_queue else 0.0),
        })
        step += 1

    traci.close()

    df = pd.DataFrame(logs)
    out_file = RESULTS / f"{name}_kalman_ttc.csv"
    df.to_csv(out_file, index=False)

    # NEW: Table 2 metrics + messages.csv + runs.csv row
    run_row = metrics.finalize(RESULTS)
    append_runs_csv(RESULTS, [run_row])

    critical_miss_rate = (
        total_critical_missed / total_critical_arrivals
        if total_critical_arrivals > 0 else 0)

    summary = {
        "experiment": f"{name}_kalman_ttc",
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
            if total_forged_bsms > 0 else 0),
        "false_alarms": total_false_alarms,
        "total_legitimate_bsms": total_legitimate_bsms,
        "false_alarm_rate_percent": (
            total_false_alarms / total_legitimate_bsms * 100
            if total_legitimate_bsms > 0 else 0),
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
    parser = argparse.ArgumentParser(description="Kalman + TTC verification policy")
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
        experiments = [{"name": args.name or f"kalmanttc_{args.attack}",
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
                name=run_id, verify_capacity_k=exp["verify_capacity_k"],
                attack_id=exp["attack_id"], attack_params=exp["attack_params"],
                seed=args.seed + run)
            summaries.append(summary)
            print(summary)

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(RESULTS / "kalman_ttc_summary.csv", index=False)
    print("\nKalman experiments finished. Results saved in results/")


if __name__ == "__main__":
    main()
