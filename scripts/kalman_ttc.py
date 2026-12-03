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

        # Reject BSMs when position innovation exceeds 20 meters.
        # 4 degrees of freedom, approximately 99% confidence
        # Reject BSMs based on position residual or statistical inconsistency.
        suspicious = (
            position_residual > BSM_RESIDUAL_THRESHOLD
            or nis > nis_threshold
        )

        if not suspicious:
            K = self.P @ H.T @ np.linalg.inv(S)

            self.x = predicted_state + K @ innovation

            I = np.eye(4)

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


def run_experiment(name, verify_capacity_k, attack_rate):
    sumo_binary = "sumo"
    config = str(MAPS / "config.sumocfg")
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
    message_logs = []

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

        if len(veh_ids) > 0:
            ego_id = veh_ids[0]
            ego = get_ego_state(ego_id)

        # Select existing senders to spoof.
        # Do not attack during the first step; trackers need an initial observation.
        sender_ids = [
            vid for vid in veh_ids
            if ego is not None
            and vid != ego_id
            and vid in trackers
        ]

        attack_count = min(attack_rate, len(sender_ids))

        if step == 0 or not sender_ids:
            attacked_ids = set()
        else:
            start_index = (step * attack_count) % len(sender_ids)

            attacked_ids = {
                sender_ids[(start_index + i) % len(sender_ids)]
                for i in range(attack_count)
            }

        # Process each sender's BSM.
        for vid in veh_ids:
            if vid == ego_id:
                continue

            pos = traci.vehicle.getPosition(vid)
            speed = traci.vehicle.getSpeed(vid)
            heading_deg = traci.vehicle.getAngle(vid)
            angle = math.radians(heading_deg)
            sender_road = traci.vehicle.getRoadID(vid)
            sender_lane = traci.vehicle.getLaneIndex(vid)

            vx = speed * math.sin(angle)
            vy = speed * math.cos(angle)

            # Copy actual state into reported BSM values.
            reported_x = pos[0]
            reported_y = pos[1]
            reported_vx = vx
            reported_vy = vy

            # Initialize tracker using the actual vehicle state.
            # First observation cannot be evaluated yet.
            if vid not in trackers:
                trackers[vid] = SimpleKalmanTracker(
                    pos[0],
                    pos[1],
                    vx,
                    vy,
                    dt=STEP_LENGTH
                )
                
                continue

            bsm_messages = [{
                "sender": vid,
                "timestamp": now,
                "x": reported_x,
                "y": reported_y,
                "vx": reported_vx,
                "vy": reported_vy,
                "fake": False
            }]

            # Apply simulated forgery.
            if vid in attacked_ids:
                bsm_messages.append({
                    "sender": vid,
                    "timestamp": now,
                    "x": reported_x + 30.0,
                    "y": reported_y + 25.0,
                    "vx": reported_vx + 8.0,
                    "vy": reported_vy - 6.0,
                    "fake": True,
                    "message_type": "forged"
                })

            # Evaluate the reported BSM using the Kalman tracker.
            for bsm in bsm_messages:
                is_forged = bsm["fake"]

                result = trackers[vid].update(
                    bsm["x"],
                    bsm["y"],
                    bsm["vx"],
                    bsm["vy"]
                )

                nis = result["nis"]
                residual = result["position_residual"]
                detected = result["suspicious"]

                # Update classification counters.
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

                # Record individual BSM evaluation.
                """
                message_logs.append({
                    "time": now,
                    "sender": vid,
                    "fake": is_forged,
                    "classification": "not_evaluated",
                    "nis": nis,
                    "residual": residual,
                    "detected": detected,
                    "ttc": ttc,
                    "distance": distance,
                    "closing_speed": closing_speed,
                    "cpa_distance": cpa_distance,
                    "critical": critical,
                    "criticality": criticality,
                    "classification": classification
                })
                """

                # Reject suspicious BSMs before queue insertion.
                if detected:
                    arrivals_this_step += 1
                    total_arrivals += 1
                    continue

                # Calculate pure Kalman verification priority.
                # -------------------------------------------------
                # CALCULATE TTC
                # -------------------------------------------------

            # Use the Kalman-filtered sender state.
                filtered_state = result["state"]

                ttc_result = calculate_ttc(
                    sender_x=filtered_state[0],
                    sender_y=filtered_state[1],
                    sender_vx=filtered_state[2],
                    sender_vy=filtered_state[3],
                    ego_x=ego["x"],
                    ego_y=ego["y"],
                    ego_vx=ego["vx"],
                    ego_vy=ego["vy"]
                )

                ttc = ttc_result["ttc"]
                distance = ttc_result["distance"]
                closing_speed = ttc_result["closing_speed"]
                cpa_distance = ttc_result["cpa_distance"]

                # -------------------------------------------------
                # CALCULATE TTC-BASED CRITICALITY
                # -------------------------------------------------

                # Calculate heading alignment
                heading_alignment = calculate_heading_alignment(
                    sender_heading=heading_deg,
                    ego_heading=ego["heading"]
                )

                # Calculate lane relevance
                lane_relevance = calculate_lane_relevance(
                    sender_road=sender_road,
                    sender_lane=sender_lane,
                    ego_road=ego["road_id"],
                    ego_lane=ego["lane_index"]
                )

                # Calculate composite criticality
                critical, criticality = compute_ttc_criticality(
                    distance=distance,
                    ttc=ttc,
                    closing_speed=closing_speed,
                    heading_alignment=heading_alignment,
                    lane_relevance=lane_relevance
                )

                # Update the most recently recorded BSM entry.
                """
                message_logs[-1].update({
                    "ttc": ttc,
                    "distance": distance,
                    "closing_speed": closing_speed,
                    "cpa_distance": cpa_distance,
                    "critical": critical,
                    "criticality": criticality,
                    "heading_alignment": heading_alignment,
                    "lane_relevance": lane_relevance,
                })
                """

                # -------------------------------------------------
                # CREATE BSM MESSAGE
                # -------------------------------------------------

                msg = {
                    "arrival_time": now,
                    "sender": vid,
                    "critical": critical,
                    "fake": is_forged,

                    # Kalman metrics
                    "residual": residual,
                    "nis": nis,

                    # TTC metrics
                    "ttc": ttc,
                    "distance": distance,
                    "closing_speed": closing_speed,
                    "cpa_distance": cpa_distance,

                    # Criticality
                    "criticality": criticality,

                    "detected": detected
                }


                # Negative score makes the highest criticality
                # the first message removed from the min-heap.

                heapq.heappush(
                    priority_queue,
                    (
                        0 if critical else 1,
                        -criticality,
                        counter,
                        msg
                    )
                )

                counter += 1
                arrivals_this_step += 1
                total_arrivals += 1

                if critical:
                    critical_arrivals_this_step += 1
                    total_critical_arrivals += 1

            

        # -------------------------------------------------
        # Queue processing happens ONCE per simulation step.
        # It must remain outside the vehicle-processing loop.
        # -------------------------------------------------

        verified_this_step = 0
        expired_this_step = 0
        critical_missed_this_step = 0
        delays = []

        # Remove expired messages.
        valid_queue = []

        while priority_queue:
            priority_class, negative_criticality, cnt, msg = heapq.heappop(priority_queue)
            age = now - msg["arrival_time"]

            if age > DEADLINE:
                total_expired += 1
                expired_this_step += 1

                if msg["critical"]:
                    total_critical_missed += 1
                    critical_missed_this_step += 1

            else:
                heapq.heappush(
                    valid_queue,
                    (priority_class, negative_criticality, cnt, msg)
                )

        priority_queue = valid_queue

        # Verify up to K messages per simulation step.
        while priority_queue and verified_this_step < verify_capacity_k:
            priority_class, negative_criticality, cnt, msg = heapq.heappop(priority_queue)

            delay = now - msg["arrival_time"]

            verified_this_step += 1
            total_verified += 1
            delays.append(delay)

        mean_delay = (
            sum(delays) / len(delays)
            if delays else 0
        )
        # Record one row per simulation step.
        logs.append({
            "time": now,
            "arrivals": arrivals_this_step,
            "verified": verified_this_step,
            "expired": expired_this_step,
            "queue_length": len(priority_queue),
            "n_greater_than_k": int(
                arrivals_this_step > verify_capacity_k
            ),
            "critical_arrivals": critical_arrivals_this_step,
            "critical_missed": critical_missed_this_step,
            "forged_detected": forged_detected_this_step,
            "false_alarms": false_alarms_this_step,
            "mean_delay": mean_delay,
            "mean_criticality": (
                sum(-item[1] for item in priority_queue)
                / len(priority_queue)
                if priority_queue else 0.0
            )
        })
        step += 1
    traci.close()

    # Save simulation-step results.
    df = pd.DataFrame(logs)
    out_file = RESULTS / f"{name}_kalman_ttc.csv"
    df.to_csv(out_file, index=False)

    # Save individual BSM results.
    # message_df = pd.DataFrame(message_logs)
    # message_file = RESULTS / f"{name}kalman_ttc_messages.csv"
    # message_df.to_csv(message_file, index=False)

    critical_miss_rate = (
        total_critical_missed / total_critical_arrivals
        if total_critical_arrivals > 0
        else 0
    )

    summary = {
        "experiment": f"{name}_kalman",
        "verify_capacity_k": verify_capacity_k,
        "attack_rate": attack_rate,
        "total_arrivals": total_arrivals,
        "total_verified": total_verified,
        "total_expired": total_expired,
        "total_critical_arrivals": total_critical_arrivals,
        "total_critical_missed": total_critical_missed,
        "critical_miss_rate_percent": critical_miss_rate * 100,
        #"mean_queue_length": df["queue_length"].mean(),
        #"max_queue_length": df["queue_length"].max(),
        #"percent_steps_N_greater_K": df["n_greater_than_k"].mean() * 100,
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
        "false_negatives": false_negatives
    }

    return summary


def main():
    experiments = [
        {
            "name": "01_dense_ecdsa_like",
            "verify_capacity_k": 10,
            "attack_rate": 0,
        },
        {
            "name": "02_dense_pqc_like",
            "verify_capacity_k": 2,
            "attack_rate": 0,
        },
        {
            "name": "03_gridlock_attack_pqc_like",
            "verify_capacity_k": 2,
            "attack_rate": 50,
        },
        {
            "name": "04_severe_gridlock_attack_pqc_like",
            "verify_capacity_k": 2,
            "attack_rate": 150,
        },
    ]

    summaries = []

    for exp in experiments:
        print(f"Running Kalman Policy Experiment: {exp['name']}...")
        summary = run_experiment(
            name=exp["name"],
            verify_capacity_k=exp["verify_capacity_k"],
            attack_rate=exp["attack_rate"],
        )
        summaries.append(summary)
        print(summary)

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(RESULTS / "kalman_ttc_summary.csv", index=False)

    print("\nKalman experiments finished. Results saved in results/")


if __name__ == "__main__":
    main()
