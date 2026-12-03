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

        ego_id = veh_ids[0]

        arrivals_this_step = 0
        forged_detected_this_step = 0
        false_alarms_this_step = 0
        critical_arrivals_this_step = 0

        # Select existing senders to spoof.
        # Do not attack during the first step; trackers need an initial observation.
        sender_ids = [
            vid for vid in veh_ids
            if vid != ego_id and vid in trackers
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
        
        # Process each sender's BSM.
        for vid in veh_ids:
            if vid == ego_id:
                ego_pos = traci.vehicle.getPosition(ego_id)
                ego_speed = traci.vehicle.getSpeed(ego_id)
                ego_state = (ego_pos[0], ego_pos[1], ego_speed)
                continue

            # Get the actual vehicle state from SUMO.
            pos = traci.vehicle.getPosition(vid)
            speed = traci.vehicle.getSpeed(vid)
            angle = math.radians(traci.vehicle.getAngle(vid))
            sender_state = (pos[0], pos[1], speed)

            actual_x = pos[0]
            actual_y = pos[1]
            actual_vx = speed * math.sin(angle)
            actual_vy = speed * math.cos(angle)
            
            critical = is_critical(ego_state, sender_state)

            if critical:
                critical_arrivals_this_step+=1
                total_critical_arrivals+=1

            # Initialize the sender's Kalman tracker.
            # The first observation is legitimate and establishes the baseline.
            if vid not in trackers:
                trackers[vid] = SimpleKalmanTracker(
                    actual_x,
                    actual_y,
                    actual_vx,
                    actual_vy,
                    dt=STEP_LENGTH
                )

                message_logs.append({
                    "time": now,
                    "sender": vid,
                    "fake": False,
                    "critical": critical,
                    "classification": "not_evaluated",
                    "nis": None,
                    "residual": None,
                    "detected": None
                })

                continue

            # Start with the legitimate BSM.
            bsm_messages = [{
                "sender": vid,
                "timestamp": now,
                "x": actual_x,
                "y": actual_y,
                "vx": actual_vx,
                "vy": actual_vy,
                "fake": False,
                "message_type": "legitimate"
            }]

            # Add an additional forged BSM without replacing the legitimate one.
            if vid in attacked_ids:
                bsm_messages.append({
                    "sender": vid,
                    "timestamp": now,
                    "x": actual_x + 30.0,
                    "y": actual_y + 25.0,
                    "vx": actual_vx + 8.0,
                    "vy": actual_vy - 6.0,
                    "fake": True,
                    "message_type": "forged"
                })

            # Evaluate each BSM independently.
            # Legitimate message is processed before the forged message.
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

                # Update detection counters.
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

                # Log every individual BSM.
                message_logs.append({
                    "time": now,
                    "sender": vid,
                    "fake": is_forged,
                    "critical": critical,
                    "message_type": bsm["message_type"],
                    "classification": classification,
                    "nis": nis,
                    "residual": residual,
                    "detected": detected
                })

                # Reject suspicious messages before queue insertion.
                if detected:
                    arrivals_this_step += 1
                    total_arrivals += 1
                    continue

                # Calculate verification priority.
                """
                critical, priority_score = compute_kalman_priority(
                    residual,
                    nis
                )
                """

                msg = {
                    "arrival_time": now,
                    "sender": vid,
                    "fake": is_forged,
                    "critical": critical,
                    "message_type": bsm["message_type"],
                    "residual": residual,
                    "nis": nis,
                    "detected": detected
                }

                heapq.heappush(
                    priority_queue,
                    (counter, msg)
                )

                counter += 1
                arrivals_this_step += 1
                total_arrivals += 1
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
            cnt, msg = heapq.heappop(priority_queue)
            age = now - msg["arrival_time"]

            if age > DEADLINE:
                total_expired += 1
                expired_this_step += 1

                if msg["critical"]:
                    total_critical_missed+=1
                    critical_missed_this_step+=1
            else:
                heapq.heappush(
                    valid_queue,
                    (cnt, msg)
                )

        priority_queue = valid_queue

        # Verify up to K messages per simulation step.
        while priority_queue and verified_this_step < verify_capacity_k:
            cnt, msg = heapq.heappop(priority_queue)

            delay = now - msg["arrival_time"]

            verified_this_step += 1
            total_verified += 1
            delays.append(delay)

        mean_delay = (
            sum(delays) / len(delays)
            if delays else 0
        )

        # Record simulation-step metrics.
        logs.append({
            "time": now,
            "vehicles": len(veh_ids),
            "arrivals": arrivals_this_step,
            "verify_capacity_k": verify_capacity_k,
            "attack_rate": attack_rate,
            "verified": verified_this_step,
            "critical_arrivals": critical_arrivals_this_step,
            "critical_missed": critical_missed_this_step,
            "expired": expired_this_step,
            "queue_length": len(priority_queue),
            "mean_delay": mean_delay,
            "n_greater_than_k": arrivals_this_step > verify_capacity_k,
            "forged_bsms_detected": forged_detected_this_step,
            "false_alarms": false_alarms_this_step
        })
        step += 1

    traci.close()

    # Save simulation-step results.
    df = pd.DataFrame(logs)
    out_file = RESULTS / f"{name}_kalman.csv"
    df.to_csv(out_file, index=False)

    # Save individual BSM results.
    message_df = pd.DataFrame(message_logs)
    message_file = RESULTS / f"{name}_messages.csv"
    message_df.to_csv(message_file, index=False)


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
    summary_df.to_csv(RESULTS / "kalman_summary.csv", index=False)

    print("\nKalman experiments finished. Results saved in results/")


if __name__ == "__main__":
    main()
