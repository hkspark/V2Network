"""
scripts/attack_support.py
=========================
Shared support for running the attack generator (attacks.py) through any of the
four verification policies (FCFS, TTC-only, Kalman-only, Kalman-TTC) and for
measuring the Table 2 metrics from the draft paper WITHOUT changing each policy's
core logic.

Two things live here so the four policy scripts stay small and consistent:

  1. ghost_sender_state(fb, ego)
     Turns one forged-BSM dict from attacks.py into the (x, y, vx, vy, speed,
     heading, road, lane) a policy script needs for a sender. The ghost claims
     the ego's road/lane, i.e. the attacker's best case for looking relevant.

  2. RunMetrics
     A per-run collector. Each policy feeds it one record per received BSM (with
     a hidden ground-truth label the pipeline never reads), updates the record's
     outcome when the message is verified or expires, and at the end gets back
     all nine Table 2 metrics plus a messages.csv and a runs.csv row.

Ground truth (paper, "Ground Truth"): a genuine BSM is labeled critical from its
TRUE state (for a genuine vehicle the reported state IS the true state); a forged
BSM is never truly critical, whatever it claims. The ground-truth label is used
only for the metrics, never by the pipeline's own decisions.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import pandas as pd
import numpy as np


# Canonical ground-truth criticality thresholds (match kalman_ttc's TTC geometry
# and MAX_CRITICALITY_RANGE / TTC_HORIZON so every configuration is scored by the
# SAME definition of "truly critical").
GT_TTC_HORIZON = 3.0
GT_DISTANCE_M = 15.0
GT_COLLISION_DISTANCE_M = 2.5


# ---------------------------------------------------------------------------
# ghost -> sender fields
# ---------------------------------------------------------------------------
def ghost_sender_state(fb, ego):
    """Map a forged-BSM dict (from attacks.make_attacker(...).step()) to the
    fields a policy script needs. `ego` is the dict from get_ego_state (or any
    dict with x, y, vx, vy, and optionally road_id / lane_index)."""
    vx = fb["reported_vx"]
    vy = fb["reported_vy"]
    speed = math.hypot(vx, vy)
    # SUMO heading: degrees clockwise from north, with vx = speed*sin(h), vy = speed*cos(h)
    heading = math.degrees(math.atan2(vx, vy)) % 360.0
    return {
        "sender": fb["sender"],
        "x": fb["reported_x"],
        "y": fb["reported_y"],
        "vx": vx,
        "vy": vy,
        "speed": speed,
        "heading": heading,
        "road": ego.get("road_id"),     # ghost claims the ego's lane: attacker best case
        "lane": ego.get("lane_index"),
        "fake": True,
        "attack_id": fb["attack_id"],
    }


# ---------------------------------------------------------------------------
# ground-truth label
# ---------------------------------------------------------------------------
def true_ttc_critical(sx, sy, svx, svy, ego):
    """Ground-truth (TTC, critical) for a sender's TRUE state vs the ego, using
    the collision-aware TTC geometry. For a genuine vehicle the reported state
    equals the true state, so pass the reported state. For a forged ghost there
    is no true vehicle, so the caller uses critical=False regardless."""
    rx, ry = sx - ego["x"], sy - ego["y"]
    rvx, rvy = svx - ego["vx"], svy - ego["vy"]
    distance = math.hypot(rx, ry)
    rel2 = rvx * rvx + rvy * rvy
    ttc = float("inf")
    if rel2 >= 1e-9:
        dot = rx * rvx + ry * rvy
        t_cpa = -dot / rel2
        if t_cpa > 0:
            cpa = math.hypot(rx + rvx * t_cpa, ry + rvy * t_cpa)
            if cpa <= GT_COLLISION_DISTANCE_M:
                ttc = t_cpa
    critical = (distance < GT_DISTANCE_M) or (ttc < GT_TTC_HORIZON)
    return ttc, critical


def _pct(num, den):
    return (100.0 * num / den) if den else 0.0


# ---------------------------------------------------------------------------
# per-run metric collector
# ---------------------------------------------------------------------------
class RunMetrics:
    """Collects one record per received BSM and computes the Table 2 metrics.

    A policy script:
      * calls add(...) once per BSM it processes, passing the hidden ground-truth
        label and, if the BSM was discarded by a filter stage, that stage;
      * keeps the returned record on the queued message and later sets its
        outcome via mark_verified(rec, delay) or mark_expired(rec);
      * calls note_queue(len) once per step;
      * calls finalize(results_dir) to write messages.csv and get the metric dict.
    """

    def __init__(self, name, config, verify_capacity_k,
                 attack_id, attack_params, seed, param_register=None):
        self.name = name
        self.config = config
        self.verify_capacity_k = verify_capacity_k
        self.attack_id = attack_id
        self.attack_params = dict(attack_params or {})
        self.seed = seed
        self.param_register = dict(param_register or {})
        self.records = []
        self.max_queue_length = 0

    # ---- recording -------------------------------------------------------
    def add(self, *, time_s, sender, fake, attack_id, true_critical,
            outcome, discard_stage=None, immediate_class=False,
            delay=None, **extra):
        """Record one received BSM. `outcome` is the initial outcome:
        "discarded" for a message dropped by a filter stage (set discard_stage),
        or "queued" for a message that entered the verification queue (its final
        outcome is set later via mark_verified / mark_expired)."""
        rec = {
            "time": time_s,
            "sender": sender,
            "fake": bool(fake),
            "attack_id": attack_id,
            "true_critical": bool(true_critical),
            "immediate_class": bool(immediate_class),
            "discard_stage": discard_stage,
            "outcome": outcome,
            "delay": delay,
        }
        rec.update(extra)
        self.records.append(rec)
        return rec

    @staticmethod
    def mark_verified(rec, delay):
        rec["outcome"] = "verified"
        rec["delay"] = delay

    @staticmethod
    def mark_expired(rec):
        rec["outcome"] = "expired"

    def note_queue(self, qlen):
        if qlen > self.max_queue_length:
            self.max_queue_length = qlen

    # ---- metric computation ---------------------------------------------
    def compute(self):
        recs = self.records
        genuine = [r for r in recs if not r["fake"]]
        forged = [r for r in recs if r["fake"]]
        gt_crit = [r for r in genuine if r["true_critical"]]
        verified = [r for r in recs if r["outcome"] == "verified"]
        expired = [r for r in recs if r["outcome"] == "expired"]
        delays = [r["delay"] for r in verified if r.get("delay") is not None]

        # 6. forged filtering by stage
        forged_discarded = [r for r in forged if r.get("discard_stage")]
        by_stage = {}
        for r in forged_discarded:
            by_stage[r["discard_stage"]] = by_stage.get(r["discard_stage"], 0) + 1

        m = {
            # 1. critical-message miss rate (ground truth): truly critical genuine
            #    BSMs not verified before their deadline
            "m1_critical_miss_rate_pct": _pct(
                sum(1 for r in gt_crit if r["outcome"] != "verified"), len(gt_crit)),
            "genuine_critical_bsms": len(gt_crit),
            # 2. expired-message ratio
            "m2_expired_ratio_pct": _pct(len(expired), len(recs)),
            # 3. verification delay
            "m3_delay_mean_s": float(np.mean(delays)) if delays else 0.0,
            "m3_delay_p95_s": float(np.percentile(delays, 95)) if delays else 0.0,
            # 4. maximum queue length
            "m4_max_queue_length": self.max_queue_length,
            # 5. attacker share of verifier
            "m5_attacker_verifier_share_pct": _pct(
                sum(1 for r in verified if r["fake"]), len(verified)),
            # 6. forged-message filtering rate (+ per-stage breakdown)
            "m6_forged_filtering_rate_pct": _pct(len(forged_discarded), len(forged)),
            "m6_forged_filtered_by_stage": by_stage,
            # 7. false-critical rate: forged BSMs reaching the immediate-verification class
            "m7_false_critical_rate_pct": _pct(
                sum(1 for r in forged if r.get("immediate_class")), len(forged)),
            # 8. false-discard rate: genuine critical BSMs discarded by filter stages
            "m8_false_discard_rate_pct": _pct(
                sum(1 for r in gt_crit if r.get("discard_stage")), len(gt_crit)),
            # bookkeeping
            "total_bsms": len(recs),
            "genuine_bsms": len(genuine),
            "forged_bsms": len(forged),
            "total_verified": len(verified),
            "total_expired": len(expired),
        }
        return m

    # ---- output ----------------------------------------------------------
    def finalize(self, results_dir, write_messages=True):
        results_dir = Path(results_dir)
        if write_messages and self.records:
            msg_df = pd.DataFrame(self.records)
            msg_df.to_csv(results_dir / f"{self.name}_messages.csv", index=False)

        metrics = self.compute()
        run_row = {
            "run": self.name,
            "config": self.config,
            "verify_capacity_k": self.verify_capacity_k,
            "attack_id": self.attack_id,
            "attack_params": str(self.attack_params),
            "seed": self.seed,
        }
        run_row.update({f"param_{k}": v for k, v in self.param_register.items()})
        run_row.update(metrics)
        # per-stage dict -> flat columns so it survives CSV
        for stage, n in metrics["m6_forged_filtered_by_stage"].items():
            run_row[f"m6_filtered_{stage}"] = n
        run_row.pop("m6_forged_filtered_by_stage", None)
        return run_row


def append_runs_csv(results_dir, run_rows, filename="runs.csv"):
    """Append one or more run rows to results/runs.csv (create if missing)."""
    results_dir = Path(results_dir)
    path = results_dir / filename
    new_df = pd.DataFrame(run_rows)
    if path.exists():
        old = pd.read_csv(path)
        new_df = pd.concat([old, new_df], ignore_index=True)
    new_df.to_csv(path, index=False)
    return path
