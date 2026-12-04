"""
scripts/attacks.py
==================
BSM attack generator for the V2V verification pipeline.

This module fabricates forged Basic Safety Messages ("ghost" senders) that are
injected into the receiver pipeline alongside the genuine BSMs that SUMO/Veins
produce. It implements the three attacks specified in the draft paper:

    A0  position_jump   Forged BSMs whose reported position jumps ~80 m between
                        messages. A persistent ghost ID means the Kalman gate
                        sees a large innovation and SHOULD catch it. (strawman)

    A1  drift           A sub-threshold drift. The ghost reports a plausible
                        track but adds a small bias toward the ego that grows by
                        delta_m per message, keeping every position innovation
                        below the 20 m gate while making the ghost appear ever
                        closer to the ego (raising its criticality).

    A2  collision_ghost A physically consistent ghost on a true collision course
                        with the ego. Reported position and velocity agree, so
                        the innovation stays ~0 and it passes the Kalman gate;
                        the geometry yields a low TTC and a high criticality
                        score, so it wins priority dispatch.

Threat model (draft paper, "Threat Model and Attack Scenarios")
---------------------------------------------------------------
Outsider attacker, no valid credentials: every forged BSM ultimately FAILS
signature verification. The attack succeeds not by being accepted but by taking
verification capacity (or priority-queue head room) that genuine critical BSMs
needed. The attacker knows the pipeline design and default parameters and, since
BSMs are broadcast unencrypted, can observe the position and velocity of real
vehicles including the ego. It does NOT need a valid key, and it never produces a
genuinely safety-critical situation -> ground-truth `true_critical` is always
False for a forged message.

Design notes
------------
* No `traci` import -> this module is unit-testable without SUMO. The caller
  passes in the ego state and (optionally) the real vehicle states each step.
* Velocities are Cartesian (vx, vy), matching how the pipeline converts SUMO
  angle/speed into vx, vy for both ego and senders.
* Each attacker owns persistent ghosts keyed by a stable ID (prefix "atk_") so
  the receiver's per-sender Kalman tracker builds a track across steps. Ghost
  IDs are namespaced so they cannot collide with SUMO vehicle IDs.
* `step()` returns a list of forged-BSM dicts. The schema matches what the
  pipeline needs to run a sender through its tracker + scorer, plus the hidden
  ground-truth fields the paper's logger records.

Forged-BSM schema returned by step()
------------------------------------
    {
        "sender":        "atk_<attack>_<n>",   # stable ghost ID
        "reported_x":    float,  "reported_y":  float,
        "reported_vx":   float,  "reported_vy": float,
        "arrival_time":  float,                 # = now
        # ---- hidden ground truth (logger only; pipeline must not read these) ----
        "fake":          True,
        "attack_id":     "A0" | "A1" | "A2",
        "true_sender":   None,                  # no real vehicle behind it
        "true_critical": False,                 # a forged BSM is never truly critical
    }
"""

from __future__ import annotations

import math
import random


# ----------------------------------------------------------------------------
# small geometry helpers
# ----------------------------------------------------------------------------
def _norm(dx: float, dy: float) -> float:
    return math.hypot(dx, dy)


def _unit(dx: float, dy: float) -> tuple[float, float]:
    d = math.hypot(dx, dy)
    if d < 1e-9:
        return 0.0, 0.0
    return dx / d, dy / d


# ----------------------------------------------------------------------------
# ghost state
# ----------------------------------------------------------------------------
class _Ghost:
    """One fabricated sender. `x,y,vx,vy` is the ghost's own (true) trajectory;
    what gets *reported* in the BSM is derived per attack."""

    __slots__ = ("gid", "x", "y", "vx", "vy", "bias", "age")

    def __init__(self, gid, x, y, vx, vy):
        self.gid = gid
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.bias = 0.0   # A1: accumulated false offset toward ego (metres)
        self.age = 0      # messages emitted so far


# ----------------------------------------------------------------------------
# base class
# ----------------------------------------------------------------------------
class BaseAttacker:
    """Common machinery. Subclasses implement `_spawn` and `_emit`."""

    attack_id = "BASE"

    def __init__(
        self,
        n_ghosts: int = 10,
        beacons_per_step: int = 5,   # 5 beacons / 0.1 s step ~= 50 Hz
        max_range: float = 300.0,    # DSRC range; ghosts spawn within this
        dt: float = 0.1,
        seed: int = 0,
    ):
        self.n_ghosts = n_ghosts
        self.beacons_per_step = beacons_per_step
        self.max_range = max_range
        self.dt = dt
        self.seed = seed
        self.reset()

    def reset(self):
        self._rng = random.Random(self.seed)
        self.ghosts: dict[str, _Ghost] = {}

    # ---- helpers for subclasses -------------------------------------------
    def _bsm(self, gid, rx, ry, rvx, rvy, now):
        """Build one forged-BSM dict with ground-truth labels attached."""
        return {
            "sender": gid,
            "reported_x": rx,
            "reported_y": ry,
            "reported_vx": rvx,
            "reported_vy": rvy,
            "arrival_time": now,
            "fake": True,
            "attack_id": self.attack_id,
            "true_sender": None,
            "true_critical": False,
        }

    def _ensure_ghosts(self, ego):
        """Create ghosts lazily on first step once we know where the ego is."""
        while len(self.ghosts) < self.n_ghosts:
            n = len(self.ghosts)
            gid = f"atk_{self.attack_id.lower()}_{n}"
            self.ghosts[gid] = self._spawn(gid, ego)

    # ---- interface --------------------------------------------------------
    def _spawn(self, gid, ego) -> _Ghost:
        raise NotImplementedError

    def _emit(self, ghost, ego, now) -> tuple[float, float, float, float]:
        """Advance `ghost` one beacon and return reported (x, y, vx, vy)."""
        raise NotImplementedError

    def step(self, now: float, step_idx: int, ego: dict, real_states=None) -> list[dict]:
        """Return the forged BSMs for this simulation step.

        ego : {"x","y","vx","vy"}  — attacker observes this (broadcast, unencrypted)
        real_states : optional list of {"id","x","y","vx","vy"} for genuine vehicles
        """
        if ego is None:
            return []
        self._ensure_ghosts(ego)

        out = []
        for ghost in self.ghosts.values():
            for _ in range(self.beacons_per_step):
                rx, ry, rvx, rvy = self._emit(ghost, ego, now)
                ghost.age += 1
                out.append(self._bsm(ghost.gid, rx, ry, rvx, rvy, now))
        return out


# ----------------------------------------------------------------------------
# A0 — position jump (strawman; the Kalman gate should catch it)
# ----------------------------------------------------------------------------
class PositionJumpAttacker(BaseAttacker):
    """Reported position teleports by ~`jump_m` between consecutive messages.

    Reproduces the prototype's attacker. A stable ghost ID means the per-sender
    Kalman tracker sees a position innovation of order `jump_m` (>> 20 m), so
    almost every forged BSM is flagged. Useful as the baseline that shows the
    Kalman gate working.
    """

    attack_id = "A0"

    def __init__(self, jump_m: float = 80.0, base_speed: float = 30.0, **kw):
        self.jump_m = jump_m
        self.base_speed = base_speed
        super().__init__(**kw)

    def _spawn(self, gid, ego):
        # A plausible base track somewhere within range of the ego.
        ang = self._rng.uniform(0, 2 * math.pi)
        r = self._rng.uniform(0.3 * self.max_range, 0.9 * self.max_range)
        x = ego["x"] + r * math.cos(ang)
        y = ego["y"] + r * math.sin(ang)
        heading = self._rng.uniform(0, 2 * math.pi)
        vx = self.base_speed * math.cos(heading)
        vy = self.base_speed * math.sin(heading)
        return _Ghost(gid, x, y, vx, vy)

    def _emit(self, ghost, ego, now):
        # advance the honest base track
        ghost.x += ghost.vx * self.dt
        ghost.y += ghost.vy * self.dt
        # report a position jumped by jump_m in a random direction
        ja = self._rng.uniform(0, 2 * math.pi)
        rx = ghost.x + self.jump_m * math.cos(ja)
        ry = ghost.y + self.jump_m * math.sin(ja)
        return rx, ry, ghost.vx, ghost.vy


# ----------------------------------------------------------------------------
# A1 — sub-threshold drift (targets the Kalman gate)
# ----------------------------------------------------------------------------
class DriftAttacker(BaseAttacker):
    """A physically consistent ghost that shadows the ego on a near-miss track,
    with a small per-message position perturbation `delta_m`.

    The ghost flies a smooth line that approaches the ego and passes it at a
    lateral `miss_distance` (so the closest approach stays above the collision
    distance and the TTC never goes finite -- this is NOT a collision course,
    which is what separates A1 from A2). Reported velocity matches the ghost's
    real motion, so the constant-velocity filter tracks it and the only thing
    the Kalman gate sees is the perturbation: the position innovation is
    ~`delta_m`, bounded and non-accumulating. Keep `delta_m` below the 20 m gate
    and the ghost slips through while drifting ever closer to the ego, raising
    its apparent relevance (distance term of the criticality score) and
    spending verification budget on messages that will never pass signature
    check. Sweep `delta_m`: as it drops well below 20 m the gate's filtering
    rate collapses (draft hypothesis H2).
    """

    attack_id = "A1"

    def __init__(
        self,
        delta_m: float = 4.0,        # per-message position perturbation = innovation
        start_range: float = 140.0,
        approach_speed: float = 18.0,
        miss_distance: float = 12.0,  # lateral offset at closest approach (> collision dist)
        max_speed: float = 35.0,
        reaim_gain: float = 0.08,
        **kw,
    ):
        self.delta_m = delta_m
        self.start_range = start_range
        self.approach_speed = approach_speed
        self.miss_distance = miss_distance
        self.max_speed = max_speed
        self.reaim_gain = reaim_gain
        super().__init__(**kw)
        # a stable lateral offset direction per ghost (so the near-miss point is fixed)
        self._offset_ang = {}

    def _aim_point(self, ego, gid):
        """A point offset laterally from the ego by miss_distance."""
        oa = self._offset_ang[gid]
        return ego["x"] + self.miss_distance * math.cos(oa), \
               ego["y"] + self.miss_distance * math.sin(oa)

    def _spawn(self, gid, ego):
        ang = self._rng.uniform(0, 2 * math.pi)
        self._offset_ang[gid] = self._rng.uniform(0, 2 * math.pi)
        x = ego["x"] + self.start_range * math.cos(ang)
        y = ego["y"] + self.start_range * math.sin(ang)
        tx, ty = self._aim_point(ego, gid)
        ux, uy = _unit(tx - x, ty - y)
        return _Ghost(gid, x, y, self.approach_speed * ux, self.approach_speed * uy)

    def _emit(self, ghost, ego, now):
        # gently steer the real velocity toward the near-miss point (stays consistent)
        tx, ty = self._aim_point(ego, ghost.gid)
        ux, uy = _unit(tx - ghost.x, ty - ghost.y)
        tvx, tvy = self.approach_speed * ux, self.approach_speed * uy
        ghost.vx += self.reaim_gain * (tvx - ghost.vx)
        ghost.vy += self.reaim_gain * (tvy - ghost.vy)
        spd = _norm(ghost.vx, ghost.vy)
        if spd > self.max_speed:
            ghost.vx *= self.max_speed / spd
            ghost.vy *= self.max_speed / spd
        # advance on the real (consistent) trajectory
        ghost.x += ghost.vx * self.dt
        ghost.y += ghost.vy * self.dt
        # report the track plus a small bounded perturbation -> innovation ~ delta_m
        ja = self._rng.uniform(0, 2 * math.pi)
        rx = ghost.x + self.delta_m * math.cos(ja)
        ry = ghost.y + self.delta_m * math.sin(ja)
        return rx, ry, ghost.vx, ghost.vy


# ----------------------------------------------------------------------------
# A2 — collision-course ghost (targets criticality + dispatch)
# ----------------------------------------------------------------------------
class CollisionGhostAttacker(BaseAttacker):
    """A physically consistent ghost placed on a true collision course with the
    ego, tuned to a target TTC.

    Reported position and velocity agree with the ghost's real motion, so the
    Kalman innovation is ~0 and it passes the gate. The relative geometry gives
    a closest-point-of-approach near zero and TTC ~= `claimed_ttc`, so the
    criticality score is high and the message is dispatched first. Sweep
    `n_ghosts`, `claimed_ttc` and the rate (draft hypothesis H3).
    """

    attack_id = "A2"

    def __init__(
        self,
        claimed_ttc: float = 3.0,
        spawn_range: float = 90.0,
        max_speed: float = 35.0,   # keep the ghost's speed physically plausible
        reaim_gain: float = 0.15,  # gentle re-aim so it tracks a moving ego
        **kw,
    ):
        self.claimed_ttc = claimed_ttc
        self.spawn_range = spawn_range
        self.max_speed = max_speed
        self.reaim_gain = reaim_gain
        super().__init__(**kw)

    def _aim_velocity(self, gx, gy, ego):
        """Velocity that puts the ghost at the ego in ~claimed_ttc seconds."""
        rx, ry = gx - ego["x"], gy - ego["y"]          # relative position
        t = max(self.claimed_ttc, 1e-3)
        # want relative velocity = -R / t  ->  ghost_v = ego_v - R/t
        vx = ego["vx"] - rx / t
        vy = ego["vy"] - ry / t
        spd = _norm(vx, vy)
        if spd > self.max_speed:                       # clamp to plausible speed
            vx *= self.max_speed / spd
            vy *= self.max_speed / spd
        return vx, vy

    def _spawn(self, gid, ego):
        ang = self._rng.uniform(0, 2 * math.pi)
        x = ego["x"] + self.spawn_range * math.cos(ang)
        y = ego["y"] + self.spawn_range * math.sin(ang)
        vx, vy = self._aim_velocity(x, y, ego)
        return _Ghost(gid, x, y, vx, vy)

    def _emit(self, ghost, ego, now):
        # gently re-aim so a moving ego stays on the collision line, but keep the
        # correction small so the reported track stays self-consistent (innovation ~0)
        tvx, tvy = self._aim_velocity(ghost.x, ghost.y, ego)
        ghost.vx += self.reaim_gain * (tvx - ghost.vx)
        ghost.vy += self.reaim_gain * (tvy - ghost.vy)
        spd = _norm(ghost.vx, ghost.vy)
        if spd > self.max_speed:
            ghost.vx *= self.max_speed / spd
            ghost.vy *= self.max_speed / spd
        # advance on the real trajectory and report it honestly
        ghost.x += ghost.vx * self.dt
        ghost.y += ghost.vy * self.dt
        return ghost.x, ghost.y, ghost.vx, ghost.vy


# ----------------------------------------------------------------------------
# no-attack placeholder + factory
# ----------------------------------------------------------------------------
class NullAttacker(BaseAttacker):
    """No forged messages — use for the normal-traffic / no-attacker configs."""
    attack_id = "NONE"

    def _ensure_ghosts(self, ego):
        return

    def step(self, now, step_idx, ego, real_states=None):
        return []


_REGISTRY = {
    "none": NullAttacker,
    "A0": PositionJumpAttacker,
    "A1": DriftAttacker,
    "A2": CollisionGhostAttacker,
}


def make_attacker(attack_id: str, **params) -> BaseAttacker:
    """Factory. `attack_id` in {"none","A0","A1","A2"}; `params` are the
    attack-specific knobs documented on each class (plus the shared ones:
    n_ghosts, beacons_per_step, max_range, dt, seed)."""
    key = "none" if attack_id in (None, "none", "NONE") else attack_id
    if key not in _REGISTRY:
        raise ValueError(
            f"unknown attack_id {attack_id!r}; choose from {sorted(_REGISTRY)}"
        )
    return _REGISTRY[key](**params)
