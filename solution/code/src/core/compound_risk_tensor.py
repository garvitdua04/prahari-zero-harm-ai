"""
Compound Risk Tensor (CRT) - Novel core contribution of PRAHARI.

Most industrial safety systems model risk as a vector of independent sensor
readings. The Vizag 2025 incident showed why that fails: each individual gas
sensor stayed below its threshold, but the *joint* state across many sensors,
combined with active permits and an overdue inspection, was lethal.

The Compound Risk Tensor encodes plant state as a 4-mode tensor

    T  in  R^{Z x H x A x t}

where
    Z  = number of plant zones
    H  = number of hazard channels (CO, CH4, H2S, O2-deficiency, pressure,
         temperature, ignition-source proximity)
    A  = number of activity contexts (HotWork, ConfinedSpace, Maintenance,
         ShiftHandover, RoutineOps)
    t  = time slices (e.g. 5-minute windows)

This 4-way structure lets us extract *latent compound risk modes* via
non-negative tensor decomposition: each mode is a hazard "fingerprint"
that may emerge from interactions invisible at the single-sensor level.

We use a CP (CANDECOMP/PARAFAC) decomposition implemented with
multiplicative updates so the code is portable and dependency-light.
"""

from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .data_simulator import (
    EXPOSURE_LIMITS, PLANT_ZONES, ZONE_HAZARDS,
)


HAZARD_CHANNELS = ["CO", "CH4", "H2S", "O2_def", "Pressure", "Temperature", "Ignition"]
ACTIVITY_CONTEXTS = [
    "HotWork", "ConfinedSpace", "Maintenance", "ShiftHandover", "RoutineOps",
]


@dc.dataclass
class CRTConfig:
    window_minutes: int = 30
    smoothing_alpha: float = 0.3  # EMA smoothing for hazard signals
    eps: float = 1e-6


def _normalise_hazard(sensor: str, value: float) -> float:
    """Convert raw sensor value to a 0..1 hazard channel score.

    A score of 1.0 means the reading is at or beyond the regulatory threshold;
    lower values indicate fractional exposure. We deliberately use a smooth
    fractional scale (not a binary threshold) because compound risk emerges
    long before any single sensor crosses its limit.
    """
    if sensor == "CO":
        return float(np.clip(value / EXPOSURE_LIMITS["CO"], 0, 2))
    if sensor == "CH4":
        return float(np.clip(value / EXPOSURE_LIMITS["CH4"], 0, 2))
    if sensor == "H2S":
        return float(np.clip(value / EXPOSURE_LIMITS["H2S"], 0, 2))
    if sensor == "O2":
        # Oxygen deficiency severity: 0 at >=20.9%, 1 at <=19.5%, 2 below.
        return float(np.clip((20.9 - value) / (20.9 - EXPOSURE_LIMITS["O2_low"]), 0, 2))
    if sensor == "Pressure":
        # Score relative to 2.5 bar nominal; soft alarm above 2.8.
        return float(np.clip((value - 2.5) / 0.5, 0, 2))
    if sensor == "Temperature":
        # Approximate normalisation; precise thresholds depend on equipment class.
        return float(np.clip((value - 90) / 30, 0, 2))
    return 0.0


def build_crt(bundle: dict, cfg: Optional[CRTConfig] = None) -> Tuple[np.ndarray, dict]:
    """Build the Compound Risk Tensor from a simulator bundle.

    Returns
    -------
    T : np.ndarray of shape (Z, H, A, t)
    meta : dict with axis labels and timestamps
    """
    cfg = cfg or CRTConfig()
    sensors = bundle["sensors"]
    permits = bundle["permits"]
    shifts = bundle["shifts"]
    maint = bundle["maintenance"]

    zones = PLANT_ZONES
    t_index = pd.date_range(
        sensors["timestamp"].min(),
        sensors["timestamp"].max(),
        freq=f"{cfg.window_minutes}min",
    )

    Z, H, A, T = len(zones), len(HAZARD_CHANNELS), len(ACTIVITY_CONTEXTS), len(t_index)
    tensor = np.zeros((Z, H, A, T), dtype=np.float32)

    # ---- Hazard channels from sensors ----
    sensor_to_channel = {
        "CO": "CO", "CH4": "CH4", "H2S": "H2S",
        "O2": "O2_def", "Pressure": "Pressure", "Temperature": "Temperature",
    }
    sensors = sensors.copy()
    sensors["hazard_score"] = sensors.apply(
        lambda r: _normalise_hazard(r["sensor"], r["value"]), axis=1)
    sensors["channel"] = sensors["sensor"].map(sensor_to_channel)
    sensors["t_bin"] = pd.cut(
        sensors["timestamp"], bins=list(t_index) + [t_index[-1] + pd.Timedelta(minutes=cfg.window_minutes)],
        labels=False, include_lowest=True,
    )
    agg = (sensors.dropna(subset=["channel", "t_bin"])
                  .groupby(["zone", "channel", "t_bin"])
                  ["hazard_score"].max()
                  .reset_index())

    for _, r in agg.iterrows():
        if r["zone"] not in zones or r["channel"] not in HAZARD_CHANNELS:
            continue
        zi, hi, ti = zones.index(r["zone"]), HAZARD_CHANNELS.index(r["channel"]), int(r["t_bin"])
        # Default activity context = RoutineOps; permit-aware context will
        # add to the HotWork / Maintenance slices below.
        ai = ACTIVITY_CONTEXTS.index("RoutineOps")
        tensor[zi, hi, ai, ti] = float(r["hazard_score"])

    # ---- Activity contexts: permits ----
    for _, p in permits.iterrows():
        if p["zone"] not in zones:
            continue
        zi = zones.index(p["zone"])
        # Map permit type to activity channel.
        act_map = {
            "HotWork": "HotWork",
            "ConfinedSpace": "ConfinedSpace",
            "Electrical": "Maintenance",
            "WorkingAtHeight": "Maintenance",
            "GeneralMaintenance": "Maintenance",
        }
        ai_name = act_map.get(p["type"])
        if ai_name is None:
            continue
        ai = ACTIVITY_CONTEXTS.index(ai_name)
        active_mask = (t_index >= p["issued_at"]) & (t_index <= p["expires_at"])
        # When an activity is active, the hazard channels co-located in the
        # zone "amplify" via this activity slice. We seed it with a mild base
        # score so the tensor reflects context, not just sensor signals.
        for ti in np.where(active_mask)[0]:
            for hi, _ in enumerate(HAZARD_CHANNELS):
                if tensor[zi, hi, ACTIVITY_CONTEXTS.index("RoutineOps"), ti] > 0:
                    tensor[zi, hi, ai, ti] = max(
                        tensor[zi, hi, ai, ti],
                        0.6 * tensor[zi, hi, ACTIVITY_CONTEXTS.index("RoutineOps"), ti],
                    )
            # Hot work introduces an ignition channel.
            if ai_name == "HotWork":
                tensor[zi, HAZARD_CHANNELS.index("Ignition"), ai, ti] = 1.0

    # ---- Shift handovers as a context channel ----
    sh_ai = ACTIVITY_CONTEXTS.index("ShiftHandover")
    for _, s in shifts.iterrows():
        # Plus/minus 30 min around handover - the literature consistently
        # flags this window as a communication-gap risk hotspot.
        mask = (t_index >= s["handover_at"] - pd.Timedelta(minutes=30)) & (
            t_index <= s["handover_at"] + pd.Timedelta(minutes=30))
        for zi in range(Z):
            for hi in range(H):
                if tensor[zi, hi, ACTIVITY_CONTEXTS.index("RoutineOps"), :].max() > 0:
                    tensor[zi, hi, sh_ai, mask] = np.maximum(
                        tensor[zi, hi, sh_ai, mask],
                        0.4 * tensor[zi, hi, ACTIVITY_CONTEXTS.index("RoutineOps"), mask],
                    )

    # ---- Maintenance status from CMMS ----
    overdue = maint[maint["status"] == "overdue"]
    mi = ACTIVITY_CONTEXTS.index("Maintenance")
    for _, m in overdue.iterrows():
        if m["zone"] not in zones:
            continue
        zi = zones.index(m["zone"])
        # An overdue inspection elevates the zone-level baseline across all
        # hazards (latent risk - the system "knows" something is being missed).
        tensor[zi, :, mi, :] = np.maximum(
            tensor[zi, :, mi, :], 0.3)

    # Smooth in time (EMA).
    for zi in range(Z):
        for hi in range(H):
            for ai in range(A):
                series = tensor[zi, hi, ai, :].copy()
                for ti in range(1, T):
                    series[ti] = (cfg.smoothing_alpha * series[ti]
                                  + (1 - cfg.smoothing_alpha) * series[ti - 1])
                tensor[zi, hi, ai, :] = series

    meta = {
        "zones": zones, "hazards": HAZARD_CHANNELS,
        "activities": ACTIVITY_CONTEXTS, "timestamps": t_index,
        "config": cfg,
    }
    return tensor, meta


# ============================================================
#  Non-negative CP (CANDECOMP/PARAFAC) decomposition.
#  Yields R rank-1 components - each a "compound risk mode".
# ============================================================

def _khatri_rao(matrices: List[np.ndarray]) -> np.ndarray:
    """Khatri-Rao product across an ordered list of matrices."""
    out = matrices[0]
    for M in matrices[1:]:
        out = np.einsum("ir,jr->ijr", out, M).reshape(-1, out.shape[1])
    return out


def _unfold(T: np.ndarray, mode: int) -> np.ndarray:
    """Mode-n unfolding of a tensor."""
    return np.moveaxis(T, mode, 0).reshape(T.shape[mode], -1)


def _power_iter_rank1(T: np.ndarray, n_iter: int = 30, seed: int = 0
                      ) -> Tuple[List[np.ndarray], float]:
    """Power iteration for the dominant rank-1 non-negative component."""
    rng = np.random.default_rng(seed)
    shape = T.shape
    # Random non-negative init.
    vecs = [rng.uniform(0.1, 1.0, s) for s in shape]
    for _ in range(n_iter):
        for m in range(len(shape)):
            # Contract T with all vecs except mode m to update vecs[m].
            ein = "ijkl,"
            args = [T]
            letters = ['i', 'j', 'k', 'l']
            target_letter = letters[m]
            sub_letters = [letters[i] for i in range(len(shape)) if i != m]
            einstr = "".join(letters) + "," + ",".join(sub_letters) + "->" + target_letter
            new = np.einsum(einstr, T,
                            *[vecs[i] for i in range(len(shape)) if i != m])
            new = np.clip(new, 0, None)
            n = np.linalg.norm(new) + 1e-12
            vecs[m] = new / n
    # Recover the component magnitude.
    sigma = float(np.einsum("ijkl," + ",".join(['i', 'j', 'k', 'l']) + "->",
                            T, *vecs))
    sigma = max(0.0, sigma)
    # Scale first vector to absorb sigma; the others stay unit.
    vecs[0] = vecs[0] * sigma
    return [v.reshape(-1, 1) for v in vecs], sigma


def cp_nonneg(T: np.ndarray, rank: int = 4, n_iter: int = 50,
              seed: int = 0) -> Tuple[List[np.ndarray], np.ndarray]:
    """Non-negative CP decomposition via successive rank-1 power iteration
    with residual deflation.

    Each rank-1 is found via power iteration on a residual tensor. This
    is robust to mode-collapse, which is the failure mode of vanilla
    multiplicative updates on our typically-sparse compound risk tensors.
    """
    shape = T.shape
    residual = T.astype(np.float64).copy()
    rank1_components: List[List[np.ndarray]] = []
    errors = []
    for r in range(rank):
        clipped = np.clip(residual, 0, None)
        if clipped.max() < 1e-6:
            # Fill remaining slots with zeros so caller gets stable shape.
            zero_factor = [np.zeros((s, 1)) for s in shape]
            rank1_components.append(zero_factor)
            continue
        f1, sigma = _power_iter_rank1(clipped, n_iter=n_iter, seed=seed + r * 7)
        if sigma < 1e-6:
            zero_factor = [np.zeros((s, 1)) for s in shape]
            rank1_components.append(zero_factor)
            continue
        comp = _reconstruct(f1, shape)
        residual = residual - comp
        rank1_components.append(f1)
        errors.append(float(np.linalg.norm(np.clip(residual, 0, None))))
    factors = [np.concatenate([rank1_components[r][m]
                               for r in range(len(rank1_components))],
                              axis=1) for m in range(len(shape))]
    return factors, np.array(errors)


def _reconstruct(factors: List[np.ndarray], shape: Tuple[int, ...]) -> np.ndarray:
    rank = factors[0].shape[1]
    result = np.zeros(shape)
    for r in range(rank):
        outer = factors[0][:, r]
        for m in range(1, len(factors)):
            outer = np.multiply.outer(outer, factors[m][:, r])
        result += outer
    return result


def compound_risk_score(tensor: np.ndarray, meta: dict,
                        factors: Optional[List[np.ndarray]] = None,
                        rank: int = 4) -> np.ndarray:
    """Aggregate zone-time compound risk score.

    score[z, t] = sum over hazards and activities of
                  ( T[z, h, a, t]  *  interaction_kernel(h, a) )

    interaction_kernel encodes domain knowledge of "dangerous pairs", e.g.
    Ignition x CH4 is far worse than Ignition alone.
    """
    Z, H, A, T = tensor.shape

    # Domain-informed interaction kernel between hazards and activities.
    K = np.ones((H, A), dtype=np.float32)
    HC, AC = meta["hazards"], meta["activities"]
    def boost(h, a, val):
        K[HC.index(h), AC.index(a)] = val
    boost("Ignition", "HotWork", 3.0)
    boost("CH4", "HotWork", 2.5)
    boost("H2S", "HotWork", 2.0)
    boost("CO", "HotWork", 1.8)
    boost("O2_def", "ConfinedSpace", 3.0)
    boost("CO", "ConfinedSpace", 2.5)
    boost("CH4", "ConfinedSpace", 2.0)
    boost("Pressure", "Maintenance", 1.5)
    boost("Temperature", "Maintenance", 1.4)
    # Shift handovers amplify everything by 1.3x - communication gap multiplier.
    for h in HC:
        K[HC.index(h), AC.index("ShiftHandover")] = 1.3
    K_4d = K[None, :, :, None]  # broadcast to (Z, H, A, T)

    weighted = tensor * K_4d
    score = weighted.sum(axis=(1, 2))  # collapse hazards & activities
    return score  # shape (Z, T)


def mode_signatures(factors: List[np.ndarray], meta: dict) -> List[Dict]:
    """Human-readable summary of each compound risk mode."""
    zones_F, hazards_F, acts_F, time_F = factors
    rank = zones_F.shape[1]
    sigs = []
    for r in range(rank):
        top_zones = np.argsort(zones_F[:, r])[::-1][:3]
        top_hazards = np.argsort(hazards_F[:, r])[::-1][:3]
        top_acts = np.argsort(acts_F[:, r])[::-1][:3]
        peak_t = int(np.argmax(time_F[:, r]))
        sigs.append({
            "mode": r,
            "top_zones": [meta["zones"][i] for i in top_zones],
            "top_hazards": [meta["hazards"][i] for i in top_hazards],
            "top_activities": [meta["activities"][i] for i in top_acts],
            "peak_time": meta["timestamps"][peak_t],
            "strength": float((zones_F[:, r].max() * hazards_F[:, r].max()
                               * acts_F[:, r].max() * time_F[:, r].max())),
        })
    return sigs
