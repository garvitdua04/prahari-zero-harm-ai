"""
Plant data simulator for PRAHARI.

Generates realistic, time-correlated multi-source data for an Indian steel /
petrochemical plant:
  - IoT gas sensors (CO, CH4, H2S, O2)
  - SCADA process variables (temperature, pressure, valve states)
  - Permit-to-work events (hot work, confined space, electrical)
  - Maintenance work orders
  - Shift handover events
  - CCTV-derived worker counts per zone

The simulator can also inject a "Vizag-style" compound-failure scenario where
no single sensor crosses its threshold yet the joint state is highly dangerous.
"""

from __future__ import annotations

import dataclasses as dc
from typing import Optional

import numpy as np
import pandas as pd


# Plant zones - inspired by a coke-oven battery / steel plant layout.
PLANT_ZONES = [
    "CokeOven_Battery_A",
    "CokeOven_Battery_B",
    "GasHolder_Yard",
    "BlastFurnace_1",
    "BlastFurnace_2",
    "SinterPlant",
    "BoilerHouse",
    "LPG_Storage",
    "Control_Room",
    "Maintenance_Bay",
]

# (x, y) plant coordinates in metres for geospatial overlay.
ZONE_COORDS = {
    "CokeOven_Battery_A": (120, 320),
    "CokeOven_Battery_B": (180, 320),
    "GasHolder_Yard": (240, 360),
    "BlastFurnace_1": (380, 240),
    "BlastFurnace_2": (440, 240),
    "SinterPlant": (320, 120),
    "BoilerHouse": (200, 180),
    "LPG_Storage": (60, 200),
    "Control_Room": (300, 280),
    "Maintenance_Bay": (100, 100),
}

# Hazard class per zone informs which gases are physically possible.
ZONE_HAZARDS = {
    "CokeOven_Battery_A": ["CO", "CH4", "H2S"],
    "CokeOven_Battery_B": ["CO", "CH4", "H2S"],
    "GasHolder_Yard": ["CO", "CH4"],
    "BlastFurnace_1": ["CO"],
    "BlastFurnace_2": ["CO"],
    "SinterPlant": ["CO"],
    "BoilerHouse": ["CO", "CH4"],
    "LPG_Storage": ["CH4"],
    "Control_Room": [],
    "Maintenance_Bay": [],
}

# Regulatory exposure limits (CPCB / OISD / NIOSH) in ppm or %.
EXPOSURE_LIMITS = {
    "CO": 50.0,       # ppm - 8 hr TWA
    "CH4": 5000.0,    # ppm - 10% of LEL
    "H2S": 10.0,      # ppm - 8 hr TWA
    "O2_low": 19.5,   # % - oxygen deficiency
    "O2_high": 23.5,  # % - oxygen enrichment
}


@dc.dataclass
class SimConfig:
    """Configuration for the plant simulator."""
    duration_hours: int = 72
    sample_minutes: int = 5
    seed: int = 42
    inject_compound_incident: bool = True
    incident_zone: str = "CokeOven_Battery_A"
    incident_start_hour: float = 48.0
    # Compound parameters: each individual sensor stays below threshold,
    # but several mildly elevated readings co-occur with a hot work permit
    # and a shift handover - the exact pattern that preceded Vizag 2025.
    incident_ramp_hours: float = 4.0


def _gas_baseline(zone: str, hazard: str, rng: np.random.Generator) -> float:
    """Background gas reading for a zone/hazard."""
    base = {
        "CO": 5.0, "CH4": 200.0, "H2S": 0.5,
    }.get(hazard, 0.0)
    if zone in ("Control_Room", "Maintenance_Bay"):
        base *= 0.1
    return float(base + rng.normal(0, base * 0.05))


def simulate_sensor_stream(cfg: SimConfig) -> pd.DataFrame:
    """Generate per-zone, per-hazard sensor readings.

    Returns long-format DataFrame: [timestamp, zone, sensor, value, unit].
    """
    rng = np.random.default_rng(cfg.seed)
    n_samples = int(cfg.duration_hours * 60 / cfg.sample_minutes)
    timestamps = pd.date_range(
        "2026-01-15 00:00:00", periods=n_samples,
        freq=f"{cfg.sample_minutes}min",
    )

    rows = []
    for zone in PLANT_ZONES:
        # Hazardous gases for this zone.
        for hazard in ZONE_HAZARDS[zone]:
            base = _gas_baseline(zone, hazard, rng)
            # Slow diurnal drift + AR(1) noise.
            drift = 0.15 * base * np.sin(2 * np.pi * np.arange(n_samples) / (24 * 60 / cfg.sample_minutes))
            noise = rng.normal(0, 0.08 * base, n_samples)
            ar = np.zeros(n_samples)
            for i in range(1, n_samples):
                ar[i] = 0.85 * ar[i - 1] + noise[i]
            values = np.clip(base + drift + ar, 0, None)
            for ts, v in zip(timestamps, values):
                rows.append({
                    "timestamp": ts, "zone": zone, "sensor": hazard,
                    "value": float(v), "unit": "ppm",
                })

        # O2 - always present.
        o2_base = 20.9
        o2 = o2_base + rng.normal(0, 0.05, n_samples)
        for ts, v in zip(timestamps, o2):
            rows.append({
                "timestamp": ts, "zone": zone, "sensor": "O2",
                "value": float(v), "unit": "%",
            })

        # Temperature - varies by zone type.
        t_base = {"CokeOven_Battery_A": 95, "CokeOven_Battery_B": 95,
                  "BlastFurnace_1": 110, "BlastFurnace_2": 110,
                  "BoilerHouse": 80, "LPG_Storage": 35,
                  "GasHolder_Yard": 40, "SinterPlant": 70,
                  "Control_Room": 22, "Maintenance_Bay": 28}.get(zone, 30)
        temp = t_base + rng.normal(0, 2, n_samples) + 3 * np.sin(
            2 * np.pi * np.arange(n_samples) / (24 * 60 / cfg.sample_minutes))
        for ts, v in zip(timestamps, temp):
            rows.append({
                "timestamp": ts, "zone": zone, "sensor": "Temperature",
                "value": float(v), "unit": "C",
            })

        # Pressure - in process zones.
        if zone not in ("Control_Room", "Maintenance_Bay"):
            p_base = 2.5
            press = p_base + rng.normal(0, 0.05, n_samples)
            for ts, v in zip(timestamps, press):
                rows.append({
                    "timestamp": ts, "zone": zone, "sensor": "Pressure",
                    "value": float(v), "unit": "bar",
                })

    df = pd.DataFrame(rows)

    # Inject compound-failure scenario.
    if cfg.inject_compound_incident:
        df = _inject_compound_incident(df, cfg)

    return df


def _inject_compound_incident(df: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """Inject a Vizag-style compound failure.

    Several sensors drift up *together* but each stays below its individual
    threshold. The dangerous condition emerges from the joint state, not from
    any single reading.
    """
    zone = cfg.incident_zone
    start = pd.Timestamp("2026-01-15 00:00:00") + pd.Timedelta(hours=cfg.incident_start_hour)
    ramp_minutes = cfg.incident_ramp_hours * 60

    mask_zone = df["zone"] == zone
    mask_time = (df["timestamp"] >= start) & (
        df["timestamp"] <= start + pd.Timedelta(hours=cfg.incident_ramp_hours))

    def ramp(t):
        dt_min = (t - start).total_seconds() / 60
        return max(0.0, min(1.0, dt_min / ramp_minutes))

    # CO: drift from baseline ~5ppm up to 38ppm (threshold = 50ppm).
    co_mask = mask_zone & mask_time & (df["sensor"] == "CO")
    df.loc[co_mask, "value"] = df.loc[co_mask].apply(
        lambda r: r["value"] + 33 * ramp(r["timestamp"]), axis=1)

    # CH4: drift up to 3800ppm (threshold = 5000).
    ch4_mask = mask_zone & mask_time & (df["sensor"] == "CH4")
    df.loc[ch4_mask, "value"] = df.loc[ch4_mask].apply(
        lambda r: r["value"] + 3600 * ramp(r["timestamp"]), axis=1)

    # H2S: rises to 7ppm (threshold = 10).
    h2s_mask = mask_zone & mask_time & (df["sensor"] == "H2S")
    df.loc[h2s_mask, "value"] = df.loc[h2s_mask].apply(
        lambda r: r["value"] + 6.5 * ramp(r["timestamp"]), axis=1)

    # O2: drops slightly - 20.9 to 20.0% (deficiency limit is 19.5).
    o2_mask = mask_zone & mask_time & (df["sensor"] == "O2")
    df.loc[o2_mask, "value"] = df.loc[o2_mask].apply(
        lambda r: r["value"] - 0.9 * ramp(r["timestamp"]), axis=1)

    # Pressure: subtle ~+12% drift - pressure relief building up.
    p_mask = mask_zone & mask_time & (df["sensor"] == "Pressure")
    df.loc[p_mask, "value"] = df.loc[p_mask].apply(
        lambda r: r["value"] + 0.30 * ramp(r["timestamp"]), axis=1)

    return df


def simulate_permits(cfg: SimConfig) -> pd.DataFrame:
    """Generate permit-to-work records.

    Crucially, the incident scenario has a hot-work permit issued
    in the same zone that develops gas accumulation - the exact compound
    condition that preceded Vizag 2025.
    """
    rng = np.random.default_rng(cfg.seed + 1)
    start_dt = pd.Timestamp("2026-01-15 00:00:00")
    rows = []
    permit_types = ["HotWork", "ConfinedSpace", "Electrical", "WorkingAtHeight", "GeneralMaintenance"]
    # 25 routine permits across the plant.
    for i in range(25):
        offset_h = rng.uniform(0, cfg.duration_hours)
        dur_h = rng.uniform(2, 6)
        rows.append({
            "permit_id": f"PTW-2026-{i:04d}",
            "type": rng.choice(permit_types),
            "zone": rng.choice(PLANT_ZONES),
            "issued_at": start_dt + pd.Timedelta(hours=offset_h),
            "expires_at": start_dt + pd.Timedelta(hours=offset_h + dur_h),
            "crew_size": int(rng.integers(2, 8)),
            "issued_by": f"Supervisor_{rng.integers(1, 10)}",
        })

    # Critical compound permit: hot-work in incident zone while gases drift up.
    if cfg.inject_compound_incident:
        rows.append({
            "permit_id": "PTW-2026-CRITICAL",
            "type": "HotWork",
            "zone": cfg.incident_zone,
            "issued_at": start_dt + pd.Timedelta(hours=cfg.incident_start_hour - 1.5),
            "expires_at": start_dt + pd.Timedelta(hours=cfg.incident_start_hour + 4.5),
            "crew_size": 6,
            "issued_by": "Supervisor_Night",
        })
        # Concurrent confined-space entry in same battery - compounds risk.
        rows.append({
            "permit_id": "PTW-2026-CRIT2",
            "type": "ConfinedSpace",
            "zone": cfg.incident_zone,
            "issued_at": start_dt + pd.Timedelta(hours=cfg.incident_start_hour),
            "expires_at": start_dt + pd.Timedelta(hours=cfg.incident_start_hour + 3),
            "crew_size": 2,
            "issued_by": "Supervisor_Night",
        })
    return pd.DataFrame(rows).sort_values("issued_at").reset_index(drop=True)


def simulate_shifts(cfg: SimConfig) -> pd.DataFrame:
    """Generate shift schedule (3-shift pattern) and handover events."""
    start_dt = pd.Timestamp("2026-01-15 00:00:00")
    shifts = []
    shift_names = ["A", "B", "C"]
    for d in range(int(cfg.duration_hours / 24) + 1):
        for i, name in enumerate(shift_names):
            t = start_dt + pd.Timedelta(days=d, hours=i * 8)
            shifts.append({
                "handover_at": t, "shift_in": name,
                "shift_out": shift_names[(i - 1) % 3],
                "supervisor": f"Supervisor_{name}_{d}",
            })
    return pd.DataFrame(shifts)


def simulate_maintenance(cfg: SimConfig) -> pd.DataFrame:
    """Maintenance work orders (CMMS export style)."""
    rng = np.random.default_rng(cfg.seed + 2)
    start_dt = pd.Timestamp("2026-01-15 00:00:00")
    rows = []
    statuses = ["scheduled", "in_progress", "completed", "overdue"]
    for i in range(40):
        zone = rng.choice(PLANT_ZONES)
        offset_h = rng.uniform(0, cfg.duration_hours)
        rows.append({
            "wo_id": f"WO-2026-{i:04d}",
            "zone": zone,
            "equipment_tag": f"EQ-{zone[:4].upper()}-{rng.integers(100, 999)}",
            "type": rng.choice(["preventive", "corrective", "inspection"]),
            "status": rng.choice(statuses, p=[0.4, 0.3, 0.2, 0.1]),
            "opened_at": start_dt + pd.Timedelta(hours=offset_h),
        })

    if cfg.inject_compound_incident:
        # Overdue gas-line inspection in incident zone - a recurring
        # contributor to compound risk.
        rows.append({
            "wo_id": "WO-2026-OVERDUE",
            "zone": cfg.incident_zone,
            "equipment_tag": "EQ-COKE-GAS-114",
            "type": "inspection",
            "status": "overdue",
            "opened_at": start_dt - pd.Timedelta(days=10),
        })
    return pd.DataFrame(rows).sort_values("opened_at").reset_index(drop=True)


def simulate_worker_locations(cfg: SimConfig) -> pd.DataFrame:
    """CCTV-derived per-zone worker counts (5-minute aggregation)."""
    rng = np.random.default_rng(cfg.seed + 3)
    n = int(cfg.duration_hours * 60 / cfg.sample_minutes)
    ts = pd.date_range("2026-01-15 00:00:00", periods=n,
                       freq=f"{cfg.sample_minutes}min")
    rows = []
    for zone in PLANT_ZONES:
        base = {
            "Control_Room": 4, "Maintenance_Bay": 6,
        }.get(zone, 2)
        for t in ts:
            hr = t.hour
            shift_factor = 1.3 if 6 <= hr <= 22 else 0.6
            count = max(0, int(rng.poisson(base * shift_factor)))
            rows.append({"timestamp": t, "zone": zone, "workers": count})
    df = pd.DataFrame(rows)

    # Boost incident-zone occupancy at incident start (8 workers).
    if cfg.inject_compound_incident:
        start = pd.Timestamp("2026-01-15 00:00:00") + pd.Timedelta(
            hours=cfg.incident_start_hour)
        mask = (df["zone"] == cfg.incident_zone) & (
            df["timestamp"].between(start, start + pd.Timedelta(hours=4)))
        df.loc[mask, "workers"] = 8
    return df


def simulate_historical_incidents() -> pd.DataFrame:
    """Curated dataset of past industrial incidents for the RAG corpus."""
    rows = [
        {
            "incident_id": "INC-2025-VIZAG",
            "date": "2025-01-17",
            "facility": "Visakhapatnam Steel Plant",
            "zone_type": "CokeOven_Battery",
            "fatalities": 8,
            "primary_cause": "Entrapped gas accumulation + ignition source",
            "contributing_factors": [
                "Hot work permit in proximity",
                "Gas pressure sensor anomalies un-acted",
                "Shift handover communication gap",
                "Overdue gas-line inspection",
            ],
            "regulation_breached": "OISD-105, Factory Act sec 41B",
            "lead_indicators": [
                "CO trending up over hours",
                "Pressure relief activation",
                "H2S micro-leaks",
            ],
        },
        {
            "incident_id": "INC-2022-NLC",
            "date": "2022-05-01",
            "facility": "NLC Neyveli Boiler",
            "zone_type": "BoilerHouse",
            "fatalities": 6,
            "primary_cause": "Boiler tube failure during start-up",
            "contributing_factors": [
                "Maintenance just completed",
                "Pressure ramp too steep",
                "Operator under-trained on new control system",
            ],
            "regulation_breached": "IBR 1950, OISD-194",
            "lead_indicators": [
                "Temperature spikes during pre-warm",
                "Vibration sensor warnings ignored",
            ],
        },
        {
            "incident_id": "INC-2020-VIZAG-GAS",
            "date": "2020-05-07",
            "facility": "LG Polymers Visakhapatnam",
            "zone_type": "Storage_Tank",
            "fatalities": 12,
            "primary_cause": "Styrene vapour leak during lockdown restart",
            "contributing_factors": [
                "Temperature control compromised",
                "Refrigeration off for extended period",
                "No automated alarm escalation",
            ],
            "regulation_breached": "MSIHC Rules 1989, OISD-150",
            "lead_indicators": [
                "Tank temperature rising",
                "Polymerization signature",
            ],
        },
        {
            "incident_id": "INC-2014-BHILAI",
            "date": "2014-06-12",
            "facility": "Bhilai Steel Plant",
            "fatalities": 6,
            "zone_type": "GasHolder",
            "primary_cause": "Gas leak during pipeline repair",
            "contributing_factors": [
                "Hot work without gas test",
                "Permit-to-work bypassed",
                "Crew not equipped with PPE",
            ],
            "regulation_breached": "Factory Act 1948, OISD-105",
            "lead_indicators": [
                "Gas sensors triggered minor alarms hours prior",
                "Recent maintenance on adjacent line",
            ],
        },
        {
            "incident_id": "INC-2017-BHUSHAN",
            "date": "2017-11-09",
            "facility": "Bhushan Steel Angul",
            "fatalities": 4,
            "zone_type": "BlastFurnace",
            "primary_cause": "CO poisoning during tap-hole work",
            "contributing_factors": [
                "Wind direction shift",
                "PPE compliance partial",
                "CO sensors in zone disabled for calibration",
            ],
            "regulation_breached": "OISD-145, Factory Act sec 87",
            "lead_indicators": [
                "Sensor offline status",
                "Concurrent maintenance windows",
            ],
        },
    ]
    return pd.DataFrame(rows)


def simulate_all(cfg: Optional[SimConfig] = None) -> dict:
    """Run the full simulation and return a bundle dict of dataframes."""
    cfg = cfg or SimConfig()
    return {
        "sensors": simulate_sensor_stream(cfg),
        "permits": simulate_permits(cfg),
        "shifts": simulate_shifts(cfg),
        "maintenance": simulate_maintenance(cfg),
        "workers": simulate_worker_locations(cfg),
        "incidents": simulate_historical_incidents(),
        "config": cfg,
    }
