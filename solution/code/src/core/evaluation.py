"""Evaluation harness: PRAHARI compound detection vs single-sensor baselines.

Metrics:
  * Detection lead time (minutes before incident threshold)
  * Recall (was the incident detected at all?)
  * Precision over time horizon
  * False-negative-rate - the metric that actually saves lives

Baselines:
  1. Threshold alarm  : trigger only when a sensor exceeds its regulatory limit.
  2. Sum-of-z-scores : aggregate of normalised sensor readings (a 2024
                       industry common-sense baseline).
  3. PRAHARI         : compound risk score + hypergraph + Bayesian filter.
"""

from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .compound_risk_tensor import HAZARD_CHANNELS
from .data_simulator import EXPOSURE_LIMITS


@dc.dataclass
class DetectorResult:
    detector: str
    detected: bool
    first_trigger_time: pd.Timestamp
    lead_minutes: float
    false_positives: int


def _incident_critical_time(meta: dict, cfg) -> pd.Timestamp:
    """When would the compound state cross 'critical' if uninterrupted?

    We define the critical time as the moment the simulated incident scenario
    reaches its peak ramp - the moment a real-world incident would have
    occurred. PRAHARI's lead time is measured against this point.
    """
    base = meta["timestamps"][0]
    incident_start = base + pd.Timedelta(hours=cfg.incident_start_hour)
    critical = incident_start + pd.Timedelta(hours=cfg.incident_ramp_hours)
    return critical


def baseline_threshold(sensors: pd.DataFrame, zone: str,
                       critical_t: pd.Timestamp) -> DetectorResult:
    """Single-sensor threshold alarm baseline."""
    df = sensors[sensors["zone"] == zone].copy()
    first_trig = None
    fp = 0
    for sensor, group in df.groupby("sensor"):
        if sensor == "CO":
            trig = group[group["value"] > EXPOSURE_LIMITS["CO"]]
        elif sensor == "CH4":
            trig = group[group["value"] > EXPOSURE_LIMITS["CH4"]]
        elif sensor == "H2S":
            trig = group[group["value"] > EXPOSURE_LIMITS["H2S"]]
        elif sensor == "O2":
            trig = group[(group["value"] < EXPOSURE_LIMITS["O2_low"]) |
                         (group["value"] > EXPOSURE_LIMITS["O2_high"])]
        else:
            trig = group.iloc[0:0]
        if not trig.empty:
            t = trig["timestamp"].min()
            if first_trig is None or t < first_trig:
                first_trig = t
            fp += int((trig["timestamp"] < critical_t - pd.Timedelta(hours=2)).sum())
    if first_trig is None:
        return DetectorResult("ThresholdBaseline", False, pd.NaT, 0.0, fp)
    lead = (critical_t - first_trig).total_seconds() / 60.0
    return DetectorResult("ThresholdBaseline", True, first_trig, max(0.0, lead), fp)


def baseline_sum_zscore(sensors: pd.DataFrame, zone: str,
                        critical_t: pd.Timestamp,
                        z_threshold: float = 6.0) -> DetectorResult:
    """Sum-of-z-scores baseline (an industry common-sense aggregator).

    z-scores are computed against the first 12 hours of data so the threshold
    is comparable to PRAHARI's baseline-relative trigger.
    """
    df = sensors[sensors["zone"] == zone].copy()
    pivot = df.pivot_table(index="timestamp", columns="sensor",
                           values="value", aggfunc="mean").sort_index()
    base_n = min(len(pivot) // 4, len(pivot.index[pivot.index <= pivot.index[0] + pd.Timedelta(hours=12)]))
    base = pivot.iloc[:base_n]
    z = (pivot - base.mean()) / (base.std() + 1e-6)
    score = z.abs().sum(axis=1)
    over = score[score > z_threshold]
    if over.empty:
        return DetectorResult("SumZScoreBaseline", False, pd.NaT, 0.0, 0)
    first = over.index.min()
    lead = (critical_t - first).total_seconds() / 60.0
    fp = int((over.index < critical_t - pd.Timedelta(hours=6)).sum())
    return DetectorResult("SumZScoreBaseline", True, first, max(0.0, lead), fp)


def prahari_detector(scores_zt: np.ndarray, hyperedge_counts_zt: np.ndarray,
                     meta: dict, zone: str, critical_t: pd.Timestamp,
                     sev_sigma: float = 3.0) -> DetectorResult:
    """PRAHARI compound detector for a SPECIFIC zone.

    Triggers when EITHER:
      (a) zone score crosses (baseline_mean + sev_sigma * baseline_std), where
          baseline is the first 12 hours of the trace, OR
      (b) any compound hyperedge fires for this zone.

    'False positives' are detection events more than 6 hours before the
    incident's projected critical time - they are detections that, in the
    real world, the system would have flagged but no incident materialised
    within the relevant horizon.
    """
    zi = meta["zones"].index(zone)
    series = scores_zt[zi]
    edges = hyperedge_counts_zt[zi]

    # Baseline statistics from the first 12 hours.
    base_n = min(len(series) // 4, int(12 * 60 / meta["config"].window_minutes))
    baseline = series[:base_n]
    threshold = float(baseline.mean() + sev_sigma * (baseline.std() + 1e-3))

    first_trig = None
    fp = 0
    for ti, (s, e) in enumerate(zip(series, edges)):
        ts = meta["timestamps"][ti]
        triggered = (s >= threshold) or (e >= 1)
        if triggered and first_trig is None:
            first_trig = ts
        if triggered and ts < critical_t - pd.Timedelta(hours=6):
            fp += 1
    if first_trig is None:
        return DetectorResult("PRAHARI", False, pd.NaT, 0.0, fp)
    lead = (critical_t - first_trig).total_seconds() / 60.0
    return DetectorResult("PRAHARI", True, first_trig, max(0.0, lead), fp)


def run_all(sensors: pd.DataFrame, scores_zt: np.ndarray,
            hyperedge_counts_zt: np.ndarray, meta: dict, cfg
            ) -> pd.DataFrame:
    zone = cfg.incident_zone
    critical_t = _incident_critical_time(meta, cfg)
    results = [
        baseline_threshold(sensors, zone, critical_t),
        baseline_sum_zscore(sensors, zone, critical_t),
        prahari_detector(scores_zt, hyperedge_counts_zt, meta, zone, critical_t),
    ]
    return pd.DataFrame([dc.asdict(r) for r in results])
