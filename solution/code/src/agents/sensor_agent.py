"""Sensor Agent - interprets raw sensor stream into a per-zone risk verdict.

Goes beyond threshold-based alarming: detects *drift* (slow rise within
threshold) and *covariance* (multiple sensors moving together) - the two
patterns that single-sensor systems miss.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .base import AgentVerdict, BaseAgent
from ..core.compound_risk_tensor import HAZARD_CHANNELS
from ..core.data_simulator import PLANT_ZONES


class SensorAgent(BaseAgent):
    name = "SensorAgent"

    def reason(self, plant_state: Dict[str, Any]) -> List[AgentVerdict]:
        tensor: np.ndarray = plant_state["tensor"]
        meta: dict = plant_state["meta"]
        ti: int = plant_state["t_idx"]

        verdicts: List[AgentVerdict] = []
        for zi, zone in enumerate(meta["zones"]):
            # Compute current per-hazard score (max across activity axis).
            current = tensor[zi, :, :, ti].max(axis=1)
            # Slope across the last 6 windows (3 hours if window=30min).
            t_start = max(0, ti - 6)
            window = tensor[zi, :, :, t_start: ti + 1].max(axis=1)
            slope = (window[:, -1] - window[:, 0]) / max(1, window.shape[1] - 1)

            # Covariance signal: count of hazards with score > 0.3 AND positive slope.
            co_moving = int(((current > 0.3) & (slope > 0.01)).sum())
            elevated = [HAZARD_CHANNELS[i] for i in range(len(HAZARD_CHANNELS))
                        if current[i] > 0.3]
            max_current = float(current.max())

            severity = 0.0
            evidence = []
            if max_current > 0.8:
                severity = 0.85
                evidence.append(
                    f"{HAZARD_CHANNELS[int(current.argmax())]} at "
                    f"{max_current * 100:.0f}% of regulatory limit")
            elif co_moving >= 2:
                severity = 0.55 + 0.1 * co_moving
                evidence.append(
                    f"Co-moving drift detected across {co_moving} hazards: "
                    f"{', '.join(elevated)}")
            elif max_current > 0.4:
                severity = 0.35
                evidence.append(
                    f"Single-hazard elevation: {HAZARD_CHANNELS[int(current.argmax())]} "
                    f"at {max_current * 100:.0f}% of limit")

            if severity > 0:
                verdicts.append(AgentVerdict(
                    agent_name=self.name, zone=zone,
                    severity=float(min(severity, 1.0)),
                    confidence=0.85,
                    headline=(f"Sensor pattern: {len(elevated)} elevated channels "
                              f"in {zone}"),
                    evidence=evidence,
                    citations=["SCADA stream"],
                ))
        return verdicts
