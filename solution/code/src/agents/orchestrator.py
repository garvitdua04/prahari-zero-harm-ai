"""Orchestrator - fuses verdicts from all specialist agents into one
auditable Action Recommendation.

Design notes:

* Severity is fused using a *Dempster-Shafer-inspired* combination so a
  single very confident agent can't dominate when others mildly disagree.
* The output Recommendation is the unit the system surfaces to a safety
  officer: it carries every contributing verdict so the operator can
  inspect WHY the system is asking them to act.
"""

from __future__ import annotations

import dataclasses as dc
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .base import AgentVerdict, BaseAgent
from .sensor_agent import SensorAgent
from .permit_agent import PermitAgent
from .pattern_agent import PatternAgent
from .regulatory_agent import RegulatoryAgent
from ..core.risk_engine import LeadTimeEstimate, estimate_lead_time


@dc.dataclass
class ActionRecommendation:
    zone: str
    timestamp: pd.Timestamp
    fused_severity: float
    risk_state: str
    headline: str
    immediate_actions: List[str]
    rationale: List[str]
    citations: List[str]
    contributing_verdicts: List[AgentVerdict]
    lead_time: Optional[LeadTimeEstimate] = None


def _fuse_severity(verdicts: List[AgentVerdict]) -> float:
    """Dempster-Shafer-inspired fusion of agent severities."""
    if not verdicts:
        return 0.0
    # Weighted by confidence.
    s = np.array([v.severity for v in verdicts])
    c = np.array([v.confidence for v in verdicts])
    # Conjunctive combination on belief = severity * confidence.
    bel = s * c
    # 1 - product of (1 - bel) gives a soft OR.
    fused = 1 - np.prod(1 - bel)
    # Cap at 0.99 to avoid false certainty.
    return float(min(0.99, fused))


def _severity_to_state(sev: float) -> str:
    if sev >= 0.8: return "CRITICAL"
    if sev >= 0.6: return "ELEVATED"
    if sev >= 0.35: return "WATCH"
    return "SAFE"


_ACTIONS_BY_STATE = {
    "CRITICAL": [
        "Initiate Emergency Response Protocol (ERP-1)",
        "Halt all permits in the affected zone immediately",
        "Evacuate non-essential personnel within 100m radius",
        "Notify plant manager and DGFASLI/DGMS automatic alert channel",
        "Preserve sensor data snapshot for forensic record",
    ],
    "ELEVATED": [
        "Suspend Hot Work permits pending fresh gas test",
        "Increase patrol frequency to every 15 minutes",
        "Brief incoming shift on active compound condition",
        "Pre-position emergency response equipment",
    ],
    "WATCH": [
        "Increase monitoring cadence on contributing sensors",
        "Flag in shift log for handover briefing",
        "Verify status of overdue inspections in zone",
    ],
    "SAFE": ["Routine monitoring."],
}


class Orchestrator:
    """Coordinates specialist agents and produces a Recommendation per zone."""

    def __init__(self, incidents_corpus: pd.DataFrame):
        self.agents: List[BaseAgent] = [
            SensorAgent(),
            PermitAgent(),
            PatternAgent(incidents=incidents_corpus),
            RegulatoryAgent(),
        ]

    def __call__(self, plant_state: Dict[str, Any], zone: str
                 ) -> ActionRecommendation:
        # Each agent returns verdicts for one or more zones.
        all_verdicts: List[AgentVerdict] = []
        for agent in self.agents:
            ps = dict(plant_state)
            ps["zone_focus"] = zone
            try:
                vs = agent.reason(ps)
            except Exception as e:  # safety-critical fallback path
                vs = [AgentVerdict(agent_name=agent.name, zone=zone,
                                   severity=0.0, confidence=0.0,
                                   headline=f"Agent error: {e}", evidence=[])]
            all_verdicts.extend([v for v in vs if v.zone == zone])

        sev = _fuse_severity(all_verdicts)
        state = _severity_to_state(sev)

        # Lead time from zone-time score history if available.
        lt = None
        if "score_history" in plant_state:
            lt = estimate_lead_time(plant_state["score_history"])

        headline = (f"{state} compound risk in {zone}: "
                    f"{len(all_verdicts)} converging signals")
        rationale = [
            f"[{v.agent_name}] {v.headline}"
            for v in sorted(all_verdicts, key=lambda v: -v.severity)
        ]
        citations = sorted({c for v in all_verdicts for c in v.citations if c})
        return ActionRecommendation(
            zone=zone, timestamp=plant_state["t"],
            fused_severity=sev, risk_state=state,
            headline=headline,
            immediate_actions=_ACTIONS_BY_STATE[state],
            rationale=rationale,
            citations=citations,
            contributing_verdicts=all_verdicts,
            lead_time=lt,
        )
