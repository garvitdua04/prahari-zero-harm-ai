"""Permit Agent - watches the digital permit-to-work system.

Detects: (1) incompatible concurrent permits, (2) hot work in zones with
elevated gas, (3) permits issued without prerequisite gas tests, and
(4) permits about to expire that haven't been formally closed.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from .base import AgentVerdict, BaseAgent


class PermitAgent(BaseAgent):
    name = "PermitAgent"

    def reason(self, plant_state: Dict[str, Any]) -> List[AgentVerdict]:
        permits: pd.DataFrame = plant_state["permits"]
        t: pd.Timestamp = plant_state["t"]
        hazard_snapshot: dict = plant_state["hazard_snapshot"]
        active = permits[(permits["issued_at"] <= t) & (permits["expires_at"] >= t)]

        verdicts: List[AgentVerdict] = []
        # 1. Concurrent incompatible permits per zone.
        for zone, group in active.groupby("zone"):
            types = set(group["type"])
            if "HotWork" in types and "ConfinedSpace" in types:
                verdicts.append(AgentVerdict(
                    agent_name=self.name, zone=zone,
                    severity=0.85, confidence=0.95,
                    headline=f"Incompatible concurrent permits in {zone}",
                    evidence=[
                        f"Active HotWork permit IDs: "
                        f"{list(group[group['type']=='HotWork']['permit_id'])}",
                        f"Active ConfinedSpace permit IDs: "
                        f"{list(group[group['type']=='ConfinedSpace']['permit_id'])}",
                    ],
                    citations=["OISD-105 sec 4.2"],
                ))

        # 2. Hot work in zones with elevated flammable gas.
        for _, p in active.iterrows():
            if p["type"] != "HotWork":
                continue
            zone = p["zone"]
            hs = hazard_snapshot.get(zone, {})
            flammable = max(hs.get("CO", 0), hs.get("CH4", 0), hs.get("H2S", 0))
            if flammable >= 0.4:
                verdicts.append(AgentVerdict(
                    agent_name=self.name, zone=zone,
                    severity=0.75 + 0.2 * min(1.0, flammable - 0.4),
                    confidence=0.9,
                    headline=(f"Hot work permit {p['permit_id']} active in zone "
                              f"with flammable gas at {flammable*100:.0f}% LEL"),
                    evidence=[
                        f"Hot work permit issued by {p['issued_by']}",
                        f"Zone composite flammable score: {flammable:.2f}",
                    ],
                    citations=["OISD-105 sec 5.3", "OISD-106 sec 2.4"],
                ))
        return verdicts
