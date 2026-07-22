"""Regulatory Agent - maps plant state to triggered OISD / Factory Act rules.

Built on top of the regulatory knowledge graph - returns a verdict per
triggered rule with the required corrective action and the statutory chain.
"""

from __future__ import annotations

from typing import Any, Dict, List, Set

from .base import AgentVerdict, BaseAgent
from ..core.regulatory_kg import (
    regulatory_walk, state_keys_from_hyperedges, triggered_rules,
)


_PENALTY_TO_SEVERITY = {
    "advisory": 0.4, "statutory": 0.7, "criminal": 0.95,
}


class RegulatoryAgent(BaseAgent):
    name = "RegulatoryAgent"

    def reason(self, plant_state: Dict[str, Any]) -> List[AgentVerdict]:
        firings = plant_state.get("hyperedge_firings", [])
        if not firings:
            return []
        state_keys: Set[str] = state_keys_from_hyperedges(firings)
        rules = triggered_rules(state_keys)
        verdicts: List[AgentVerdict] = []
        for rule in rules:
            chain = regulatory_walk(rule.rule_id, depth=2)
            citations = [r.citation for r in chain]
            verdicts.append(AgentVerdict(
                agent_name=self.name,
                zone=plant_state.get("zone_focus", ""),
                severity=_PENALTY_TO_SEVERITY[rule.penalty_class],
                confidence=0.9,
                headline=f"Rule triggered: {rule.title}",
                evidence=[
                    f"Citation: {rule.citation}",
                    f"Penalty class: {rule.penalty_class}",
                    f"Required action: {rule.required_action}",
                ],
                citations=citations,
            ))
        return verdicts
