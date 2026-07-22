"""
Regulatory Knowledge Graph - encodes OISD, Factory Act 1948, and DGMS rules
as a queryable graph. Each rule node carries:
  - Citation (e.g. 'OISD-105 sec 4.2')
  - Trigger predicate over plant state
  - Required corrective action
  - Penalty class (advisory / statutory / criminal)

Why a KG and not a flat ruleset? Because rules cross-reference each other.
For example, OISD-105 on hot-work permits references OISD-118 on confined-
space entry; both reference Factory Act sec 41B. A graph lets us surface the
full statutory chain in one query, which is exactly what auditors look for.

The graph is also the substrate for RAG-style retrieval: when a compound
condition fires, we walk the graph from triggered rule -> related rules ->
historical incidents that breached those same rules.
"""

from __future__ import annotations

import dataclasses as dc
from typing import Callable, Dict, List, Set, Tuple


@dc.dataclass
class RegRule:
    rule_id: str
    citation: str         # 'OISD-105 sec 4.2'
    title: str
    trigger_keys: Tuple[str, ...]   # state-keys that trigger this rule
    required_action: str
    penalty_class: str    # 'advisory' / 'statutory' / 'criminal'
    references: Tuple[str, ...] = ()  # other rule_ids


REGULATORY_GRAPH: Dict[str, RegRule] = {
    "OISD-105-4.2": RegRule(
        rule_id="OISD-105-4.2",
        citation="OISD-STD-105 sec 4.2",
        title="Concurrent hot work and confined-space entry prohibited",
        trigger_keys=("HotWork", "ConfinedSpace", "SameZone"),
        required_action=("Suspend the lower-priority permit; conduct fresh "
                         "gas test; re-issue only after written approval from "
                         "the plant safety officer."),
        penalty_class="statutory",
        references=("OISD-118-3.1", "FA-1948-41B"),
    ),
    "OISD-105-5.3": RegRule(
        rule_id="OISD-105-5.3",
        citation="OISD-STD-105 sec 5.3",
        title="Hot work in zones with active gas detection alarms",
        trigger_keys=("HotWork", "ElevatedFlammableGas"),
        required_action=("Halt all hot work pending continuous gas monitoring "
                         "below 10% LEL for 30 consecutive minutes."),
        penalty_class="statutory",
        references=("OISD-106-2.4", "FA-1948-41B"),
    ),
    "OISD-118-3.1": RegRule(
        rule_id="OISD-118-3.1",
        citation="OISD-STD-118 sec 3.1",
        title="Confined-space entry requires continuous oxygen monitoring",
        trigger_keys=("ConfinedSpaceEntry", "OxygenDeficiency"),
        required_action=("Evacuate workers immediately; force-ventilate; do "
                         "not re-enter until O2 >= 20.5% sustained for 15 min."),
        penalty_class="criminal",
        references=("FA-1948-87",),
    ),
    "OISD-145-7.2": RegRule(
        rule_id="OISD-145-7.2",
        citation="OISD-STD-145 sec 7.2",
        title="Inspection backlog escalation",
        trigger_keys=("OverdueInspection", "HazardousZone"),
        required_action=("Escalate to plant manager; implement compensating "
                         "controls (additional supervision + continuous "
                         "monitoring) until inspection is completed."),
        penalty_class="advisory",
        references=("OISD-130-4.1",),
    ),
    "OISD-106-2.4": RegRule(
        rule_id="OISD-106-2.4",
        citation="OISD-STD-106 sec 2.4",
        title="Gas test before hot work permit issuance",
        trigger_keys=("HotWork",),
        required_action=("Gas test mandatory within 30 min of permit issuance; "
                         "documented results form part of the permit record."),
        penalty_class="statutory",
    ),
    "FA-1948-41B": RegRule(
        rule_id="FA-1948-41B",
        citation="Factory Act 1948 sec 41B",
        title="Compulsory disclosure of hazardous process information",
        trigger_keys=("HazardousZone",),
        required_action=("Operator must notify Inspector of Factories of any "
                         "hazardous process and update risk register quarterly."),
        penalty_class="criminal",
    ),
    "FA-1948-87": RegRule(
        rule_id="FA-1948-87",
        citation="Factory Act 1948 sec 87",
        title="Dangerous operations - special rules",
        trigger_keys=("HazardousZone", "MultiPersonCrew"),
        required_action=("Apply the special rules notified under sec 87 - "
                         "minimum supervisor presence, medical examinations, "
                         "and prescribed PPE."),
        penalty_class="criminal",
    ),
    "DGMS-CIRC-1-2017": RegRule(
        rule_id="DGMS-CIRC-1-2017",
        citation="DGMS Circular 1/2017",
        title="Shift handover communication protocol",
        trigger_keys=("ShiftHandoverWindow", "ActiveWorkPermit"),
        required_action=("Outgoing supervisor must conduct face-to-face "
                         "handover with incoming supervisor for every active "
                         "permit; documented in shift log."),
        penalty_class="advisory",
        references=("OISD-145-3.1",),
    ),
    "OISD-130-4.1": RegRule(
        rule_id="OISD-130-4.1",
        citation="OISD-STD-130 sec 4.1",
        title="Sensor offline compensating controls",
        trigger_keys=("SensorOffline", "HazardousZone"),
        required_action=("When a primary gas detector is offline, deploy "
                         "portable continuous monitor and increase patrol "
                         "frequency to every 30 minutes."),
        penalty_class="statutory",
    ),
    "OISD-145-3.1": RegRule(
        rule_id="OISD-145-3.1",
        citation="OISD-STD-145 sec 3.1",
        title="Permit communication during shift change",
        trigger_keys=("ShiftHandoverWindow", "ActiveWorkPermit"),
        required_action=("All active permits must be reviewed and re-issued by "
                         "the incoming shift supervisor; not auto-transferred."),
        penalty_class="advisory",
    ),
}


def triggered_rules(state_keys: Set[str]) -> List[RegRule]:
    """Return all rules whose trigger keys are a subset of state_keys."""
    return [r for r in REGULATORY_GRAPH.values()
            if all(k in state_keys for k in r.trigger_keys)]


def regulatory_walk(rule_id: str, depth: int = 2) -> List[RegRule]:
    """Breadth-first walk of the rule graph from a seed rule."""
    seen, frontier, out = {rule_id}, [(rule_id, 0)], []
    while frontier:
        rid, d = frontier.pop(0)
        if rid in REGULATORY_GRAPH:
            out.append(REGULATORY_GRAPH[rid])
            if d < depth:
                for ref in REGULATORY_GRAPH[rid].references:
                    if ref not in seen:
                        seen.add(ref)
                        frontier.append((ref, d + 1))
    return out


def state_keys_from_hyperedges(firings) -> Set[str]:
    """Derive trigger keys from a sequence of hyperedge firing records."""
    keys: Set[str] = set()
    for f in firings:
        if isinstance(f, dict):
            keys.add("ActiveWorkPermit")
            # Pull canonical edge members from the source registry.
            from .hypergraph import COMPOUND_HYPEREDGES
            for e in COMPOUND_HYPEREDGES:
                if e.edge_id == f["edge_id"]:
                    keys.update(e.members)
    return keys
