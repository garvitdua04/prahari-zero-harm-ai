"""Common base classes for the PRAHARI multi-agent system.

The agents here implement an *orchestrated reasoning loop*: each agent has
a narrow specialty (sensors, permits, history, regulations) and returns a
structured ``AgentVerdict``. The Orchestrator aggregates verdicts into a
single, audit-grade Action Recommendation.

We deliberately keep this layer LLM-optional: every agent works on
structured data with deterministic logic, and an LLM connector is exposed
through ``LLMBackend`` if you want richer natural-language rationales. The
deterministic path is what makes the system safety-critical-grade -
operators can replay every decision exactly.
"""

from __future__ import annotations

import dataclasses as dc
from typing import Any, Dict, List, Optional, Protocol


@dc.dataclass
class AgentVerdict:
    """Structured output every agent must return."""
    agent_name: str
    zone: str
    severity: float           # 0..1
    confidence: float         # 0..1
    headline: str             # one-line summary
    evidence: List[str]       # bullet evidence used
    citations: List[str] = dc.field(default_factory=list)


class LLMBackend(Protocol):
    """Optional LLM connector for natural-language rationale generation."""
    def complete(self, prompt: str, **kwargs) -> str: ...


class BaseAgent:
    """Common scaffolding for narrow-specialty safety agents."""

    name: str = "base"

    def __init__(self, llm: Optional[LLMBackend] = None):
        self.llm = llm

    def reason(self, plant_state: Dict[str, Any]) -> List[AgentVerdict]:  # pragma: no cover
        raise NotImplementedError
