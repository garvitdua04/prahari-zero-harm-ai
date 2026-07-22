"""Pattern Agent - RAG over historical incidents to find precursor matches.

Indexes the historical incident corpus with TF-IDF cosine similarity. When
a new compound condition arises, it retrieves the K most similar past
incidents and surfaces them as 'this looks like X happened before' evidence.

In production, swap the TF-IDF index for a vector DB (Chroma, Weaviate) and
add a dense embedding model. The interface stays identical.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .base import AgentVerdict, BaseAgent


_TOKEN_RE = re.compile(r"[a-zA-Z]+")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if len(t) > 2]


class TfidfIndex:
    """Tiny dependency-light TF-IDF for the incident corpus."""

    def __init__(self, docs: List[str]):
        self.docs = docs
        self.tokens = [_tokenize(d) for d in docs]
        vocab = {}
        for toks in self.tokens:
            for t in toks:
                if t not in vocab:
                    vocab[t] = len(vocab)
        self.vocab = vocab
        N = len(docs)
        df = np.zeros(len(vocab))
        for toks in self.tokens:
            for t in set(toks):
                df[vocab[t]] += 1
        self.idf = np.log((N + 1) / (df + 1)) + 1.0
        self.matrix = self._build(self.tokens)

    def _build(self, list_of_tokens: List[List[str]]) -> np.ndarray:
        mat = np.zeros((len(list_of_tokens), len(self.vocab)))
        for i, toks in enumerate(list_of_tokens):
            for t in toks:
                if t in self.vocab:
                    mat[i, self.vocab[t]] += 1.0
        # tf-idf and L2 normalise.
        mat *= self.idf[None, :]
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
        mat /= norms
        return mat

    def query(self, text: str, k: int = 3) -> List[Tuple[int, float]]:
        v = np.zeros(len(self.vocab))
        for t in _tokenize(text):
            if t in self.vocab:
                v[self.vocab[t]] += 1.0
        v *= self.idf
        n = np.linalg.norm(v) + 1e-9
        v /= n
        scores = self.matrix @ v
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top]


def _incident_to_doc(row: pd.Series) -> str:
    parts = [
        row.get("facility", ""), row.get("zone_type", ""),
        row.get("primary_cause", ""),
    ]
    parts += list(row.get("contributing_factors", []))
    parts += list(row.get("lead_indicators", []))
    parts.append(str(row.get("regulation_breached", "")))
    return " ".join(parts)


class PatternAgent(BaseAgent):
    name = "PatternAgent"

    def __init__(self, incidents: pd.DataFrame, **kwargs):
        super().__init__(**kwargs)
        self.incidents = incidents.reset_index(drop=True)
        self.docs = [_incident_to_doc(r) for _, r in self.incidents.iterrows()]
        self.index = TfidfIndex(self.docs)

    def reason(self, plant_state: Dict[str, Any]) -> List[AgentVerdict]:
        verdicts: List[AgentVerdict] = []
        hyperedge_firings: List[Dict] = plant_state.get("hyperedge_firings", [])
        for f in hyperedge_firings:
            query_text = " ".join([f["rationale"], f.get("zone", "")])
            top = self.index.query(query_text, k=2)
            for idx, sim in top:
                if sim < 0.15:
                    continue
                inc = self.incidents.iloc[idx]
                verdicts.append(AgentVerdict(
                    agent_name=self.name, zone=f.get("zone", ""),
                    severity=min(1.0, 0.4 + 0.6 * sim),
                    confidence=0.7,
                    headline=(f"Compound pattern resembles {inc['incident_id']} "
                              f"({inc['facility']}, fatalities = {inc['fatalities']})"),
                    evidence=[
                        f"Primary cause: {inc['primary_cause']}",
                        f"Lead indicators: "
                        f"{', '.join(inc.get('lead_indicators', []))[:120]}",
                        f"Cosine similarity to compound condition: {sim:.2f}",
                    ],
                    citations=[inc.get("regulation_breached", "")],
                ))
        return verdicts
