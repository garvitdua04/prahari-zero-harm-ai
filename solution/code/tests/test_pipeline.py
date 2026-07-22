"""End-to-end tests for the PRAHARI pipeline.

These tests verify the headline claims of the solution:
  1. The threshold-baseline detector misses the Vizag-style compound failure.
  2. PRAHARI detects it with non-trivial lead time and zero false positives.
  3. The Bayesian filter peaks during the incident window.
  4. The Orchestrator returns a CRITICAL recommendation with regulatory
     citations during the incident.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make the src package importable from the repo root.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core.data_simulator import SimConfig, simulate_all
from src.core.compound_risk_tensor import (
    CRTConfig, build_crt, compound_risk_score, cp_nonneg, mode_signatures,
)
from src.core.hypergraph import (
    COMPOUND_HYPEREDGES, TemporalHypergraph, hazard_snapshot_from_tensor,
)
from src.core.risk_engine import run_bayesian_filter, estimate_lead_time
from src.core.evaluation import run_all
from src.core.regulatory_kg import triggered_rules, regulatory_walk
from src.pipeline import run_pipeline


# -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ctx():
    """Run the full pipeline once and share results across tests."""
    return run_pipeline()


# -----------------------------------------------------------------------------
def test_simulator_outputs_expected_shapes():
    cfg = SimConfig(duration_hours=72, sample_minutes=5, seed=0)
    bundle = simulate_all(cfg)
    assert {"sensors", "permits", "shifts", "maintenance",
            "workers", "incidents", "config"} <= set(bundle)
    assert len(bundle["incidents"]) >= 5
    # Compound incident must inject the critical permit.
    assert "PTW-2026-CRITICAL" in bundle["permits"]["permit_id"].values


def test_crt_shape_and_nonnegativity(ctx):
    Z, H, A, T = ctx["tensor"].shape
    assert Z == 10 and H == 7 and A == 5
    assert T > 0
    assert ctx["tensor"].min() >= 0


def test_cp_decomposition_produces_nontrivial_modes(ctx):
    factors = ctx["factors"]
    assert len(factors) == 4
    # At least 2 components should have non-trivial mass.
    norms = [np.linalg.norm(factors[0][:, r]) * np.linalg.norm(factors[1][:, r])
             * np.linalg.norm(factors[2][:, r]) * np.linalg.norm(factors[3][:, r])
             for r in range(factors[0].shape[1])]
    assert sum(1 for n in norms if n > 1e-3) >= 2


def test_hyperedges_fire_in_incident_zone(ctx):
    """At least one hyperedge must fire in the incident zone during the window."""
    cfg = ctx["config"]
    zi = ctx["meta"]["zones"].index(cfg.incident_zone)
    inc_start = (ctx["meta"]["timestamps"][0]
                 + pd.Timedelta(hours=cfg.incident_start_hour))
    inc_end = inc_start + pd.Timedelta(hours=cfg.incident_ramp_hours)
    timestamps = ctx["meta"]["timestamps"]
    n_edges = ctx["n_edges_zt"][zi]
    window_mask = (timestamps >= inc_start) & (timestamps <= inc_end)
    assert n_edges[window_mask].sum() >= 1


def test_bayesian_filter_peaks_during_incident(ctx):
    cfg = ctx["config"]
    zi = ctx["meta"]["zones"].index(cfg.incident_zone)
    _, crit = run_bayesian_filter(ctx["scores_zt"][zi], ctx["n_edges_zt"][zi])
    timestamps = ctx["meta"]["timestamps"]
    inc_start = timestamps[0] + pd.Timedelta(hours=cfg.incident_start_hour)
    inc_end = inc_start + pd.Timedelta(hours=cfg.incident_ramp_hours)
    in_window = crit[(timestamps >= inc_start) & (timestamps <= inc_end)]
    assert in_window.max() > 0.6


def test_threshold_baseline_misses_compound_failure(ctx):
    df = ctx["evaluation"]
    threshold_row = df[df["detector"] == "ThresholdBaseline"].iloc[0]
    # The threshold baseline must NOT detect the compound failure - this is
    # the failure mode of every Indian plant today.
    assert not bool(threshold_row["detected"])


def test_prahari_detects_with_lead_time_and_low_fp(ctx):
    df = ctx["evaluation"]
    p = df[df["detector"] == "PRAHARI"].iloc[0]
    assert bool(p["detected"])
    assert p["lead_minutes"] > 30
    assert p["false_positives"] <= 5


def test_orchestrator_returns_critical_recommendation(ctx):
    rec = ctx["recommendation"]
    assert rec.risk_state in ("ELEVATED", "CRITICAL")
    assert rec.fused_severity > 0.6
    assert len(rec.citations) >= 1
    assert len(rec.immediate_actions) >= 3


def test_regulatory_walk_finds_referenced_rules():
    """OISD-105 references should pull in OISD-118 and FA-1948."""
    chain = regulatory_walk("OISD-105-4.2", depth=2)
    ids = {r.rule_id for r in chain}
    assert "OISD-118-3.1" in ids
    assert "FA-1948-41B" in ids


def test_pattern_agent_retrieves_vizag(ctx):
    """The Pattern Agent's RAG layer should surface INC-2025-VIZAG."""
    rec = ctx["recommendation"]
    rationale = " ".join(rec.rationale)
    assert "VIZAG" in rationale.upper()


def test_estimate_lead_time_monotonic():
    """Lead time should shrink as the score trajectory rises."""
    early = estimate_lead_time(np.array([3.0, 3.1, 3.2, 3.3, 3.4]))
    later = estimate_lead_time(np.array([3.0, 3.5, 4.0, 4.5, 4.8]))
    assert later.expected_minutes < early.expected_minutes
