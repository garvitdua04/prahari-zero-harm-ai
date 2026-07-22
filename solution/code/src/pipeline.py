"""End-to-end pipeline that wires the data simulator, compound risk tensor,
hypergraph, Bayesian filter, and multi-agent orchestrator into a single call.

Use this for quick demos:

>>> from src.pipeline import run_pipeline
>>> ctx = run_pipeline()
>>> ctx['recommendations_at_incident']
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from .core.compound_risk_tensor import (
    CRTConfig, build_crt, compound_risk_score, cp_nonneg, mode_signatures,
)
from .core.data_simulator import SimConfig, simulate_all
from .core.evaluation import _incident_critical_time, run_all
from .core.hypergraph import (
    COMPOUND_HYPEREDGES, TemporalHypergraph, hazard_snapshot_from_tensor,
)
from .core.risk_engine import evaluate_all_zones
from .agents.orchestrator import Orchestrator


def run_pipeline(sim_cfg: Optional[SimConfig] = None,
                 crt_cfg: Optional[CRTConfig] = None,
                 cp_rank: int = 4) -> Dict:
    sim_cfg = sim_cfg or SimConfig()
    crt_cfg = crt_cfg or CRTConfig()

    # 1. Simulate data
    bundle = simulate_all(sim_cfg)

    # 2. Build compound risk tensor
    tensor, meta = build_crt(bundle, crt_cfg)
    scores_zt = compound_risk_score(tensor, meta)

    # 3. CP decomposition - latent compound risk modes
    factors, _ = cp_nonneg(tensor, rank=cp_rank, n_iter=60, seed=0)
    mode_sigs = mode_signatures(factors, meta)

    # 4. Hypergraph - count firings per (zone, t)
    hg = TemporalHypergraph(COMPOUND_HYPEREDGES)
    Z, T = len(meta["zones"]), len(meta["timestamps"])
    n_edges_zt = np.zeros((Z, T), dtype=int)
    firings_per_zt: Dict = {}
    for ti, t in enumerate(meta["timestamps"]):
        snap = hazard_snapshot_from_tensor(tensor, meta, ti)
        for zi, zone in enumerate(meta["zones"]):
            firings = hg.evaluate_zone_at(zone, t, bundle["permits"],
                                          bundle["shifts"], bundle["maintenance"],
                                          snap)
            n_edges_zt[zi, ti] = len(firings)
            if firings:
                firings_per_zt[(zi, ti)] = firings

    # 5. Bayesian filter + lead time per zone
    zone_summary = evaluate_all_zones(scores_zt, meta, n_edges_zt)

    # 6. Multi-agent orchestrator at incident peak
    critical_t = _incident_critical_time(meta, sim_cfg)
    pre_incident_t = critical_t - pd.Timedelta(hours=2)
    ti_focus = int(np.argmin(np.abs(meta["timestamps"] - pre_incident_t)))
    t_focus = meta["timestamps"][ti_focus]
    snap_focus = hazard_snapshot_from_tensor(tensor, meta, ti_focus)
    zi_focus = meta["zones"].index(sim_cfg.incident_zone)

    plant_state = {
        "tensor": tensor, "meta": meta, "t_idx": ti_focus, "t": t_focus,
        "permits": bundle["permits"], "shifts": bundle["shifts"],
        "maintenance": bundle["maintenance"],
        "hazard_snapshot": snap_focus,
        "hyperedge_firings": [
            {**f, "zone": sim_cfg.incident_zone}
            for f in firings_per_zt.get((zi_focus, ti_focus), [])
        ],
        "score_history": scores_zt[zi_focus, : ti_focus + 1],
    }
    orch = Orchestrator(incidents_corpus=bundle["incidents"])
    rec = orch(plant_state, sim_cfg.incident_zone)

    # 7. Evaluation vs baselines
    eval_df = run_all(bundle["sensors"], scores_zt, n_edges_zt, meta, sim_cfg)

    return {
        "bundle": bundle, "tensor": tensor, "meta": meta,
        "scores_zt": scores_zt, "factors": factors, "mode_sigs": mode_sigs,
        "n_edges_zt": n_edges_zt, "firings": firings_per_zt,
        "zone_summary": zone_summary, "recommendation": rec,
        "evaluation": eval_df, "config": sim_cfg,
    }
