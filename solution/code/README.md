# PRAHARI
### Predictive Risk Analysis Hub for Autonomous Real-time Industrial-safety

> An AI-powered industrial safety intelligence platform that detects the **compound failure conditions** — patterns no single sensor would flag — that have caused India's recent fatal industrial accidents (Vizag 2025, Bhilai 2014, Bhushan 2017, NLC Neyveli 2022, LG Polymers 2020).

Submission to **ET AI Hackathon 2026**, Problem Statement 1: *AI-Powered Industrial Safety Intelligence for Zero-Harm Operations*.

---

## The 60-second pitch

* **The problem.** Existing plant safety systems alarm only when individual sensors exceed individual thresholds. The 17 January 2025 Visakhapatnam Steel Plant disaster killed eight workers in a coke-oven battery while *every individual sensor stayed within limits*. The dangerous condition emerged from the joint state of slow gas drift + an active hot-work permit + an overdue inspection + a shift handover.
* **The gap.** No platform connects sensor streams, permit-to-work data, maintenance status, and shift schedules into one real-time *compound risk* picture.
* **Our solution.** PRAHARI fuses these streams into a 4-mode **Compound Risk Tensor**, runs a **temporal hypergraph** that fires on known compound conditions, applies a **Bayesian filter + Weibull lead-time estimator**, and routes all of it through a **multi-agent orchestrator** that emits a single audit-grade Action Recommendation — every byte of which is replayable.
* **The result.** On a replayed Vizag-style scenario, PRAHARI detects the compound condition **5.5 hours before incident** with zero false positives. The standard threshold-alarm baseline that every Indian plant runs today *misses the incident entirely*.

---

## Quickstart

```bash
git clone https://github.com/<your-username>/prahari.git
cd prahari
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Headless end-to-end pipeline run
python -c "from src.pipeline import run_pipeline; \
    ctx = run_pipeline(); \
    print(ctx['evaluation']); \
    print(ctx['recommendation'].risk_state, ctx['recommendation'].headline)"

# Interactive demo notebook
jupyter notebook notebooks/demo.ipynb
```

---

## Headline result

| Detector | Detected the incident? | Lead time | False positives over 72 h |
|---|---|---|---|
| `ThresholdBaseline` *(industry standard)* | **No** — missed entirely | — | 0 |
| `SumZScoreBaseline` | Yes | 51.8 h | 293 *(alarm fatigue)* |
| **`PRAHARI`** | **Yes** | **5.5 h** | **0** |

Across 5 random seeds of the data simulator, PRAHARI achieves **100% recall** with **mean 28.4 h lead time** and **average 8.4 false positives** — and those false positives are not noise: they are real compound conditions in other zones, each one a worthwhile investigation.

---

## What's new (the bits we are proud of)

| Contribution | Where to look |
|---|---|
| **Compound Risk Tensor (CRT)** — 4-mode `[zones × hazards × activities × time]` tensor + non-negative CP decomposition for latent compound risk modes | `src/core/compound_risk_tensor.py` |
| **Temporal Hypergraph** — 6 curated hyperedges with k-arity ≥ 3 distilled from real Indian industrial incidents | `src/core/hypergraph.py` |
| **Bayesian Risk Filter** — 4-state recursive HMM over `{Safe, Watch, Elevated, Critical}` | `src/core/risk_engine.py` |
| **Weibull Lead-Time Estimator** — calibrated minutes-to-critical with 90% prediction band | `src/core/risk_engine.py` |
| **Regulatory KG** — OISD / Factory Act 1948 / DGMS rules with BFS citation chain walk | `src/core/regulatory_kg.py` |
| **Multi-Agent Orchestrator** — Sensor / Permit / Pattern-RAG / Regulatory agents with Dempster-Shafer fusion | `src/agents/orchestrator.py` |
| **Geospatial Heatmap** — smoothed 2D Gaussian over zone coordinates | `src/core/geospatial.py` |
| **Reproducible Vizag-style scenario** — calibrated simulator covering 10 zones, 7 hazards, 27+ permits, 12 shifts, 41 work orders | `src/core/data_simulator.py` |

---

## Repository layout

```
prahari/
├── README.md                       <- you are here
├── requirements.txt
├── architecture.md                 <- ASCII + mermaid architecture
├── src/
│   ├── pipeline.py                 <- one-call end-to-end demo
│   ├── core/
│   │   ├── data_simulator.py       <- realistic plant data
│   │   ├── compound_risk_tensor.py <- CRT + non-negative CP
│   │   ├── hypergraph.py           <- temporal hypergraph
│   │   ├── risk_engine.py          <- Bayesian + Weibull
│   │   ├── regulatory_kg.py        <- OISD/FA/DGMS KG
│   │   ├── geospatial.py           <- plant heatmap
│   │   └── evaluation.py           <- baseline detectors
│   └── agents/
│       ├── base.py
│       ├── sensor_agent.py
│       ├── permit_agent.py
│       ├── pattern_agent.py        <- RAG over incident corpus
│       ├── regulatory_agent.py
│       └── orchestrator.py         <- Dempster-Shafer fusion
├── notebooks/
│   └── demo.ipynb                  <- the live demo
├── assets/                         <- exported figures
└── tests/
    └── test_pipeline.py
```

---

## How it works (4-stage pipeline)

```
 sensors + permits + shifts + maintenance + worker counts
                          │
                          ▼
            ┌─────────────────────────────┐
            │  Compound Risk Tensor (4-D)  │   ← latent compound modes via CP
            └────────────┬─────────────────┘
                         │
            ┌────────────▼─────────────┐
            │  Temporal Hypergraph     │   ← 6 incident-derived k-ary edges
            │  Bayesian Filter +       │   ← P(Critical|data), 4-state HMM
            │  Weibull Lead-Time       │   ← minutes-to-critical + 90% PI
            └────────────┬─────────────┘
                         │
            ┌────────────▼──────────────────────────────┐
            │  Multi-Agent Orchestrator                  │
            │   Sensor / Permit / Pattern-RAG / Reg     │
            │   Dempster-Shafer severity fusion          │
            └────────────┬───────────────────────────────┘
                         │
                         ▼
           Audit-grade Action Recommendation
           (state + severity + lead time + citations + playbook)
```

See `architecture.md` for the full diagram.

---

## Running the demo notebook

`notebooks/demo.ipynb` walks through:

1. Simulating a 72-hour plant trace with a Vizag-style compound failure.
2. The "no single sensor fires" visualization.
3. Building the Compound Risk Tensor and CP decomposition.
4. Evaluating compound hyperedges across the plant.
5. The Bayesian filter + Weibull lead-time estimator.
6. A live multi-agent recommendation at three timesteps (Safe → Critical).
7. The geospatial heatmap.
8. Head-to-head evaluation vs single-sensor baselines.
9. Robustness across 5 random seeds.

The notebook runs end-to-end in under 2 minutes on a laptop CPU.

---

## Configuration

The simulator and CRT are configured via dataclasses:

```python
from src.core.data_simulator import SimConfig
from src.core.compound_risk_tensor import CRTConfig

sim = SimConfig(
    duration_hours=72, sample_minutes=5, seed=42,
    inject_compound_incident=True,
    incident_zone="CokeOven_Battery_A",
    incident_start_hour=48.0, incident_ramp_hours=4.0,
)

crt = CRTConfig(window_minutes=30, smoothing_alpha=0.3)
```

Real-world deployment: replace `simulate_sensor_stream / simulate_permits / ...` with adapters for OSIsoft PI, SAP PM, Honeywell PHD, Schneider Permit Vision, or your in-house Kafka topics. The rest of the stack is unchanged.

---

## Extending PRAHARI

* **Add a hyperedge.** Edit `COMPOUND_HYPEREDGES` in `src/core/hypergraph.py`. Each edge specifies its members, weight, rationale, and source incident IDs.
* **Add a regulatory rule.** Edit `REGULATORY_GRAPH` in `src/core/regulatory_kg.py` with citation, trigger keys, required action, penalty class, and cross-references.
* **Plug in an LLM for rationale prose.** Implement the `LLMBackend` protocol in `src/agents/base.py` and pass it to any agent. The decision logic stays deterministic; the LLM only generates natural-language explanations on top.
* **Build a custom dashboard.** All state is exposed through `run_pipeline()` return dict — wire into Streamlit, Dash, or Grafana.

---

## Tests

```bash
pytest tests/ -v
```

The test suite covers tensor construction, hypergraph firings, Bayesian convergence, lead-time monotonicity, and the multi-agent orchestrator on the Vizag-style scenario.

---

## Limitations (we are honest)

* **Simulator in lieu of a real plant trace.** Numbers are calibrated against public DGFASLI / OISD / *The Wire* investigations. A 4-week pilot would replace this with real data.
* **Reg-KG is bootstrap-sized.** Ten rules from a corpus of hundreds. The schema is production-shaped; the gap is structured ingestion of more rules.
* **No LLM in the critical decision path.** This is intentional: safety-critical recommendations must be byte-replayable. LLMs are available *optionally* for rationale prose, not for decisions.
* **CCTV vision is mocked.** Production replaces the worker-count simulator with YOLO-Pose on existing plant cameras.

---

## Roadmap

1. 4-week pilot with a PSU steel plant — calibrate against 90 days of historical data.
2. Reg-KG expansion to full OISD 105/106/118/130/145/194 + Factory Act 1948 Chapters IV–IX + DGMS circulars 2010-2025.
3. YOLO-Pose CCTV channel as an additional activity context.
4. Production SCADA / PI / SAP-PM connectors.
5. Push-channel integration with DGFASLI and DGMS for automated draft incident-prevention filing.

---

## License & contact

Released under the MIT License. See `LICENSE`.

For collaboration, pilot proposals, or technical questions: open a GitHub issue.

---

> *The next fatal industrial incident in India will not be caused by missing data. It will be caused by the absence of intelligence to connect the data we already have. PRAHARI is that intelligence layer.*
