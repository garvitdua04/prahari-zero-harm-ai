# PRAHARI — Architecture

## High-level system view

```
        +-------------------------------------------------------------+
        |                    Heterogeneous Data Sources               |
        |  IoT sensors | SCADA | Digital PTW | CMMS | CCTV | HR shift |
        +--------------------------+----------------------------------+
                                   |
                                   v
                    +--------------+---------------+
                    |  Ingestion + Temporal Align  |
                    |   (5-min sensor windows,      |
                    |    permit/CMMS/shift events)  |
                    +--------------+---------------+
                                   |
                                   v
            +======================+========================+
            |        Compound Risk Tensor (CRT)             |
            |    T  in  R^{Zones x Hazards x Activities x t} |
            |          interaction kernel K(h, a)            |
            +========+================================+======+
                     |                                |
                     v                                v
      +--------------+------------+       +-----------+--------------+
      |  Non-negative CP          |       |  Temporal Hypergraph     |
      |  decomposition            |       |  (6 k>=3 hyperedges      |
      |  -> latent compound modes |       |   from real incidents)   |
      +--------------+------------+       +-----------+--------------+
                     |                                |
                     +--------+----------+------------+
                              |          |
                              v          v
                +-------------+----------+-------------+
                |  Bayesian 4-state HMM (Safe/Watch/   |
                |  Elevated/Critical)                  |
                |  Weibull lead-time estimator         |
                |  with 90% prediction band            |
                +-------------+------------------------+
                              |
                              v
        +---------------------+---------------------------+
        |       Multi-Agent Orchestrator                  |
        |                                                  |
        |   +---------+ +---------+ +---------+ +---------+|
        |   | Sensor  | | Permit  | | Pattern | |Regulatory|
        |   | Agent   | | Agent   | | Agent   | | Agent    |
        |   |         | |         | | (RAG)   | | (Reg-KG) |
        |   +----+----+ +----+----+ +----+----+ +----+----+|
        |        |           |           |           |     |
        |        +-----------+-----+-----+-----------+     |
        |                          |                       |
        |          Dempster-Shafer fusion                  |
        +--------------------------+-----------------------+
                                   |
                                   v
                +------------------+-----------------+
                |  Audit-grade Action Recommendation |
                |  - state + severity + lead-time    |
                |  - verdict-by-verdict rationale    |
                |  - full citation chain (BFS Reg-KG)|
                |  - 5-step OISD-aligned playbook    |
                +------------------+-----------------+
                                   |
            +----------------------+--------------------+
            |                                            |
            v                                            v
   +--------+-----------+                  +-------------+--------+
   | Geospatial heatmap |                  |  Alert routing       |
   | + role dashboards  |                  |  - DGFASLI/DGMS push |
   |                    |                  |  - SOAR action       |
   |                    |                  |  - Operator handoff  |
   +--------------------+                  +----------------------+
```

## Mermaid version (for slides)

```mermaid
flowchart TB
    A[IoT sensors / SCADA / PTW / CMMS / CCTV / Shifts] --> B[Stream ingestion]
    B --> C[Compound Risk Tensor<br/>Z x H x A x t]
    C --> D[Non-neg CP decomp<br/>latent modes]
    C --> E[Temporal Hypergraph<br/>6 hyperedges]
    D --> F[Bayesian + Weibull engine]
    E --> F
    F --> G[Orchestrator]
    G --> G1[Sensor Agent]
    G --> G2[Permit Agent]
    G --> G3[Pattern RAG Agent]
    G --> G4[Regulatory Agent]
    G1 & G2 & G3 & G4 --> H[Dempster-Shafer fusion]
    H --> I[Audit-grade Action Recommendation]
    I --> J[Geospatial heatmap + dashboards]
    I --> K[DGFASLI / DGMS / SOAR routing]
```

## Data flow per 5-minute window

1. **Ingestion** pulls the latest sensor reading per (zone, hazard), checks for new permit events, refreshes CMMS status, and reads shift roster.
2. The **CRT** is updated incrementally — only the latest time slice changes.
3. The **hypergraph evaluator** runs predicates against the snapshot. Cost: O(|hyperedges| * |zones|) per window.
4. The **Bayesian filter** propagates the previous posterior through the transition matrix and updates with the new (score, hyperedge-count) observation per zone.
5. The **Weibull estimator** fits a local linear trend to the last 6 windows and reports expected minutes-to-critical.
6. Whenever any zone's critical probability exceeds 0.4 OR any hyperedge fires, the **Orchestrator** runs all four agents and emits a Recommendation.

## Throughput & cost

* A 1000-zone plant with 50 hazards, 10 activities, 5-min windows: tensor of size ~1.5 M cells per window. Float32 sparse storage: < 6 MB per window.
* CP decomposition is rerun **daily**, not per window. Power-iteration cost: O(rank * iterations * tensor_size). For rank=4, 40 iterations, our prototype: ~600 ms on a laptop CPU for the 10-zone × 7-hazard × 5-activity × 144-window tensor.
* Hyperedge evaluation per window: < 5 ms.
* Per-zone Bayesian step: < 1 ms.
* Full Orchestrator run per zone alert: ~80 ms (RAG dominates).

End-to-end: a 1000-zone plant with one alert per shift is comfortably served by a single 4-core node.
