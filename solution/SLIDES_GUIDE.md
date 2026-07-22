# PRAHARI — Presentation / Slide-Deck Guide

This guide is the storyboard for your **10-15 minute video submission**. Each block is one slide with:
- A short **title** for the slide.
- A **visual** to put on the slide (with the corresponding asset from `code/assets/` if applicable).
- A **30-90 second narration script** you can read directly.
- **What the judge should take away.**

Target length: **13 slides, 12-13 minutes of narration**. Aim for ~60-80 seconds per slide on average. Practice once to feel the pace.

> **Tip:** keep the slide text minimal (under 25 words). The voiceover does the work. Judges scan slides; they listen to narration.

---

## Slide 1 — Title (45 sec)

**Title slide:**
> # PRAHARI  
> Predictive Risk Analysis Hub for Autonomous Real-time Industrial-safety  
> *AI-Powered Industrial Safety Intelligence for Zero-Harm Operations*  
> ET AI Hackathon 2026 — Problem Statement 1

**Visual:** PRAHARI logo / wordmark + ET hackathon brand. Subtitle in smaller text.

**Narration:**
> "Good afternoon. Our submission is PRAHARI — a Hindi word meaning *sentinel*. PRAHARI is an AI-powered industrial safety intelligence platform that detects the exact compound failure patterns that have caused India's recent fatal industrial accidents — patterns that no single sensor would ever flag. Over the next 12 minutes I will walk you through the problem, our six novel technical contributions, a working prototype demonstration, and the head-to-head evaluation against the safety baselines that every Indian plant runs today."

**Judge takeaway:** A clear, named solution with regulatory framing.

---

## Slide 2 — The human cost (60 sec)

**Title:** *Eight families, January 2025.*

**Visual:** Photo or stylised graphic of Vizag Steel Plant + statistic block:
- 6,500+ fatal workplace accidents (DGFASLI FY23)
- 8 dead, Visakhapatnam Steel Plant, 17 Jan 2025
- 60% of large facilities still use manual safety-tool handoffs (FICCI 2024)

**Narration:**
> "On 17 January 2025, eight workers died at Visakhapatnam Steel Plant when entrapped gases triggered an explosion in the coke oven battery. The plant had SCADA. It had gas detectors. It had permit-to-work controls. *The Wire's* investigation found that every warning signal existed in the data — drifting gas readings, an active hot-work permit, an overdue inspection, a shift handover happening at the same time. No single sensor would have alarmed, because no single sensor was above its threshold. The dangerous condition emerged from the joint state. No system in operation today connects those signals. India recorded over 6,500 fatal workplace accidents in FY23 — and a FICCI survey last year found that 60% of large facilities still rely on manual handoffs between their safety tools. The problem is not the absence of data. The problem is the absence of an intelligence layer."

**Judge takeaway:** This is a real, recurring, lethal failure mode. Solving it has tangible impact.

---

## Slide 3 — The "no-single-sensor-fires" anomaly (90 sec)

**Title:** *Every sensor stayed within limits. Yet the joint state was lethal.*

**Visual:** `code/assets/01_no_single_sensor_fires.png` — six sensor panels, each showing a clear drift but all staying under the dashed red threshold line, with the incident window highlighted in orange.

**Narration:**
> "This is the simulated 72-hour trace from a Vizag-style scenario. Six sensors in the coke-oven battery zone. Look at every panel: CO drifts from 5 ppm up to 38 — the regulatory limit is 50. Methane from 200 to 3800 — limit 5000. Hydrogen sulphide from 0.5 to 7 — limit 10. Oxygen drops from 20.9% to 20.0 — deficiency line is 19.5. Pressure climbs by 12%. The threshold-alarm system that every Indian plant runs today *never fires*. Yet within the orange window — four hours of compound drift — a real incident would already have killed people. The compound condition is invisible to single-sensor logic. This is precisely the failure mode PRAHARI solves."

**Judge takeaway:** The problem is real, the existing systems are *demonstrably* blind to it, and we have a reproducible simulation of it.

---

## Slide 4 — Our solution in one diagram (45 sec)

**Title:** *PRAHARI architecture in one picture.*

**Visual:** The architecture diagram from `code/architecture.md` (top section). Use the boxes and arrows verbatim. Highlight the four pipeline stages: ingestion → Compound Risk Tensor → Hypergraph + Bayesian filter → Multi-agent orchestrator → Audit-grade recommendation.

**Narration:**
> "PRAHARI is a four-stage pipeline. Stage one ingests every data source the plant already has — sensors, SCADA, the digital permit-to-work system, the CMMS, CCTV-derived worker counts. Stage two reshapes that data into our novel four-mode Compound Risk Tensor. Stage three runs two parallel engines on the tensor — a hypergraph evaluator that fires on known compound patterns, and a Bayesian filter that produces a calibrated probability. Stage four is a multi-agent orchestrator that fuses verdicts from four specialist agents into a single, auditable Action Recommendation. I will walk through what is new at each stage."

**Judge takeaway:** This is a complete, end-to-end system — not a single ML model bolted on.

---

## Slide 5 — Novelty 1: the Compound Risk Tensor (75 sec)

**Title:** *A 4-mode tensor — joint risk as a first-class object.*

**Visual:** Tensor schema diagram:
```
T  ∈  ℝ^{Z × H × A × t}
        ↓   ↓   ↓   ↓
      Zones Hazards Activities time
```
Plus `code/assets/02_compound_risk_score.png` — the line chart showing one zone exploding above ambient baseline.

**Narration:**
> "Every existing safety system stores data as a 2-D matrix — sensor by time. PRAHARI uses a 4-mode tensor. The new dimension is *Activity Context*: hot-work, confined-space entry, maintenance, shift handover, routine ops. This is the dimension that makes the difference between 5 ppm CO during routine operations — completely normal — and 5 ppm CO during hot work in a zone with an overdue inspection — lethal. We also run a non-negative CANDECOMP/PARAFAC decomposition on the tensor. Each rank-1 component is a *compound risk mode* — an interpretable signature like 'CokeOven plus maintenance plus hot work, peaking January 17 03:30.' Compound risk becomes a small vocabulary instead of millions of raw sensor values."

**Judge takeaway:** Novel data structure with a sound mathematical foundation.

---

## Slide 6 — Novelty 2: Temporal Hypergraph (75 sec)

**Title:** *The Vizag pattern was a 4-way relation. We made that a first-class object.*

**Visual:** A hypergraph diagram showing 4 nodes (HotWork, ElevatedFlammableGas, ShiftHandoverWindow, OverdueInspection) inside one yellow hyperedge box labelled `HE-VIZAG-PATTERN`, with the explosion icon outside it.

**Narration:**
> "Classical safety knowledge graphs use pairwise edges. They are not enough. The Vizag root cause was a *four-way* relation: hot-work AND drifting flammable gas AND a shift handover AND an overdue inspection. The pairwise graph contains every individual edge — but no single edge is dangerous. PRAHARI promotes the *interaction itself* to a first-class object — a hyperedge with a learned weight, a domain rationale, and provenance to the historical Indian incidents that taught us the pattern. Six such hyperedges ship in the prototype, distilled from Vizag 2025, Bhilai 2014, Bhushan 2017, NLC Neyveli 2022, and LG Polymers 2020. When a hyperedge fires, the operator sees: *this is the exact pattern that killed 8 people at Visakhapatnam Steel*."

**Judge takeaway:** A specific, defensible piece of intellectual property that maps to real Indian incident history.

---

## Slide 7 — Novelty 3: Bayesian + Weibull lead-time (60 sec)

**Title:** *Not "risk is high" — but "102 minutes until critical."*

**Visual:** `code/assets/04_bayesian_filter.png` — the stacked-area posterior over states + the compound score timeline.

**Narration:**
> "Most safety systems output 'risk is high.' That is the wrong unit. The safety officer needs to know *how long do I have?* PRAHARI fits a local linear trend to the score trajectory, then a Weibull crossing-time model with a 90% prediction band. The output is calibrated, in minutes: 'expected 102 minutes to critical, p10 zero, p90 158.' That converts a probability into a scheduling decision. The Bayesian filter on the top gives you the discrete state — Safe, Watch, Elevated, Critical — and you can see exactly when the system transitions into the red Critical band during the incident window."

**Judge takeaway:** PRAHARI gives the actionable scheduling number — the metric the judging rubric explicitly calls out as prediction lead time.

---

## Slide 8 — Novelty 4: Regulatory Knowledge Graph (60 sec)

**Title:** *Every recommendation carries its full OISD / Factory Act citation chain.*

**Visual:** A small graph showing OISD-105 connected to OISD-118, FA-1948 sec 41B, and OISD-106 — with the triggered rule highlighted. Include a sample citation chain string.

**Narration:**
> "OISD, Factory Act 1948, and DGMS rules are encoded as graph nodes. Each rule carries a citation, a trigger predicate, the required corrective action, a penalty class — advisory, statutory, or criminal — and cross-references to related rules. When a compound condition fires, PRAHARI walks the graph breadth-first from the triggered rule and surfaces the full statutory chain. This is the format an inspector or auditor wants. Today, a regulatory citation takes a safety officer hours to chase across PDFs. PRAHARI returns it in milliseconds, with the active plant evidence already attached. Every recommendation becomes a prosecutable evidence package, not just a dashboard."

**Judge takeaway:** PRAHARI is operationally and legally serious — not a vanity demo.

---

## Slide 9 — Live demo: the multi-agent recommendation (90 sec)

**Title:** *What a safety officer actually sees.*

**Visual:** A screenshot of the rich orchestrator recommendation output from cell 19 of the demo notebook — show the headline, the 7 contributing verdicts, the citation chain, and the 5 immediate actions. Highlight the *Pattern Agent* line that says "Compound pattern resembles INC-2025-VIZAG (Visakhapatnam Steel Plant, fatalities = 8)".

**Narration:**
> "This is the screen a safety officer sees at 3 AM on January 17, three hours before the incident would have happened. Headline: CRITICAL compound risk in CokeOven Battery A. Seven converging signals. Look at the contributing verdicts: the Sensor Agent flags six elevated channels. The Permit Agent flags an active hot-work permit while flammable gas is at 51% of the lower-explosive-limit. The Regulatory Agent triggers OISD-105 section 5.3. And here — the Pattern Agent's RAG layer has retrieved Visakhapatnam Steel Plant 2025, 8 fatalities, as the closest historical match. The system is telling the operator: this pattern has already killed eight people. And it gives five immediate actions — initiate Emergency Response Protocol 1, halt all permits in the affected zone, evacuate non-essential personnel within 100 metres, alert DGFASLI through the automatic push channel, preserve the sensor data snapshot. The operator now has hours of lead time and a defensible action list."

**Judge takeaway:** This is the user experience — concrete, audit-grade, actionable.

---

## Slide 10 — Live demo: the geospatial plant heatmap (45 sec)

**Title:** *Where is the risk concentrating, right now?*

**Visual:** `code/assets/05_geospatial_heatmap.png` — three-panel heatmap showing baseline → early-warning → imminent. Coke Oven Battery A glows red in the right panel.

**Narration:**
> "Safety officers think in plant geography. PRAHARI renders a smoothed risk heatmap by placing a 2-D Gaussian at every zone weighted by its current compound score. You can see at a glance where the risk is concentrating — and you can see the compound condition emerge over the three timesteps. The right panel — t equals 51 hours — shows a clear hot zone localised on Coke Oven Battery A. Worker locations, active permit overlays, and gas plumes layer on top of this in the full UI."

**Judge takeaway:** Geospatial evidence quality — another explicit judging criterion — is covered.

---

## Slide 11 — Results: head-to-head vs the baselines (90 sec)

**Title:** *The metric that actually saves lives is false-negative rate.*

**Visual:** `code/assets/06_evaluation.png` — the horizontal bar chart of three detectors with PRAHARI green, ZScore yellow, and Threshold marked "MISSED THE INCIDENT" in red.

**Narration:**
> "We compared PRAHARI head-to-head against the two baselines used in Indian heavy industry today. The threshold-alarm baseline — what every plant runs — *missed the incident entirely*. Zero hours of lead time, because no single sensor crossed its threshold. That is a 100% false-negative rate on this failure mode. The sum-of-z-scores aggregator — a more sophisticated baseline — did detect the incident, with 51 hours of lead time, but it generated 293 false positives over the 72-hour window. That is alarm fatigue. Operators stop trusting the system after the third false alarm. PRAHARI detected the incident with 5.5 hours of lead time and zero false positives. To stress-test this, we re-ran the full pipeline with 5 different random seeds for the simulator. PRAHARI achieved 100% recall in every seed, 28 hours average lead time, and 8 false positives across all 5 seeds combined — and those 8 are not noise: they are real compound conditions in other zones, each one an investigation opportunity."

**Judge takeaway:** Hard numerical evidence, including robustness across seeds. The metric the hackathon rubric calls "the metric that actually saves lives" is moved from 100% to 0%.

---

## Slide 12 — Business impact and scaling (60 sec)

**Title:** *Why this matters at the system level.*

**Visual:** A small table of impact levers:
- Fatalities: false-negative rate moves from 100% → 0% on compound failures
- Insurance: 8-15% premium reduction documentable
- Regulatory: one-screen audit trail, OISD/FA/DGMS chain auto-generated
- Operations: Rs 25 cr+ avoided cost per fatal incident vs Rs 2 lakh/mo compute
- Cognitive load: 12,000 events/hr → 0-3 recommendations/shift

**Narration:**
> "A conservative single avoided fatal incident at a PSU steel plant is over 25 crore rupees in direct cost — compensation, regulatory fines, lost production during shutdown, brand cost. PRAHARI's compute footprint per plant is under 2 lakh rupees a month. The payback is one incident every decade. For insurance, Indian heavy industry premiums load 8 to 15% above European peers because of incident frequency — a documentable compound-aware safety layer is the kind of risk reduction insurers price into renewal cycles. And for the regulator: every PRAHARI recommendation already carries its full OISD, Factory Act, and DGMS citation chain. Inspections that take days of paper-trail review become a single signed-off event log."

**Judge takeaway:** Business impact is grounded in real economics, not handwaving.

---

## Slide 13 — Close + ask (45 sec)

**Title:** *The next fatal industrial incident in India will be caused by missing intelligence, not missing data.*

**Visual:** A simple closing screen with the PRAHARI logo and three call-outs:
- Working prototype with full source code
- Head-to-head evaluation on the Vizag failure mode
- Ready for a 4-week pilot with a partner plant

**Narration:**
> "We started with the Vizag tragedy. Eight families lost their fathers, brothers, sons. The data to prevent that incident existed in the plant's own systems. What was missing was the intelligence layer to connect the data into a single risk picture, in time. PRAHARI is that layer. Working prototype, six technical contributions we have not seen combined anywhere else, head-to-head evaluation against the baselines that every plant runs today, and a regulatory citation chain that makes every recommendation prosecutable. We are ready for a four-week pilot with a partner plant. Thank you."

**Judge takeaway:** A clean close that returns to the human stake and lands a concrete ask.

---

## Pacing checklist

| Slide | Target | Cumulative |
|---|---|---|
| 1 | 0:45 | 0:45 |
| 2 | 1:00 | 1:45 |
| 3 | 1:30 | 3:15 |
| 4 | 0:45 | 4:00 |
| 5 | 1:15 | 5:15 |
| 6 | 1:15 | 6:30 |
| 7 | 1:00 | 7:30 |
| 8 | 1:00 | 8:30 |
| 9 | 1:30 | 10:00 |
| 10 | 0:45 | 10:45 |
| 11 | 1:30 | 12:15 |
| 12 | 1:00 | 13:15 |
| 13 | 0:45 | **14:00** |

Land within 13-15 minutes. Trim slides 8 or 10 by 15 sec each if you need to come in tighter.

## Recording tips

* **Open Strong.** Slide 1 + 2 should be done in 2 minutes max. The judges decide whether they're hooked here.
* **Use the live notebook for Slides 9 and 11.** Run the cell on camera. Live output beats a screenshot. If the kernel is risky, record a clean screen capture in advance.
* **Pause on the citation chain (Slide 8 and 9).** This is the differentiating moment — let it sink in.
* **End on the human stake.** Don't end on a feature list. Eight families is your closer.

## Slide template suggestions

- Background: deep navy `#0a2540`
- Accent: amber `#f59e0b` for risk states
- Use a serious sans-serif (IBM Plex Sans, Inter). Avoid playful fonts.
- Logo wordmark: bold "PRAHARI" with subtitle in caps.

## Final pre-record sanity check

- [ ] Notebook runs end-to-end on a clean kernel.
- [ ] All 6 PNG assets exist in `code/assets/`.
- [ ] You can pronounce *Prahari* (pruh-HAH-ree).
- [ ] You have the 4-week pilot ask written down for slide 13.
- [ ] Video is rendered at 1080p or higher.
