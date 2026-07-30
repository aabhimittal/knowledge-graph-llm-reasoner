# Design: Knowledge Graph + LLM Reasoner for Ops & Robotics

This document describes the target architecture and how the code in this
repository maps onto it. The full system combines the **structural reasoning of
graphs** with the **semantic understanding of LLMs** to build an operational
intelligence platform for a robotics fleet.

The core idea: don't just store logs and metrics — model the *causal
relationships* between deployments, incidents, robots and models, then let an
LLM navigate that graph to explain what happened.

## 1. The knowledge graph — the operational brain

Nodes are entities; edges are relationships; both carry properties.

**Nodes:** `Robot`, `Model`, `Service`, `Deployment`, `Incident`,
`MetricSnapshot`.

**Relationships:** `DEPLOYED_MODEL`, `RUNS_SERVICE`, `RUNNING_ON`,
`AFFECTED_ROBOTS`, `CAUSED_INCIDENT`, `EXPERIENCED_INCIDENT`, `HAS_METRICS`.

Neo4j / Cypher sketch (the schema the code mirrors):

```cypher
(:Robot   {robot_id, fleet_id, hardware_version, last_heartbeat})
(:Model   {model_id, version, framework, accuracy_metrics})
(:Service {service_name, namespace, replica_count, health_status})
(:Deployment {deploy_id, timestamp, rollback_available, deployed_by})
(:Incident {incident_id, severity, start_time, resolution_time, root_cause})

(:Deployment)-[:DEPLOYED_MODEL {rollout_percentage}]->(:Model)
(:Robot)-[:RUNS_SERVICE {cpu_usage, error_rate}]->(:Service)
(:Incident)-[:AFFECTED_ROBOTS {impact_percentage}]->(:Robot)
(:Deployment)-[:CAUSED_INCIDENT {confidence_score, time_delta_seconds}]->(:Incident)
```

**The multi-hop reasoning power.** A single traversal spans several node and
relationship types — e.g. "which model deployment caused increased robot idle
time?" walks `Deployment → Model → Service ← Robot → Incident`. In SQL this is
many joins against a pre-defined schema; in a graph it's one path query.

→ **In code:** `kgreasoner/schema.py` (labels + relationships) and
`kgreasoner/graph.py` (`KnowledgeGraph`, with `recent_deployments`,
`trace_incident_impact`, and `neighborhood` for k-hop expansion). It's a pure
Python property graph, but the labels/relationship names match the Cypher
schema so a Neo4j driver can be dropped in behind the same methods.

## 2. RAG — connecting unstructured ops knowledge

The graph stores structured relationships; post-mortems, runbooks and outage
chat are unstructured. A vector store indexes those documents so the reasoner
can retrieve *similar past situations* and their resolutions. The pipeline is:

1. **Search** similar past incidents by semantic similarity.
2. **Expand** the graph neighbourhood around each retrieved incident.
3. **Augment** the LLM's context with both the unstructured docs and the
   structured graph paths.

→ **In code:** `kgreasoner/memory.py` (`OperationalMemory`, a TF-IDF cosine
store) and `OpsContext.graph_context` for the neighbourhood expansion. A real
deployment would swap in sentence-transformer embeddings + Qdrant behind the
same `ingest` / `search` API.

## 3. Feature engineering (Kubeflow)

A scheduled pipeline turns raw metrics into graph-enriched features:
`extract_robot_metrics → detect_anomalies → enrich_graph`. Anomaly detection is
a z-score test against a historical baseline (3-sigma), and anomalies are linked
back to recent deployments as candidate causes.

→ **In code:** `kgreasoner/stats.py` provides `zscore` and `detect_anomalies`
(the statistical core of the Kubeflow `detect_anomalies` component). The seed
world in `kgreasoner/seed.py` plays the role of the extract + enrich stages by
writing metric series onto the graph.

## 4. The reasoning engine (LLM agent)

The agent doesn't just retrieve — it *reasons about causality* through a
reason–act loop with tools:

| Tool | What it does |
| --- | --- |
| `find_recent_deployments` | deployments in a time window |
| `search_incidents` | incidents matching a symptom |
| `trace_incident_impact` | multi-hop blast-radius analysis |
| `calculate_correlation` | correlation + temporal-causality test |
| `retrieve_similar_incidents` | RAG search for past incidents |

The worked example from the design ("which model deploy caused increased robot
idle time?") runs: find deployments → find idle-time incidents → trace impact →
correlate deployment timing with the spike → confirm temporal causation → pull
a similar past incident → synthesise the answer with recommended actions.

→ **In code:** `kgreasoner/tools.py` (the tool surface) and
`kgreasoner/agent.py` (`GraphReasoningAgent.diagnose_idle_time`, which emits a
`ReasoningResult` with the full trace, root cause, confidence and
recommendations). Causal attribution is `stats.temporal_causality`: it uses
cross-correlation to require the *effect to lag the cause*, which is what
distinguishes the culprit deployment from an unrelated one that shipped in the
same window.

**LLM synthesis.** The graph + statistics produce the grounded facts; the LLM
turns them into an operator-facing explanation. `kgreasoner/llm.py` does this
with **Claude Opus 4.8** (`claude-opus-4-8`) and adaptive thinking, and degrades
to a deterministic template when no credentials are present.

## 5. Visualisation (Grafana)

The design surfaces the causal graph, an impact table, and a fleet-health
heatmap in Grafana, with action buttons (rollback / adjust config / escalate).
This repo focuses on the reasoning core; the `ReasoningResult` is the structured
payload a dashboard or bot would render. (Not yet implemented as a UI.)

## End-to-end query flow

```
User query
  → Agent planning (parse intent, entities, time scope)
  → Graph query: recent changes affecting the fleet
  → Feature lookup: detect the anomaly (idle-time spike)
  → Correlation analysis: score each deployment (Pearson + temporal causality)
  → RAG: retrieve similar past incidents + resolutions
  → LLM synthesis: root cause + confidence + recommended actions
  → (Grafana: causal graph, blast-radius map, action buttons)
```

## What is implemented vs. stubbed

| Component | Status |
| --- | --- |
| Graph schema + multi-hop traversal | ✅ implemented (`graph.py`, `schema.py`) |
| Correlation + temporal causality | ✅ implemented (`stats.py`) |
| Telemetry hygiene (skew, gaps, dupes, tz, flatlines) | ✅ implemented (`timeseries.py`) |
| Guarded attribution + confounder detection | ✅ implemented (`causality.py`) |
| Counterfactual reasoning ("rolled back 1h earlier?") | ✅ implemented (`counterfactual.py`) |
| Predictive deployment risk scoring | ✅ implemented (`risk.py`) |
| Cascading failure / blast-radius propagation | ✅ implemented (`risk.py`) |
| Multi-dimensional impact analysis | ✅ implemented (`counterfactual.py`) |
| Anomaly detection (z-score) | ✅ implemented (`stats.py`) |
| RAG memory (TF-IDF) | ✅ implemented (`memory.py`) |
| Reason–act agent loop | ✅ implemented (`agent.py`, `tools.py`) |
| LLM synthesis (Claude) | ✅ optional (`llm.py`) |
| Neo4j / Qdrant / Kubeflow / Prometheus backends | 🔌 interface-compatible, not wired |
| Grafana dashboards | ⬜ out of scope for this core |

The seams are deliberate: `KnowledgeGraph`, `OperationalMemory` and the LLM
`Synthesizer` are the three places a production system swaps the in-memory demo
implementation for the real backend without touching the reasoning layer.

## 6. Admitting uncertainty (beyond the original design)

The original design assumes the correlation + Granger step yields *the* root
cause. Production does not cooperate, so attribution returns one of four
verdicts instead of always naming a culprit:

| Verdict | Meaning | Action |
| --- | --- | --- |
| `ATTRIBUTED` | one candidate leads with a lagged causal signature | safe to auto-roll-back |
| `CONFOUNDED` | rivals within 0.10 correlation — a bundled change window | escalate / bisect; **never** auto-roll-back |
| `UNATTRIBUTED` | no candidate shows a causal signature | keep investigating |
| `INSUFFICIENT_DATA` | telemetry too sparse or too short to decide | fix observability first |

`ReasoningResult.is_actionable` is true only for `ATTRIBUTED`, so a caller
wiring this to an automated rollback cannot accidentally act on a coin flip.

Guards that downgrade a verdict (never invent one): `effect_precedes_cause`
(anti-causal ordering), `flatline_cause` / `flatline_effect` (stuck sensor),
`sparse_telemetry` (coverage below 50%), `insufficient_overlap` (fewer than 8
time-aligned sample pairs), `no_data`.

One correctness note worth calling out: correlating two metric series by list
position is wrong whenever their sample rates differ, a robot dropped off the
network, or clocks are skewed. `timeseries.align` joins on timestamps within a
tolerance so each compared pair is the same instant.
