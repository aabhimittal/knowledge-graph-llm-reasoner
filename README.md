# Knowledge Graph + LLM Reasoner for Ops & Robotics

A self-contained reference implementation of an operational-intelligence system
that links **robots, services, models, deployments and incidents** into a
knowledge graph and reasons over it to answer questions like:

> *"Which model deployment caused increased robot idle time last week?"*

It combines three ingredients so the answer is both **grounded** and
**explained**:

| Layer | Role | In this repo |
| --- | --- | --- |
| **Knowledge graph** | Fast, deterministic relationship traversal | `kgreasoner.graph` (pure-Python property graph; Neo4j-compatible schema) |
| **Telemetry hygiene** | Clock skew, gaps, duplicates, wedged sensors | `kgreasoner.timeseries` |
| **Statistics** | Correlation + temporal causality | `kgreasoner.stats` |
| **Guarded attribution** | Rival hypotheses, confounder detection | `kgreasoner.causality` |
| **Forward-looking risk** | Pre-flight scoring + cascading blast radius | `kgreasoner.risk` |
| **Counterfactuals** | "What if we'd caught it sooner?" + impact scoring | `kgreasoner.counterfactual` |
| **RAG memory** | Learning from past incidents / runbooks | `kgreasoner.memory` (TF-IDF vector store) |
| **Reasoning agent** | Multi-step causal reasoning loop | `kgreasoner.agent` |
| **LLM synthesis** *(optional)* | Operator-facing natural-language explanation | `kgreasoner.llm` (Claude) |

The design this implements — the Neo4j schema, the multi-hop Cypher queries, the
Kubeflow anomaly-detection stage, the Grafana visualisation, and the agent's
reason-act loop — is described in [`docs/DESIGN.md`](docs/DESIGN.md).

> **Why an in-memory implementation?** The original design references Neo4j,
> Qdrant, Kubeflow, Prometheus and Grafana. This package ships a **runnable,
> dependency-free** version of the core so you can see the reasoning work
> end-to-end today, with the storage/LLM layers behind small interfaces you can
> swap for the real backends.

## Quick start

```bash
git clone https://github.com/aabhimittal/knowledge-graph-llm-reasoner
cd knowledge-graph-llm-reasoner
pip install -e ".[dev]"        # core has zero third-party deps

# Run the built-in warehouse-idle-time scenario:
python -m kgreasoner.cli demo

# Ask your own question:
python -m kgreasoner.cli ask "Why are warehouse robots idling more since yesterday?"
```

Example output (abridged):

```
=== Reasoning trace ===
Thought 3: Trace blast radius of INC-4729.
Action: trace_incident_impact('INC-4729')
Observation: Affected 47 robot(s); candidate deployments: ['DEPLOY-9042'].

Thought 4: Test whether deployment timing explains the spike.
Action: calculate_correlation('DEPLOY-9042', 'INC-4729')
Observation: correlation=0.87, granger_pvalue=0.001, likely_causal=True
...
=== Answer ===
Root cause identified (87% confidence): deployment DEPLOY-9042 of
task_planner_v3.1 caused the idle-time spike in incident INC-4729.
Evidence:
  - Statistical correlation r=0.87
  - Temporal-causality p-value=0.001 (causal)
  - Blast radius: 47 robot(s)
Recommended actions:
  1. Immediate: roll back DEPLOY-9042 (task_planner_v3.1)...
  2. Short-term: lower the path-planning timeout... (worked for PM-INC-3421)
  3. Long-term: add canary deployment testing...
```

## How it works

The agent runs the reason–act loop from the design document over an
`OpsContext` (a graph + a memory store):

1. **Find recent deployments** in the time window (graph query).
2. **Find matching incidents** (e.g. `idle_time_spike`).
3. **Trace each incident's blast radius** back to the models/deployments the
   affected robots were running (multi-hop traversal).
4. **Score each candidate deployment** by correlating its rollout with the
   incident metric and checking the effect *lags* the cause (temporal
   causality) — this is what separates the culprit `task_planner_v3.1` from an
   unrelated deployment in the same window.
5. **Retrieve similar past incidents** from RAG memory to reuse their
   resolutions.

The result is a structured `ReasoningResult` (trace, root cause, confidence,
recommended actions) plus a synthesised answer.

## Built for the cases that actually break attribution

A reasoner that always names a culprit is worse than useless in production —
it will confidently blame the wrong change. These behaviours are the point:

| Situation | What this does |
| --- | --- |
| **Two deployments in one change window** | Returns `CONFOUNDED`, names both rivals, and explicitly refuses to recommend a rollback. Escalates to a human or suggests bisecting. |
| **Metric was already degrading before the deploy** | Disqualifies the candidate (`effect_precedes_cause`) no matter how well it correlates. |
| **Stuck sensor / flatlined signal** | Zero-variance series cannot be evidence; disqualified. |
| **Robot offline, sparse telemetry** | Reports `INSUFFICIENT_DATA` instead of a verdict from four samples. |
| **Different sample rates or clock skew** | Series are aligned on *timestamps*, not list position — the classic source of confident nonsense. |
| **Mixed tz-aware / tz-naive timestamps** | Normalised rather than raising `TypeError` mid-incident. |
| **Circular service dependencies** | Cascade traversal is visited-set guarded; terminates. |

```bash
# Pre-flight: which pending deployment is most likely to hurt, and why?
python -m kgreasoner.cli risk

# DEPLOY-9100: CRITICAL risk (score 1.00)
#   [+0.30] no_canary: no TESTED_ON canary before rollout
#   [+0.25] prerelease_version: MODEL-task_planner_v4.0 version '4.0-beta'
#   [+0.15] family_incident_history: 'task_planner' linked to 1 prior P0/P1: ['INC-3421']
#   [+0.20] no_rollback: rollback_available=False; no escape hatch
#   cascade: ['SVC-navigation'] -> ['SVC-charging', 'SVC-picking'] (127 robots reachable)

# Counterfactual: what would catching it 45 min sooner have been worth?
python -m kgreasoner.cli whatif --minutes 45
# Mitigating 45 min earlier would have prevented 382 robot-idle-minutes
# across 47 robot(s) (37% of total impact), saving ~286.48.
```

Note the **cascading blast radius**: the naive count is "robots running the
failed service", which under-counts. Walking `DEPENDS_ON` inbound picks up
`SVC-charging` and `SVC-picking`, which cannot function without navigation.

Programmatically:

```python
from kgreasoner import GraphReasoningAgent, build_world

result = GraphReasoningAgent(build_world()).diagnose_idle_time("idle time up")
if result.is_actionable:            # verdict == "attributed"
    trigger_rollback(result.root_cause["deploy_id"])
else:
    escalate(result.verdict, result.attribution_reason, result.rival_hypotheses)
```

## Using Claude for synthesis

The graph + statistics do the *grounding*; Claude turns the evidence into a
fluent operator explanation. This is optional:

```bash
pip install -e ".[llm]"
export ANTHROPIC_API_KEY=sk-ant-...      # or `ant auth login`
python -m kgreasoner.cli ask "..." --llm
```

Synthesis uses **Claude Opus 4.8** (`claude-opus-4-8`) with adaptive thinking.
If the SDK or credentials are missing, it transparently falls back to the
deterministic template so nothing breaks.

## Library usage

```python
from kgreasoner import GraphReasoningAgent, build_world

ctx = build_world()                       # populated graph + RAG memory
agent = GraphReasoningAgent(ctx)
result = agent.diagnose_idle_time(
    "Why are warehouse robots experiencing 20% more idle time since yesterday?"
)
print(result.root_cause["deploy_id"])     # DEPLOY-9042
print(result.confidence)                  # 0.87
print(result.answer)
```

Build your own world instead of the demo seed:

```python
from datetime import datetime
from kgreasoner import KnowledgeGraph, OperationalMemory, OpsContext
from kgreasoner.schema import Label, Rel

g = KnowledgeGraph()
g.add_node("ROBOT-1", Label.ROBOT, fleet_id="east")
g.add_node("SVC-nav", Label.SERVICE, service_name="nav")
g.add_edge("ROBOT-1", Rel.RUNS_SERVICE, "SVC-nav")
# ... add models, deployments, incidents, metrics ...

ctx = OpsContext(graph=g, memory=OperationalMemory(), now=datetime.utcnow())
```

## Project layout

```
src/kgreasoner/
├── schema.py         # node/edge types (Neo4j-compatible labels & relationships)
├── graph.py          # in-memory property graph + multi-hop traversal
├── timeseries.py     # telemetry hygiene: skew, gaps, dupes, tz, flatlines
├── stats.py          # Pearson correlation + temporal-causality heuristic
├── causality.py      # guarded attribution + rival-hypothesis ranking
├── risk.py           # pre-flight risk + cascading blast radius
├── counterfactual.py # rollback what-if + multi-dimensional impact
├── memory.py         # TF-IDF RAG vector store
├── tools.py          # the agent's tool surface over graph + memory + stats
├── agent.py          # GraphReasoningAgent: the reason–act loop
├── llm.py            # optional Claude synthesis of the diagnosis
├── seed.py           # synthetic warehouse-idle-time world
└── cli.py            # ask / demo / risk / whatif
tests/                # 106 pytest cases (pure-stdlib, no network)
examples/         # runnable walk-through
docs/DESIGN.md    # the architecture this implements
```

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

## License

MIT — see [LICENSE](LICENSE).
