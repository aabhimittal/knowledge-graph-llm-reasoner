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
| **Statistics** | Causal attribution (correlation + temporal causality) | `kgreasoner.stats` |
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
├── schema.py     # node/edge types (Neo4j-compatible labels & relationships)
├── graph.py      # in-memory property graph + multi-hop traversal
├── stats.py      # Pearson correlation + temporal-causality heuristic
├── memory.py     # TF-IDF RAG vector store
├── tools.py      # the agent's tool surface over graph + memory + stats
├── agent.py      # GraphReasoningAgent: the reason–act loop
├── llm.py        # optional Claude synthesis of the diagnosis
├── seed.py       # synthetic warehouse-idle-time world
└── cli.py        # `kgreasoner ask` / `kgreasoner demo`
tests/            # pytest suite (pure-stdlib, no network)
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
