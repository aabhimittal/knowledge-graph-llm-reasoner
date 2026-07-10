"""In-memory knowledge graph with multi-hop traversal.

The design document leans on Neo4j/Cypher for structured relationship
traversal. This module provides an equivalent, dependency-free implementation:
an adjacency-list graph that supports the same conceptual queries (find recent
deployments, trace incident impact, k-hop neighbourhoods) that the LLM agent's
tools rely on.

The public surface is intentionally small and backend-agnostic so a real Neo4j
driver could implement the same methods.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .schema import Edge, Label, Node, Rel


class KnowledgeGraph:
    """A small directed property graph for operational entities."""

    def __init__(self) -> None:
        self._nodes: Dict[str, Node] = {}
        self._out: Dict[str, List[Edge]] = defaultdict(list)
        self._in: Dict[str, List[Edge]] = defaultdict(list)
        # Time-series metrics keyed by (entity_id, metric_name) -> list of
        # (timestamp, value). Kept separate from node props because they grow
        # unbounded and are queried differently.
        self._metrics: Dict[Tuple[str, str], List[Tuple[datetime, float]]] = defaultdict(list)

    # -- mutation -----------------------------------------------------------

    def add_node(self, node_id: str, label: Label, **props: Any) -> Node:
        node = Node(id=node_id, label=label, props=dict(props))
        self._nodes[node_id] = node
        return node

    def add_edge(self, src: str, rel: Rel, dst: str, **props: Any) -> Edge:
        if src not in self._nodes:
            raise KeyError(f"unknown source node: {src!r}")
        if dst not in self._nodes:
            raise KeyError(f"unknown destination node: {dst!r}")
        edge = Edge(src=src, rel=rel, dst=dst, props=dict(props))
        self._out[src].append(edge)
        self._in[dst].append(edge)
        return edge

    def add_metric(self, entity_id: str, metric: str, ts: datetime, value: float) -> None:
        self._metrics[(entity_id, metric)].append((ts, float(value)))

    def add_metric_series(
        self, entity_id: str, metric: str, series: Iterable[Tuple[datetime, float]]
    ) -> None:
        for ts, value in series:
            self.add_metric(entity_id, metric, ts, value)

    # -- lookups ------------------------------------------------------------

    def node(self, node_id: str) -> Node:
        return self._nodes[node_id]

    def has_node(self, node_id: str) -> bool:
        return node_id in self._nodes

    def nodes(self, label: Optional[Label] = None) -> List[Node]:
        if label is None:
            return list(self._nodes.values())
        return [n for n in self._nodes.values() if n.label == label]

    def metric_series(self, entity_id: str, metric: str) -> List[Tuple[datetime, float]]:
        return sorted(self._metrics.get((entity_id, metric), []))

    def metric_values(self, entity_id: str, metric: str) -> List[float]:
        return [v for _, v in self.metric_series(entity_id, metric)]

    # -- traversal ----------------------------------------------------------

    def neighbors(
        self,
        node_id: str,
        rel: Optional[Rel] = None,
        direction: str = "out",
    ) -> List[Tuple[Edge, Node]]:
        """Return (edge, node) pairs adjacent to ``node_id``.

        direction: "out" (default), "in", or "both".
        """
        edges: List[Edge] = []
        if direction in ("out", "both"):
            edges.extend(self._out.get(node_id, []))
        if direction in ("in", "both"):
            edges.extend(self._in.get(node_id, []))
        result = []
        for e in edges:
            if rel is not None and e.rel != rel:
                continue
            other = e.dst if e.src == node_id else e.src
            result.append((e, self._nodes[other]))
        return result

    def neighborhood(self, node_id: str, max_hops: int = 3) -> List[List[Edge]]:
        """Return simple paths (as edge lists) within ``max_hops`` of a node.

        This is the dependency-free equivalent of the Cypher
        ``MATCH path = (i)-[*1..3]-(n)`` neighbourhood expansion used for RAG
        graph context.
        """
        paths: List[List[Edge]] = []
        stack: List[Tuple[str, List[Edge], set]] = [(node_id, [], {node_id})]
        while stack:
            current, path, visited = stack.pop()
            if len(path) >= max_hops:
                continue
            for edge, nbr in self.neighbors(current, direction="both"):
                if nbr.id in visited:
                    continue
                new_path = path + [edge]
                paths.append(new_path)
                stack.append((nbr.id, new_path, visited | {nbr.id}))
        return paths

    # -- domain queries -----------------------------------------------------

    def recent_deployments(
        self, within_hours: float, now: Optional[datetime] = None
    ) -> List[Node]:
        """Deployments whose ``timestamp`` falls within ``within_hours`` of now.

        Equivalent to ``MATCH (d:Deployment) WHERE d.timestamp > datetime() -
        duration({hours: N})``.
        """
        now = now or datetime.utcnow()
        cutoff = now - timedelta(hours=within_hours)
        out = [
            d
            for d in self.nodes(Label.DEPLOYMENT)
            if isinstance(d.get("timestamp"), datetime) and d["timestamp"] > cutoff
        ]
        return sorted(out, key=lambda d: d["timestamp"], reverse=True)

    def incidents(
        self,
        incident_type: Optional[str] = None,
        since: Optional[datetime] = None,
    ) -> List[Node]:
        out = []
        for i in self.nodes(Label.INCIDENT):
            if incident_type is not None and i.get("type") != incident_type:
                continue
            if since is not None and (
                not isinstance(i.get("start_time"), datetime) or i["start_time"] < since
            ):
                continue
            out.append(i)
        return sorted(out, key=lambda i: i.get("start_time") or datetime.min, reverse=True)

    def trace_incident_impact(self, incident_id: str) -> Dict[str, Any]:
        """Multi-hop impact analysis for an incident.

        Follows AFFECTED_ROBOTS to the robots, then back through the model /
        deployment that those robots were running, mirroring the ``trace_impact``
        Cypher query in the design document.
        """
        if incident_id not in self._nodes:
            raise KeyError(incident_id)
        incident = self._nodes[incident_id]
        robots = [n for _, n in self.neighbors(incident_id, Rel.AFFECTED_ROBOTS, "out")]

        models: Dict[str, Node] = {}
        deployments: Dict[str, Node] = {}
        for robot in robots:
            for _, svc in self.neighbors(robot.id, Rel.RUNS_SERVICE, "out"):
                for _, model in self.neighbors(svc.id, Rel.RUNNING_ON, "in"):
                    if model.label == Label.MODEL:
                        models[model.id] = model
                        for _, dep in self.neighbors(model.id, Rel.DEPLOYED_MODEL, "in"):
                            deployments[dep.id] = dep
        return {
            "incident": incident,
            "affected_robots": robots,
            "models": list(models.values()),
            "deployments": list(deployments.values()),
        }
