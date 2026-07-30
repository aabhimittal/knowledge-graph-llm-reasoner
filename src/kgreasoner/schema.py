"""Graph schema for the operational knowledge graph.

This mirrors the Neo4j schema sketched in the design document, but expressed
as plain Python dataclasses so the whole system runs with no external database.
The node/relationship *names* are kept identical to the Cypher schema so a real
Neo4j backend can be dropped in later without changing the reasoning layer.

Node labels:   Robot, Model, Service, Deployment, Incident, MetricSnapshot
Relationships: DEPLOYED_MODEL, RUNS_SERVICE, RUNNING_ON, AFFECTED_ROBOTS,
               CAUSED_INCIDENT, EXPERIENCED_INCIDENT, HAS_METRICS
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict


class Label(str, Enum):
    """Node labels (entities)."""

    ROBOT = "Robot"
    MODEL = "Model"
    SERVICE = "Service"
    DEPLOYMENT = "Deployment"
    INCIDENT = "Incident"
    METRIC_SNAPSHOT = "MetricSnapshot"
    CANARY_ROBOT = "CanaryRobot"


class Rel(str, Enum):
    """Relationship (edge) types."""

    DEPLOYED_MODEL = "DEPLOYED_MODEL"
    RUNS_SERVICE = "RUNS_SERVICE"
    RUNNING_ON = "RUNNING_ON"
    AFFECTED_ROBOTS = "AFFECTED_ROBOTS"
    CAUSED_INCIDENT = "CAUSED_INCIDENT"
    EXPERIENCED_INCIDENT = "EXPERIENCED_INCIDENT"
    HAS_METRICS = "HAS_METRICS"
    # A service requires another service to function. Used to propagate the
    # blast radius of a failure through the dependency chain.
    DEPENDS_ON = "DEPENDS_ON"
    # A deployment was validated on a canary robot before fleet-wide rollout.
    TESTED_ON = "TESTED_ON"


@dataclass
class Node:
    """A graph node: an id, a label, and a free-form property bag."""

    id: str
    label: Label
    props: Dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        return self.props[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.props.get(key, default)


@dataclass
class Edge:
    """A directed relationship between two nodes with its own properties."""

    src: str
    rel: Rel
    dst: str
    props: Dict[str, Any] = field(default_factory=dict)
