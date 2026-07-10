"""Knowledge Graph + LLM Reasoner for Ops & Robotics.

A self-contained reference implementation of a system that links robots,
services, models, deployments and incidents into a knowledge graph and reasons
over it — combining structured graph traversal, statistical causal attribution
and RAG retrieval — to answer operational questions like "which model
deployment caused increased robot idle time?".

See the README for architecture and the design it is based on.
"""

from .agent import GraphReasoningAgent, ReasoningResult, ReasoningStep
from .graph import KnowledgeGraph
from .memory import OperationalMemory
from .schema import Label, Rel
from .seed import build_world
from .tools import OpsContext

__all__ = [
    "GraphReasoningAgent",
    "ReasoningResult",
    "ReasoningStep",
    "KnowledgeGraph",
    "OperationalMemory",
    "OpsContext",
    "Label",
    "Rel",
    "build_world",
]

__version__ = "0.1.0"
