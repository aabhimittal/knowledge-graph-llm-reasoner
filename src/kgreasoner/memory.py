"""RAG-style semantic memory over unstructured ops knowledge.

The design document uses HuggingFace embeddings + Qdrant to store incident
post-mortems and runbooks. To keep the package self-contained we implement an
in-memory TF-IDF vector store with cosine search — deterministic, dependency
free, and with the length/idf normalisation that makes retrieval actually
discriminate (rare, informative tokens like "spike" or "timeout" outweigh
common ones like "time").

Swapping in real sentence-transformer embeddings + Qdrant later only requires
reimplementing the vectorisation while keeping the ``ingest`` / ``search`` API.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Very small stop-word list; enough to stop common words from dominating.
_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
    "was", "is", "are", "were", "by", "at", "as", "it", "this", "that",
}


def _tokens(text: str) -> List[str]:
    # Split on any non-alphanumeric run so identifiers like ``task_planner_v3.1``
    # tokenise into ``task``, ``planner``, ``v3``, ``1`` — letting a natural
    # "task planner" query match model-id style text.
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


@dataclass
class Document:
    id: str
    text: str
    tf: Counter  # sublinear term frequencies
    payload: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    id: str
    score: float
    text: str
    payload: Dict[str, Any]


def _sublinear_tf(tokens: List[str]) -> Counter:
    """1 + log(count) term weighting to damp repeated tokens."""
    counts = Counter(tokens)
    return Counter({t: 1.0 + math.log(c) for t, c in counts.items()})


class OperationalMemory:
    """In-memory TF-IDF vector store for post-mortems, runbooks and chat logs."""

    def __init__(self) -> None:
        self._docs: Dict[str, Document] = {}
        self._df: Counter = Counter()  # document frequency per token

    def ingest(self, doc_id: str, text: str, **payload: Any) -> Document:
        """Store a document, keyed by ``doc_id``."""
        if doc_id in self._docs:  # replacing: undo the old doc's df contribution
            for tok in self._docs[doc_id].tf:
                self._df[tok] -= 1
        toks = _tokens(text)
        doc = Document(id=doc_id, text=text, tf=_sublinear_tf(toks), payload=dict(payload))
        self._docs[doc_id] = doc
        for tok in doc.tf:
            self._df[tok] += 1
        return doc

    def get(self, doc_id: str) -> Optional[Document]:
        return self._docs.get(doc_id)

    def __len__(self) -> int:
        return len(self._docs)

    def _idf(self, token: str) -> float:
        n = len(self._docs)
        # Smoothed idf, always >= 0.
        return math.log((1 + n) / (1 + self._df.get(token, 0))) + 1.0

    def _tfidf(self, tf: Counter) -> Dict[str, float]:
        return {t: w * self._idf(t) for t, w in tf.items()}

    @staticmethod
    def _cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        # iterate the smaller vector
        small, large = (a, b) if len(a) <= len(b) else (b, a)
        dot = sum(w * large.get(t, 0.0) for t, w in small.items())
        na = math.sqrt(sum(w * w for w in a.values()))
        nb = math.sqrt(sum(w * w for w in b.values()))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    def search(self, query: str, limit: int = 5) -> List[SearchHit]:
        """Return the ``limit`` most similar documents to ``query``."""
        qvec = self._tfidf(_sublinear_tf(_tokens(query)))
        scored: List[Tuple[float, Document]] = [
            (self._cosine(qvec, self._tfidf(d.tf)), d) for d in self._docs.values()
        ]
        scored.sort(key=lambda s: (s[0], s[1].id), reverse=True)
        return [
            SearchHit(id=d.id, score=score, text=d.text, payload=d.payload)
            for score, d in scored[:limit]
        ]
