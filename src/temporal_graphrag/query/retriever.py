"""Retrieval per query type: vector search, path search, timelines, contradictions, hubs."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from temporal_graphrag.config import DEFAULT_CONFIG, GraphRAGConfig
from temporal_graphrag.embeddings import Embedder
from temporal_graphrag.models import ChunkHit, Contradiction, Entity, PathStep, Relation
from temporal_graphrag.query.classifier import QueryType
from temporal_graphrag.store import GraphStore
from temporal_graphrag.vectors import VectorStore

logger = logging.getLogger(__name__)


def _day(rel: Relation) -> str:
    start = rel.valid_from.strftime("%Y-%m-%d")
    end = rel.valid_until.strftime("%Y-%m-%d") if rel.valid_until else "now"
    return f"{start} .. {end}"


@dataclass
class Retrieval:
    """Everything a query type gathered from the graph and the vector index."""

    query_type: QueryType
    entities: list[Entity] = field(default_factory=list)
    chunks: list[ChunkHit] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    paths: list[list[PathStep]] = field(default_factory=list)
    timeline: list[Relation] = field(default_factory=list)
    contradictions: list[Contradiction] = field(default_factory=list)
    hubs: list[tuple[str, int]] = field(default_factory=list)
    components: list[list[str]] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict)

    def name(self, entity_id: str) -> str:
        return self.names.get(entity_id, entity_id)

    def describe(self, rel: Relation) -> str:
        return f"{self.name(rel.subject_id)} --{rel.predicate}--> {self.name(rel.object_id)}"

    def describe_path(self, path: list[PathStep]) -> str:
        parts = [self.name(path[0].from_id)] if path else []
        for step in path:
            rel = step.relation
            arrow = f"--{rel.predicate}-->" if rel.subject_id == step.from_id else (
                f"<--{rel.predicate}--"
            )
            parts.append(f"{arrow} {self.name(step.to_id)}")
        return " ".join(parts)

    def sources(self) -> list[str]:
        """Distinct note paths / relation sources referenced in the context."""
        seen: list[str] = []
        candidates: list[str] = []
        for hit in self.chunks:
            candidates.append(str(hit.metadata.get("source_path") or hit.metadata.get("title", "")))
        rels: list[Relation] = [*self.relations, *self.timeline]
        rels += [s.relation for p in self.paths for s in p]
        rels += [r for c in self.contradictions for r in (c.relation_a, c.relation_b)]
        candidates += [r.source for r in rels]
        for src in candidates:
            if src and src not in seen:
                seen.append(src)
        return seen

    def reasoning_path(self) -> list[str]:
        if self.paths:
            return [self.describe_path(self.paths[0])]
        if self.timeline:
            return [f"[{_day(r)}] {self.describe(r)}" for r in self.timeline[:10]]
        if self.contradictions:
            return [
                f"{c.kind}: {self.describe(c.relation_a)} | {self.describe(c.relation_b)}"
                for c in self.contradictions[:10]
            ]
        return []

    def to_context(self, max_chunks: int = 8, max_chunk_chars: int = 500) -> str:
        parts: list[str] = []
        if self.chunks:
            parts.append("[Notes]")
            for i, hit in enumerate(self.chunks[:max_chunks], 1):
                src = hit.metadata.get("source_path") or hit.metadata.get("title") or "unknown"
                text = re.sub(r"\s+", " ", hit.content)[:max_chunk_chars]
                parts.append(f"{i}. ({src}) {text}")
        if self.paths:
            parts.append("\n[Graph paths]")
            for i, path in enumerate(self.paths, 1):
                parts.append(f"{i}. {self.describe_path(path)}")
        if self.relations:
            parts.append("\n[Relations]")
            for rel in self.relations[:20]:
                parts.append(f"- {self.describe(rel)} (valid {_day(rel)}, source: {rel.source})")
        if self.timeline:
            parts.append("\n[Timeline, oldest first]")
            for rel in self.timeline[:30]:
                parts.append(f"- [{_day(rel)}] {self.describe(rel)} (source: {rel.source})")
        if self.contradictions:
            parts.append("\n[Differing statements on the same pair]")
            for c in self.contradictions[:15]:
                a, b = c.relation_a, c.relation_b
                parts.append(f"- {c.kind.upper()}")
                parts.append(f"  A: {self.describe(a)} (valid {_day(a)}, source: {a.source})")
                parts.append(f"  B: {self.describe(b)} (valid {_day(b)}, source: {b.source})")
        if self.hubs:
            parts.append("\n[Most connected entities]")
            parts += [f"- {name}: {deg} relations" for name, deg in self.hubs]
        if self.components:
            parts.append("\n[Connected groups]")
            for i, comp in enumerate(self.components[:5], 1):
                shown = ", ".join(comp[:12]) + (" ..." if len(comp) > 12 else "")
                parts.append(f"{i}. ({len(comp)} entities) {shown}")
        if self.stats:
            parts.append(
                "\n[Graph stats] "
                + ", ".join(f"{k}: {v}" for k, v in self.stats.items())
            )
        return "\n".join(parts) if parts else "(nothing relevant found)"


class HybridRetriever:
    """Combines vector search over chunks with graph queries over relations."""

    def __init__(
        self,
        store: GraphStore,
        vectors: VectorStore,
        embedder: Embedder,
        config: GraphRAGConfig = DEFAULT_CONFIG,
    ) -> None:
        self.store = store
        self.vectors = vectors
        self.embedder = embedder
        self.config = config

    # ---------------------------------------------------------------- helpers

    def mentioned_entities(self, question: str, limit: int = 5) -> list[Entity]:
        """Known entities whose name or alias appears in the question, in order of
        appearance. A name inside a longer matched name is dropped
        ("Work" when "Remote Work" matched)."""
        q = question.lower()
        found: list[tuple[int, int, Entity]] = []
        for ent in self.store.get_all_entities():
            best: tuple[int, int] | None = None
            for surface in [ent.name, *ent.aliases]:
                s = surface.lower().strip()
                if len(s) < 2:
                    continue
                pos = q.find(s)
                if pos >= 0 and (best is None or len(s) > best[1]):
                    best = (pos, len(s))
            if best is not None:
                found.append((best[0], best[1], ent))
        found.sort(key=lambda f: -f[1])
        kept: list[tuple[int, int, Entity]] = []
        for pos, length, ent in found:
            if any(p <= pos and pos + length <= p + n for p, n, _ in kept):
                continue
            kept.append((pos, length, ent))
        kept.sort(key=lambda f: f[0])
        return [e for _, _, e in kept[:limit]]

    def _chunks(self, question: str, k: int | None = None) -> list[ChunkHit]:
        if self.vectors.chunk_count() == 0:
            return []
        return self.vectors.search_chunks(
            self.embedder.embed_query(question), k or self.config.top_k_chunks
        )

    # --------------------------------------------------------------- strategies

    def retrieve(self, question: str, query_type: QueryType) -> Retrieval:
        entities = self.mentioned_entities(question)
        r = Retrieval(query_type=query_type, entities=entities, names=self.store.entity_names())
        if query_type == QueryType.RELATIONAL:
            self._relational(question, r)
        elif query_type == QueryType.TEMPORAL:
            self._temporal(question, r)
        elif query_type == QueryType.CONTRADICTION:
            self._contradiction(r)
        elif query_type == QueryType.EXPLORATORY:
            self._exploratory(question, r)
        else:
            r.chunks = self._chunks(question)
            for ent in entities:
                r.relations += self.store.get_relations_for_entity(ent.id)
        return r

    def _relational(self, question: str, r: Retrieval) -> None:
        if len(r.entities) >= 2:
            a, b = r.entities[0], r.entities[1]
            r.paths = self.store.find_paths(
                a.id, b.id, self.config.max_hops, limit=self.config.max_paths
            )
        for ent in r.entities[:2]:
            r.relations += self.store.get_relations_for_entity(ent.id)
        r.chunks = self._chunks(question, k=5)

    def _temporal(self, question: str, r: Retrieval) -> None:
        if r.entities:
            r.timeline = self.store.timeline(r.entities[0].id)
        else:
            r.timeline = self.store.get_all_relations()[-30:]
        r.chunks = self._chunks(question, k=5)

    def _contradiction(self, r: Retrieval) -> None:
        if r.entities:
            for ent in r.entities:
                r.contradictions += self.store.find_contradictions(ent.id)
        else:
            r.contradictions = self.store.find_contradictions()

    def _exploratory(self, question: str, r: Retrieval) -> None:
        degree = self.store.degree()
        top = sorted(degree.items(), key=lambda kv: -kv[1])[: self.config.top_k_hubs]
        r.hubs = [(r.name(eid), deg) for eid, deg in top]
        r.components = [sorted(r.name(e) for e in comp) for comp in self.store.components()]
        r.stats = self.store.get_graph_stats()
        r.chunks = self._chunks(question)

