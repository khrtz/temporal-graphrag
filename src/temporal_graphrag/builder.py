"""Turn extraction results into entities and time-bounded relations.

Entity resolution, in order:

1. exact name (case-insensitive, aliases included)
2. substring candidates (``ILIKE``), accepted when the embedding cosine
   similarity is at or above ``resolution_threshold``
3. otherwise a new entity

Triple endpoints the recognizer did not report are resolved with steps 1-2
and then by the nearest entity vector (same threshold).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

from temporal_graphrag.config import DEFAULT_CONFIG, GraphRAGConfig
from temporal_graphrag.embeddings import Embedder, cosine_similarity
from temporal_graphrag.models import (
    Entity,
    EntityType,
    ExtractionResult,
    KnowledgeTriple,
    Relation,
    utcnow,
)
from temporal_graphrag.store import GraphStore
from temporal_graphrag.vectors import VectorStore

logger = logging.getLogger(__name__)

LABEL_TO_TYPE: dict[str, EntityType] = {
    "person": EntityType.PERSON,
    "book": EntityType.BOOK,
    "concept": EntityType.CONCEPT,
    "organization": EntityType.ORGANIZATION,
    "technique": EntityType.TECHNIQUE,
    "topic": EntityType.TOPIC,
    "technology": EntityType.TECHNIQUE,
    "theory": EntityType.CONCEPT,
    "framework": EntityType.TECHNIQUE,
    "methodology": EntityType.TECHNIQUE,
    "practice": EntityType.TECHNIQUE,
}


@dataclass
class BuildStats:
    entities_added: int = 0
    entities_merged: int = 0
    relations_added: int = 0
    relations_repeated: int = 0
    relations_closed: int = 0
    triples_skipped: int = 0

    def merge(self, other: BuildStats) -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))


class GraphBuilder:
    """Adds entities and relations to a :class:`GraphStore`.

    Without ``vectors`` and ``embedder`` only exact (case-insensitive) names
    and aliases are merged.
    """

    def __init__(
        self,
        store: GraphStore,
        vectors: VectorStore | None = None,
        embedder: Embedder | None = None,
        config: GraphRAGConfig = DEFAULT_CONFIG,
    ) -> None:
        self.store = store
        self.vectors = vectors
        self.embedder = embedder
        self.config = config
        self._cache: dict[str, str] = {}

    # ------------------------------------------------------------------ public

    def resolve_entity(
        self, name: str, label: str = "concept", *, created_at: datetime | None = None
    ) -> str:
        """Id of the entity ``name`` resolves to, creating it if nothing matches.

        ``label`` is a GLiNER-style label (``person``, ``book``, ``concept``, ...).
        """
        return self._resolve(name, label, created_at or utcnow())[0]

    def add_extraction(
        self,
        extraction: ExtractionResult,
        *,
        source: str = "",
        timestamp: datetime | None = None,
    ) -> BuildStats:
        """Add one chunk's entities and triples, all valid from ``timestamp``."""
        ts = timestamp or utcnow()
        stats = BuildStats()
        ids: dict[str, str] = {}
        for name in extraction.entities:
            label = extraction.entity_labels.get(name.lower(), "concept")
            entity_id, created = self._resolve(name, label, ts)
            ids[name] = entity_id
            if created:
                stats.entities_added += 1
            else:
                stats.entities_merged += 1

        for triple in extraction.triples:
            subj = ids.get(triple.subject) or self._resolve_endpoint(triple.subject)
            obj = ids.get(triple.object) or self._resolve_endpoint(triple.object)
            if not subj or not obj or subj == obj:
                stats.triples_skipped += 1
                logger.debug("Unresolved triple %s -> %s -> %s", *self._t(triple))
                continue
            self.add_relation(
                subj, triple.relation, obj,
                valid_from=ts,
                source=source or triple.source_book,
                confidence=triple.confidence,
                metadata={"temporal_context": triple.temporal_context},
                stats=stats,
            )
        return stats

    def add_relation(
        self,
        subject_id: str,
        predicate: str,
        object_id: str,
        *,
        valid_from: datetime,
        source: str = "",
        confidence: float = 1.0,
        metadata: dict[str, object] | None = None,
        stats: BuildStats | None = None,
    ) -> str | None:
        """Insert a relation and apply the supersede policy.

        Returns the new relation id, or None when an identical relation
        (same predicate, case-insensitive) is already valid at ``valid_from``.
        """
        stats = stats if stats is not None else BuildStats()
        existing = self.store.relations_between(subject_id, object_id)
        pred = predicate.strip().lower()
        for rel in existing:
            if rel.predicate.lower() == pred and rel.is_valid_at(valid_from):
                stats.relations_repeated += 1
                return None

        valid_until: datetime | None = None
        if self.config.supersede == "same_pair":
            for rel in existing:
                if rel.predicate.lower() == pred:
                    continue
                if rel.valid_from < valid_from and rel.is_valid_at(valid_from):
                    # The new statement replaces an older one.
                    self.store.invalidate_relation(rel.id, valid_from)
                    stats.relations_closed += 1
                elif rel.valid_from > valid_from:
                    # Ingested out of order: a newer statement already exists.
                    if valid_until is None or rel.valid_from < valid_until:
                        valid_until = rel.valid_from

        relation = Relation(
            subject_id=subject_id,
            predicate=predicate.strip(),
            object_id=object_id,
            valid_from=valid_from,
            valid_until=valid_until,
            source=source,
            confidence=confidence,
            metadata=dict(metadata or {}),
        )
        self.store.add_relation(relation)
        stats.relations_added += 1
        return relation.id

    # ---------------------------------------------------------------- internal

    @staticmethod
    def _t(t: KnowledgeTriple) -> tuple[str, str, str]:
        return t.subject, t.relation, t.object

    def _match_existing(self, name: str) -> Entity | None:
        existing = self.store.get_entity_by_name(name)
        if existing is not None:
            return existing
        if self.embedder is None:
            return None
        candidates = self.store.find_similar_entities(name)
        if not candidates:
            return None
        name_vec = self.embedder.embed_documents([name])[0]
        cand_vecs = self.embedder.embed_documents([c.name for c in candidates])
        best: tuple[float, Entity] | None = None
        for cand, vec in zip(candidates, cand_vecs):
            sim = cosine_similarity(name_vec, vec)
            if sim >= self.config.resolution_threshold and (best is None or sim > best[0]):
                best = (sim, cand)
        if best is None:
            return None
        entity = best[1]
        if name != entity.name and name not in entity.aliases:
            entity.aliases.append(name)
            self.store.update_entity(entity)
        logger.debug("Merged %r into %r (cos=%.3f)", name, entity.name, best[0])
        return entity

    def _resolve(self, name: str, label: str, ts: datetime) -> tuple[str, bool]:
        """Return (entity id, created?)."""
        key = name.strip().lower()
        if key in self._cache:
            return self._cache[key], False
        match = self._match_existing(name)
        if match is not None:
            self._cache[key] = match.id
            return match.id, False
        entity = Entity(
            name=name.strip(),
            entity_type=LABEL_TO_TYPE.get(label, EntityType.CONCEPT),
            created_at=ts,
        )
        self.store.add_entity(entity)
        if self.vectors is not None and self.embedder is not None:
            self.vectors.add_entity(
                entity.id, entity.name, self.embedder.embed_documents([name])[0]
            )
        self._cache[key] = entity.id
        return entity.id, True

    def _resolve_endpoint(self, name: str) -> str | None:
        key = name.strip().lower()
        if not key:
            return None
        if key in self._cache:
            return self._cache[key]
        match = self._match_existing(name)
        if match is not None:
            self._cache[key] = match.id
            return match.id
        if self.vectors is None or self.embedder is None:
            return None
        nearest = self.vectors.nearest_entity(self.embedder.embed_documents([name])[0])
        if nearest is not None and nearest[1] >= self.config.resolution_threshold:
            self._cache[key] = nearest[0]
            return nearest[0]
        return None
