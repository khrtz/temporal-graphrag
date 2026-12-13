"""Data models: entities, time-bounded relations, documents and chunks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    """Current UTC time as a naive datetime (the store keeps naive UTC timestamps)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def to_naive_utc(value: datetime) -> datetime:
    """Convert an aware datetime to naive UTC; leave naive values unchanged."""
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def _new_id() -> str:
    return uuid4().hex


class EntityType(str, Enum):
    PERSON = "person"
    BOOK = "book"
    CONCEPT = "concept"
    ORGANIZATION = "organization"
    TECHNIQUE = "technique"
    TOPIC = "topic"


class Entity(BaseModel):
    id: str = Field(default_factory=_new_id)
    name: str
    entity_type: EntityType
    aliases: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Relation(BaseModel):
    """A subject-predicate-object edge that holds during ``[valid_from, valid_until)``.

    ``valid_until`` is ``None`` while the relation is still current.
    """

    id: str = Field(default_factory=_new_id)
    subject_id: str
    predicate: str
    object_id: str
    valid_from: datetime
    valid_until: datetime | None = None
    source: str = ""
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def is_valid_at(self, at: datetime) -> bool:
        """True if ``at`` falls inside ``[valid_from, valid_until)``."""
        if self.valid_from > at:
            return False
        return self.valid_until is None or at < self.valid_until


class Document(BaseModel):
    id: str = Field(default_factory=_new_id)
    source: str  # "obsidian", "kindle", "manual", ...
    source_path: str
    title: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)
    content_hash: str


class Chunk(BaseModel):
    id: str = Field(default_factory=_new_id)
    document_id: str
    content: str
    chunk_index: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class NamedEntity(BaseModel):
    """One entity mention found by a recognizer (e.g. GLiNER)."""

    text: str
    label: str = "concept"
    score: float = 1.0


class KnowledgeTriple(BaseModel):
    subject: str
    relation: str
    object: str
    source_book: str = ""
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    temporal_context: str | None = None


class ExtractionResult(BaseModel):
    triples: list[KnowledgeTriple]
    entities: list[str]
    entity_labels: dict[str, str] = Field(default_factory=dict)


@dataclass(frozen=True)
class PathStep:
    """One hop of a path: ``from_id`` --relation--> ``to_id`` (edges are walked both ways)."""

    from_id: str
    relation: Relation
    to_id: str


@dataclass(frozen=True)
class Contradiction:
    """Two relations on the same (subject, object) pair with different predicates.

    ``kind`` is ``"change"`` when the two validity intervals do not overlap
    (one statement replaced the other over time) and ``"conflict"`` when both
    hold at the same time.
    """

    relation_a: Relation
    relation_b: Relation
    kind: Literal["change", "conflict"]


@dataclass(frozen=True)
class ChunkHit:
    chunk_id: str
    content: str
    score: float
    metadata: dict[str, Any]
