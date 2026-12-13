"""Two-stage extraction: entity spans (GLiNER), then relations between them (LLM)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from temporal_graphrag.config import DEFAULT_CONFIG
from temporal_graphrag.llm import LLM
from temporal_graphrag.models import ExtractionResult, KnowledgeTriple, NamedEntity

if TYPE_CHECKING:
    from gliner import GLiNER

logger = logging.getLogger(__name__)

DEFAULT_ENTITY_LABELS: tuple[str, ...] = (
    "person",
    "book",
    "concept",
    "organization",
    "technique",
    "topic",
    "technology",
    "theory",
    "framework",
    "methodology",
    # Not in the original label set. Added because GLiNER scored "remote work"
    # 0.32 as "concept" but 0.37 as "practice" on the example notes.
    "practice",
)


# ----------------------------------------------------------------------------- NER

# Pronouns and generic words GLiNER tends to tag as "person"; never useful as nodes.
STOP_ENTITIES: frozenset[str] = frozenset({
    "i", "me", "my", "we", "us", "our", "you", "your", "he", "him", "his", "she", "her",
    "they", "them", "their", "it", "its", "thou", "thee", "thy", "one", "someone",
    "everyone", "everybody", "people", "person", "anyone", "nobody", "others",
    "私", "僕", "俺", "我々", "私たち", "彼", "彼女", "彼ら", "人", "みんな",
})


@runtime_checkable
class EntityRecognizer(Protocol):
    def extract(self, text: str) -> list[NamedEntity]:
        ...


def dedupe_entities(entities: Sequence[NamedEntity]) -> list[NamedEntity]:
    """Keep the highest-scoring mention per case-insensitive surface form."""
    best: dict[str, NamedEntity] = {}
    for ent in entities:
        surface = ent.text.strip()
        key = surface.lower()
        if not key:
            continue
        if key not in best or ent.score > best[key].score:
            best[key] = NamedEntity(text=surface, label=ent.label, score=ent.score)
    return list(best.values())


class GlinerRecognizer:
    """Zero-shot NER with GLiNER (extra ``[gliner]``). The model loads on first use.

    ``urchade/gliner_medium-v2.1`` is English-centred; for Japanese notes use
    ``urchade/gliner_multi-v2.1``.
    """

    def __init__(
        self,
        model_name: str = "urchade/gliner_medium-v2.1",
        *,
        threshold: float = DEFAULT_CONFIG.entity_threshold,
        labels: Sequence[str] = DEFAULT_ENTITY_LABELS,
    ) -> None:
        self.model_name = model_name
        self.threshold = threshold
        self.labels = list(labels)
        self._model: GLiNER | None = None

    def _load(self) -> GLiNER:
        if self._model is None:
            from gliner import GLiNER

            logger.info("Loading GLiNER model %s", self.model_name)
            self._model = GLiNER.from_pretrained(self.model_name)
        return self._model

    def extract(self, text: str) -> list[NamedEntity]:
        if not text.strip():
            return []
        raw: list[dict[str, Any]] = self._load().predict_entities(
            text, self.labels, threshold=self.threshold
        )
        return dedupe_entities(
            [NamedEntity(text=str(r["text"]), label=str(r["label"]), score=float(r["score"]))
             for r in raw]
        )


# ----------------------------------------------------------------------- relations


class RelationTriple(BaseModel):
    subject: str = Field(description="The subject entity, copied from the entity list")
    predicate: str = Field(description="Short relation verb or phrase")
    object: str = Field(description="The object entity, copied from the entity list")
    confidence: float = Field(ge=0.0, le=1.0, description="How explicit the relation is, 0-1")
    temporal_hint: str | None = Field(
        default=None, description="Time mentioned in the text for this relation, if any"
    )


class RelationExtractionResult(BaseModel):
    relations: list[RelationTriple]


RELATION_SYSTEM_PROMPT = (
    "You are a knowledge graph extraction engine.\n"
    "Given a text and a list of entities found in it, extract relationships between "
    "entities.\n\n"
    "Rules:\n"
    "- Only extract relationships explicitly stated or strongly implied in the text\n"
    "- Each relation must connect two entities from the provided list\n"
    "- Use a short predicate in the language of the text (e.g. 'introduced', 'criticized')\n"
    "- Assign confidence 0.0-1.0 based on how explicit the relationship is\n"
    "- Include temporal_hint if the text mentions when something happened\n\n"
    'Return a JSON object with a "relations" array.'
)


class RelationExtractor:
    """Asks an LLM for subject-predicate-object triples between known entities."""

    def __init__(
        self,
        llm: LLM,
        *,
        threshold: float = DEFAULT_CONFIG.relation_threshold,
        system_prompt: str = RELATION_SYSTEM_PROMPT,
    ) -> None:
        self.llm = llm
        self.threshold = threshold
        self.system_prompt = system_prompt

    def extract(self, text: str, entities: Sequence[str]) -> list[RelationTriple]:
        if len(entities) < 2:
            return []
        prompt = f"Entities found: [{', '.join(entities)}]\n\nText:\n{text}"
        try:
            result = self.llm.generate_json(
                prompt, RelationExtractionResult, system=self.system_prompt
            )
        except Exception:
            logger.exception("Relation extraction failed")
            return []
        kept = [
            r
            for r in result.relations
            if r.confidence >= self.threshold
            and r.subject.strip()
            and r.object.strip()
            and r.subject.strip().lower() != r.object.strip().lower()
        ]
        logger.debug("%d of %d relations kept", len(kept), len(result.relations))
        return kept


class ExtractionPipeline:
    """NER, then relation extraction, mapped to :class:`KnowledgeTriple`.

    ``ground_llm_entities``: a triple endpoint the recognizer missed is kept as
    an entity when the exact string occurs in the chunk (the LLM read it from
    the text rather than inventing it) and is at most ``max_grounded_words``
    long (longer strings are clauses, not entities). Without this, such
    triples are dropped unless they resolve to an existing entity.
    """

    def __init__(
        self,
        ner: EntityRecognizer,
        relation_extractor: RelationExtractor,
        *,
        ground_llm_entities: bool = True,
        max_grounded_words: int = 4,
        stop_entities: frozenset[str] = STOP_ENTITIES,
    ) -> None:
        self.ner = ner
        self.relation_extractor = relation_extractor
        self.ground_llm_entities = ground_llm_entities
        self.max_grounded_words = max_grounded_words
        self.stop_entities = stop_entities

    def _keep(self, name: str) -> bool:
        return len(name.strip()) > 1 and name.strip().lower() not in self.stop_entities

    def extract_from_chunk(self, text: str, source_info: str = "") -> ExtractionResult:
        ents = [e for e in dedupe_entities(self.ner.extract(text)) if self._keep(e.text)]
        names = [e.text for e in ents]
        labels = {e.text.lower(): e.label for e in ents}
        if not names:
            return ExtractionResult(triples=[], entities=[])
        relations = self.relation_extractor.extract(text, names)
        if self.ground_llm_entities:
            known = {n.lower() for n in names}
            lowered = text.lower()
            for rel in relations:
                for end in (rel.subject.strip(), rel.object.strip()):
                    key = end.lower()
                    if (
                        key not in known
                        and key in lowered
                        and len(end.split()) <= self.max_grounded_words
                        and self._keep(end)
                    ):
                        names.append(end)
                        known.add(key)
        triples = [
            KnowledgeTriple(
                subject=r.subject.strip(),
                relation=r.predicate.strip(),
                object=r.object.strip(),
                source_book=source_info,
                confidence=r.confidence,
                temporal_context=r.temporal_hint,
            )
            for r in relations
            if self._keep(r.subject) and self._keep(r.object)
        ]
        return ExtractionResult(triples=triples, entities=names, entity_labels=labels)
