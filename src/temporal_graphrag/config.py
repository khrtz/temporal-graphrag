"""Named defaults for every tuning value.

None of these values were tuned against a measured benchmark. They are the
defaults of the project this library was extracted from, kept so behaviour
stays comparable. See ``docs/tuning.md`` for what each one trades off.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SupersedePolicy = Literal["none", "same_pair"]


@dataclass(frozen=True)
class GraphRAGConfig:
    # Extraction
    entity_threshold: float = 0.35
    """Minimum GLiNER span score for an entity mention."""
    relation_threshold: float = 0.5
    """Minimum self-reported LLM confidence for a relation triple."""
    resolution_threshold: float = 0.85
    """Cosine similarity at or above which two entity names are merged."""

    # Chunking (token counts are estimated as characters / 4)
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Time
    supersede: SupersedePolicy = "same_pair"
    """How a new relation affects older ones.

    ``"same_pair"``: a relation on the same (subject, object) pair with a
    different predicate closes the earlier one (sets ``valid_until`` to the
    newer ``valid_from``). ``"none"``: every relation stays open; differing
    predicates are only reported by contradiction detection.
    """

    # Retrieval
    max_hops: int = 2
    max_paths: int = 5
    top_k_chunks: int = 8
    top_k_hubs: int = 10


DEFAULT_CONFIG = GraphRAGConfig()
