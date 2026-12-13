"""Semantic chunker — splits documents using a separator hierarchy."""

from __future__ import annotations

import logging
from typing import Any

from temporal_graphrag.models import Chunk, Document

logger = logging.getLogger(__name__)

# Approximate chars-per-token ratio for English/Japanese mixed text.
_CHARS_PER_TOKEN: float = 4.0

# Sources where each document should remain a single chunk.
_ATOMIC_SOURCES: frozenset[str] = frozenset({"kindle"})

# Default separator hierarchy (highest priority first).
_DEFAULT_SEPARATORS: list[str] = [
    "\n## ",
    "\n### ",
    "\n\n",
    "\n",
    ". ",
]


class SemanticChunker:
    """Hierarchical text chunker that tries semantic boundaries first.

    Algorithm:
        1. Try the highest-priority separator that yields pieces ≤ chunk_size.
        2. If a piece is still too large, recurse with the next separator.
        3. As a last resort, split on token-count boundaries.
        4. Add *overlap* characters from the previous chunk to each chunk.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        overlap: int = 64,
        separators: list[str] | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = separators or list(_DEFAULT_SEPARATORS)

    # -- Public API -------------------------------------------------------------

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Split *document* into a list of Chunks with overlap."""
        content = document.content.strip()
        if not content:
            return []

        # Kindle highlights and other short texts: keep as single chunk.
        if document.source in _ATOMIC_SOURCES or self._token_estimate(content) <= self.chunk_size:
            return [
                Chunk(
                    document_id=document.id,
                    content=content,
                    chunk_index=0,
                    metadata=self._chunk_meta(document),
                )
            ]

        raw_pieces = self._recursive_split(content, separator_idx=0)
        return self._assemble_chunks(raw_pieces, document)

    # -- Internal ---------------------------------------------------------------

    def _token_estimate(self, text: str) -> int:
        """Rough token count (chars / 4)."""
        return max(1, int(len(text) / _CHARS_PER_TOKEN))

    def _max_chars(self) -> int:
        """Max character length for a chunk."""
        return int(self.chunk_size * _CHARS_PER_TOKEN)

    def _overlap_chars(self) -> int:
        return int(self.overlap * _CHARS_PER_TOKEN)

    def _recursive_split(self, text: str, separator_idx: int) -> list[str]:
        """Split *text* recursively using separators by priority."""
        max_chars = self._max_chars()

        if len(text) <= max_chars:
            return [text]

        # If we've exhausted all separators, force-split by character count.
        if separator_idx >= len(self.separators):
            return self._hard_split(text, max_chars)

        sep = self.separators[separator_idx]
        # For separators starting with \n, keep the separator with the next piece
        # so Markdown headings stay with their content.
        if sep.startswith("\n"):
            parts = text.split(sep)
            pieces: list[str] = []
            for i, part in enumerate(parts):
                if i == 0:
                    pieces.append(part)
                else:
                    pieces.append(sep.lstrip("\n") + part)
        else:
            pieces = text.split(sep)

        # Recurse on pieces that are still too large.
        result: list[str] = []
        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue
            if len(piece) <= max_chars:
                result.append(piece)
            else:
                result.extend(self._recursive_split(piece, separator_idx + 1))

        return result

    @staticmethod
    def _hard_split(text: str, max_chars: int) -> list[str]:
        """Last-resort split at fixed character intervals."""
        pieces: list[str] = []
        start = 0
        while start < len(text):
            end = start + max_chars
            # Try to break at a space boundary.
            if end < len(text):
                space_idx = text.rfind(" ", start, end)
                if space_idx > start:
                    end = space_idx
            pieces.append(text[start:end].strip())
            start = end
        return [p for p in pieces if p]

    def _assemble_chunks(self, pieces: list[str], document: Document) -> list[Chunk]:
        """Merge small pieces, add overlap, and emit Chunk objects."""
        max_chars = self._max_chars()
        overlap_chars = self._overlap_chars()
        base_meta = self._chunk_meta(document)

        # Merge consecutive small pieces that fit within chunk_size together.
        merged: list[str] = []
        buffer = ""
        for piece in pieces:
            candidate = (buffer + "\n\n" + piece).strip() if buffer else piece
            if len(candidate) <= max_chars:
                buffer = candidate
            else:
                if buffer:
                    merged.append(buffer)
                buffer = piece
        if buffer:
            merged.append(buffer)

        # Build final Chunk objects with overlap.
        chunks: list[Chunk] = []
        prev_tail = ""
        for idx, text in enumerate(merged):
            if idx > 0 and overlap_chars > 0 and prev_tail:
                overlap_text = prev_tail[-overlap_chars:]
                text = overlap_text + "\n" + text

            chunks.append(
                Chunk(
                    document_id=document.id,
                    content=text.strip(),
                    chunk_index=idx,
                    metadata=base_meta,
                )
            )
            prev_tail = text

        logger.debug(
            "Document '%s' → %d chunk(s)",
            document.title,
            len(chunks),
        )
        return chunks

    @staticmethod
    def _chunk_meta(document: Document) -> dict[str, Any]:
        """Propagate useful metadata from document to each chunk."""
        meta: dict[str, Any] = {
            "source": document.source,
            "source_path": document.source_path,
            "title": document.title,
        }
        # Carry forward book_title / author for Kindle chunks.
        for key in ("book_title", "author", "chapter"):
            if key in document.metadata:
                meta[key] = document.metadata[key]
        return meta
