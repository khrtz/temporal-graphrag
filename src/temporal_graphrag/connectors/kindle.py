"""Kindle highlights connector — parses My Clippings.txt and KOReader exports."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from temporal_graphrag.connectors.base import BaseConnector
from temporal_graphrag.models import Document

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Kindle My Clippings.txt format
# ---------------------------------------------------------------------------
# Each entry is separated by "==========\n".
# Entry structure:
#   Line 0: Book Title (Author Name)
#   Line 1: - Your Highlight on page X | location Y-Z | Added on ...
#   Line 2: <blank>
#   Line 3+: Highlight text (may be multi-line)
# ---------------------------------------------------------------------------

_SEPARATOR = "=========="

_TITLE_AUTHOR_RE = re.compile(r"^(?P<title>.+?)\s*\((?P<author>[^)]+)\)\s*$")

_META_RE = re.compile(
    r"-\s*Your\s+(?P<type>Highlight|Note|Bookmark)\s+"
    r"(?:on\s+page\s+(?P<page>\d+)\s*\|?\s*)?"
    r"(?:(?:location|Loc\.?)\s+(?P<loc_start>\d+)(?:-(?P<loc_end>\d+))?\s*\|?\s*)?"
    r"(?:Added\s+on\s+(?P<added_on>.+))?\s*$",
    re.IGNORECASE,
)


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_clippings(path: Path) -> str:
    """Read clippings file with encoding fallback."""
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    msg = f"Unable to decode {path}"
    raise ValueError(msg)


def _parse_clippings(text: str) -> list[Document]:
    """Parse standard Kindle My Clippings.txt content into Documents."""
    entries = text.split(_SEPARATOR)
    documents: list[Document] = []

    for entry in entries:
        lines = entry.strip().splitlines()
        if len(lines) < 3:
            continue

        # --- Title / Author ---
        title_match = _TITLE_AUTHOR_RE.match(lines[0].strip())
        if title_match:
            book_title = title_match.group("title").strip()
            author = title_match.group("author").strip()
        else:
            book_title = lines[0].strip()
            author = ""

        # --- Metadata line ---
        meta_match = _META_RE.match(lines[1].strip())
        clip_type = "highlight"
        page: str | None = None
        location: str | None = None
        added_on: str | None = None

        if meta_match:
            clip_type = (meta_match.group("type") or "highlight").lower()
            page = meta_match.group("page")
            loc_start = meta_match.group("loc_start")
            loc_end = meta_match.group("loc_end")
            location = f"{loc_start}-{loc_end}" if loc_start and loc_end else loc_start
            added_on = (meta_match.group("added_on") or "").strip() or None

        # --- Body ---
        # Lines after index 1, skipping the first blank line.
        body_lines = lines[2:]
        # Strip leading empty lines.
        while body_lines and not body_lines[0].strip():
            body_lines.pop(0)
        content = "\n".join(body_lines).strip()

        # Skip bookmarks and entries with no text.
        if clip_type == "bookmark" or not content:
            continue

        display_title = f"{book_title} - {author}" if author else book_title
        meta: dict[str, str | None] = {
            "book_title": book_title,
            "author": author,
            "page": page,
            "location": location,
            "added_on": added_on,
            "clip_type": clip_type,
        }
        # Remove None values for cleanliness.
        meta = {k: v for k, v in meta.items() if v is not None}

        doc = Document(
            source="kindle",
            source_path="My Clippings.txt",
            title=display_title,
            content=content,
            metadata=meta,  # type: ignore[arg-type]
            content_hash=_content_hash(content),
        )
        documents.append(doc)

    return documents


# ---------------------------------------------------------------------------
# KOReader export format (JSON per-book)
# ---------------------------------------------------------------------------

def _parse_koreader_json(path: Path) -> list[Document]:
    """Parse a KOReader JSON highlights export file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to parse KOReader file %s: %s", path, exc)
        return []

    documents: list[Document] = []
    book_title = data.get("title", path.stem)
    author = data.get("author", "")

    highlights: list[dict] = data.get("highlights", data.get("entries", []))
    for hl in highlights:
        text = hl.get("text", "").strip()
        if not text:
            continue

        display_title = f"{book_title} - {author}" if author else book_title
        meta: dict[str, str] = {
            "book_title": book_title,
            "author": author,
        }
        if "page" in hl:
            meta["page"] = str(hl["page"])
        if "chapter" in hl:
            meta["chapter"] = str(hl["chapter"])

        doc = Document(
            source="kindle",
            source_path=str(path.name),
            title=display_title,
            content=text,
            metadata=meta,
            content_hash=_content_hash(text),
        )
        documents.append(doc)

    return documents


# ---------------------------------------------------------------------------
# Connector
# ---------------------------------------------------------------------------

class KindleConnector(BaseConnector):
    """Parses Kindle My Clippings.txt and KOReader JSON exports."""

    def __init__(self, clippings_path: Path) -> None:
        self._path = clippings_path

    def connect(self) -> None:
        if not self._path.exists():
            msg = f"Kindle path does not exist: {self._path}"
            raise FileNotFoundError(msg)
        logger.info("Connected to Kindle source at %s", self._path)

    def fetch_documents(self) -> list[Document]:
        return self._load_all()

    def fetch_updates(self, since: datetime) -> list[Document]:
        """Kindle clippings are append-only; reload and let caller deduplicate."""
        # For clippings files we cannot efficiently diff, so return everything
        # and rely on content_hash deduplication in the pipeline.
        docs = self._load_all()
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)
        # Best-effort: filter by added_on when available.
        return [d for d in docs if self._is_after(d, since)]

    # -- Internal ---------------------------------------------------------------

    def _load_all(self) -> list[Document]:
        if self._path.is_file():
            return self._load_file(self._path)

        # Directory: scan for all supported files.
        documents: list[Document] = []
        if self._path.is_dir():
            for f in sorted(self._path.iterdir()):
                if f.is_file():
                    documents.extend(self._load_file(f))
        logger.info("Kindle scan complete: %d highlight(s) collected", len(documents))
        return documents

    def _load_file(self, path: Path) -> list[Document]:
        suffix = path.suffix.lower()
        if suffix == ".txt":
            try:
                text = _read_clippings(path)
            except ValueError as exc:
                logger.warning("Skipping %s: %s", path, exc)
                return []
            docs = _parse_clippings(text)
            logger.info("Parsed %d highlight(s) from %s", len(docs), path.name)
            return docs
        if suffix == ".json":
            docs = _parse_koreader_json(path)
            logger.info("Parsed %d highlight(s) from %s", len(docs), path.name)
            return docs
        logger.debug("Skipping unsupported file %s", path.name)
        return []

    @staticmethod
    def _is_after(doc: Document, since: datetime) -> bool:
        """Best-effort filter by added_on metadata."""
        added = doc.metadata.get("added_on")
        if not added:
            return True  # No date info — assume it might be new.
        try:
            from dateutil.parser import parse as dateparse

            dt = dateparse(str(added))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt > since
        except (ValueError, TypeError):
            return True
