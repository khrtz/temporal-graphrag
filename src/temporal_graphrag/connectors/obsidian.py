"""Obsidian vault connector — reads Markdown files with YAML frontmatter."""

from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import frontmatter

from temporal_graphrag.connectors.base import BaseConnector
from temporal_graphrag.models import Document

logger = logging.getLogger(__name__)

# Directories that should always be skipped.
_EXCLUDED_DIRS: frozenset[str] = frozenset({
    ".obsidian",
    ".trash",
    ".git",
    ".github",
    ".vscode",
    "node_modules",
})

_H1_RE = re.compile(r"^#\s+(.+)", re.MULTILINE)


def _is_hidden_or_excluded(path: Path) -> bool:
    """Return True if any path component is hidden or in the exclude list."""
    for part in path.parts:
        if part.startswith(".") or part in _EXCLUDED_DIRS:
            return True
    return False


def _extract_title(content: str, filepath: Path) -> str:
    """Extract the first H1 heading, falling back to filename stem."""
    match = _H1_RE.search(content)
    if match:
        return match.group(1).strip()
    return filepath.stem


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_file(path: Path) -> str | None:
    """Read a file as UTF-8, falling back to latin-1. Returns None on failure."""
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
        except OSError as exc:
            logger.warning("Cannot read %s: %s", path, exc)
            return None
    logger.warning("Skipping unreadable file %s", path)
    return None


class ObsidianConnector(BaseConnector):
    """Reads all Markdown files from an Obsidian vault."""

    def __init__(self, vault_path: Path) -> None:
        self._vault_path = vault_path

    # -- BaseConnector interface ------------------------------------------------

    def connect(self) -> None:
        if not self._vault_path.is_dir():
            msg = f"Vault path does not exist or is not a directory: {self._vault_path}"
            raise FileNotFoundError(msg)
        logger.info("Connected to Obsidian vault at %s", self._vault_path)

    def fetch_documents(self) -> list[Document]:
        return self._scan(since=None)

    def fetch_updates(self, since: datetime) -> list[Document]:
        return self._scan(since=since)

    # -- Internal ---------------------------------------------------------------

    def _scan(self, *, since: datetime | None) -> list[Document]:
        documents: list[Document] = []
        md_files = sorted(self._vault_path.rglob("*.md"))

        for filepath in md_files:
            rel = filepath.relative_to(self._vault_path)
            if _is_hidden_or_excluded(rel):
                continue

            # Quick mtime filter when doing incremental updates.
            if since is not None:
                mtime = datetime.fromtimestamp(filepath.stat().st_mtime, tz=timezone.utc)
                since_aware = since if since.tzinfo else since.replace(tzinfo=timezone.utc)
                if mtime <= since_aware:
                    continue

            raw = _read_file(filepath)
            if raw is None:
                continue

            try:
                post = frontmatter.loads(raw)
                body: str = post.content
                fm_meta: dict[str, Any] = dict(post.metadata)
            except Exception:
                # If frontmatter parsing fails, treat the whole file as content.
                body = raw
                fm_meta = {}

            title = fm_meta.pop("title", None) or _extract_title(body, filepath)
            # Fallback timestamp when the frontmatter has no date.
            fm_meta.setdefault(
                "mtime",
                datetime.fromtimestamp(filepath.stat().st_mtime, tz=timezone.utc).isoformat(),
            )
            doc = Document(
                source="obsidian",
                source_path=rel.as_posix(),
                title=title,
                content=body,
                metadata=fm_meta,
                content_hash=_content_hash(body),
            )
            documents.append(doc)

        logger.info(
            "Obsidian scan complete: %d document(s) collected (since=%s)",
            len(documents),
            since,
        )
        return documents
