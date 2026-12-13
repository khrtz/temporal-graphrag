"""Find the time a piece of knowledge was recorded."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Any

from dateutil.parser import parse as dateutil_parse

from temporal_graphrag.models import Document, to_naive_utc, utcnow

_DATE_PATTERNS: list[tuple[str, str | None]] = [
    (r"\d{4}-\d{2}-\d{2}", "%Y-%m-%d"),
    (r"\d{4}年\d{1,2}月\d{1,2}日", None),
    (r"\d{4}/\d{1,2}/\d{1,2}", "%Y/%m/%d"),
    (r"Added on \w+, \w+ \d{1,2}, \d{4}", None),  # Kindle
]

_RELATIVE_PATTERNS: list[tuple[str, int]] = [
    (r"去年|last year", -365),
    (r"先月|last month", -30),
    (r"先週|last week", -7),
    (r"昨日|yesterday", -1),
    (r"今年|this year", 0),
    (r"今月|this month", 0),
    (r"最近|recently", -14),
]

# Metadata keys checked in order. Obsidian frontmatter usually has date/created;
# the Kindle connector sets added_on; the Obsidian connector sets mtime.
METADATA_DATE_KEYS: tuple[str, ...] = ("date", "created", "created_at", "added_on", "mtime")


def extract_dates(text: str) -> list[datetime]:
    """Explicit dates written in the text, in order of the patterns above.

    Unlike a fuzzy parse of the whole text, this never invents a date from
    stray numbers.
    """
    dates: list[datetime] = []
    for pattern, fmt in _DATE_PATTERNS:
        for match in re.finditer(pattern, text):
            raw = match.group()
            try:
                if fmt:
                    dates.append(datetime.strptime(raw, fmt))
                else:
                    cleaned = (
                        raw.replace("Added on", "")
                        .replace("年", "-")
                        .replace("月", "-")
                        .replace("日", "")
                    )
                    dates.append(dateutil_parse(cleaned.strip(), fuzzy=True))
            except (ValueError, OverflowError):
                continue
    return dates


def coerce_datetime(value: Any) -> datetime | None:
    """datetime / date / string -> naive UTC datetime, or None."""
    if isinstance(value, datetime):
        return to_naive_utc(value)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    if isinstance(value, str) and value.strip():
        try:
            return to_naive_utc(dateutil_parse(value))
        except (ValueError, OverflowError):
            return None
    return None


def extract_temporal_context(text: str, metadata: dict[str, Any] | None = None) -> datetime | None:
    """Best timestamp for a piece of knowledge.

    Order: the note's own metadata (when it was written), then the first
    explicit date in the text, else None. Metadata comes first because a date
    inside the text is often about the subject ("published in 1954"), not
    about when the note was taken.
    """
    if metadata:
        for key in METADATA_DATE_KEYS:
            if key in metadata:
                found = coerce_datetime(metadata[key])
                if found is not None:
                    return found
    dates = extract_dates(text)
    return dates[0] if dates else None


def document_timestamp(doc: Document) -> datetime:
    """``valid_from`` for relations extracted from ``doc``; ingestion time as last resort."""
    return extract_temporal_context(doc.content, doc.metadata) or utcnow()


def resolve_relative_time(text: str, reference: datetime | None = None) -> datetime | None:
    """Approximate absolute time for relative phrases such as "last month" / "先月"."""
    ref = reference or utcnow()
    lowered = text.lower()
    for pattern, offset_days in _RELATIVE_PATTERNS:
        if re.search(pattern, lowered):
            return ref + timedelta(days=offset_days)
    return None
