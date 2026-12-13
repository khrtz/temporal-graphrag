"""Route a question to one of five retrieval strategies."""

from __future__ import annotations

import logging
from enum import Enum

from temporal_graphrag.llm import LLM

logger = logging.getLogger(__name__)


class QueryType(str, Enum):
    SIMPLE = "simple"  # "What did I note about X?"
    RELATIONAL = "relational"  # "What do A and B have in common?"
    TEMPORAL = "temporal"  # "How has my thinking about X changed?"
    EXPLORATORY = "exploratory"  # "What patterns show up in my reading?"
    CONTRADICTION = "contradiction"  # "Do my notes contradict each other?"


# Substring hints (Japanese and English), checked in this order.
CONTRADICTION_HINTS: frozenset[str] = frozenset({
    "矛盾", "contradict", "inconsistent", "opposite", "反対",
    "conflict", "disagree", "不整合",
})
TEMPORAL_HINTS: frozenset[str] = frozenset({
    "変わった", "changed", "evolution", "evolved", "進化", "以前", "before",
    "去年", "last year", "時間", "over time", "いつ", "when",
    "history", "経緯", "推移",
})
RELATIONAL_HINTS: frozenset[str] = frozenset({
    "共通", "common", "compare", "比較", "relationship", "関係",
    "between", "の間", "similar", "似", "different", "違い", "both",
})
EXPLORATORY_HINTS: frozenset[str] = frozenset({
    "パターン", "pattern", "trend", "傾向", "overview", "全体",
    "summary", "まとめ", "テーマ", "theme", "insight",
})

_ORDER: tuple[tuple[frozenset[str], QueryType], ...] = (
    (CONTRADICTION_HINTS, QueryType.CONTRADICTION),
    (TEMPORAL_HINTS, QueryType.TEMPORAL),
    (RELATIONAL_HINTS, QueryType.RELATIONAL),
    (EXPLORATORY_HINTS, QueryType.EXPLORATORY),
)

CLASSIFY_PROMPT = """Classify this user query into exactly one category.
Categories:
- simple: Looking up specific information from notes/books
- relational: Comparing or finding connections between multiple entities
- temporal: Asking about changes over time
- exploratory: Asking for patterns, themes, or high-level insights
- contradiction: Asking about inconsistencies or conflicts

Query: {query}

Respond with ONLY the category name (simple/relational/temporal/exploratory/contradiction):"""


def classify_fast(query: str) -> QueryType | None:
    """Keyword classification. Returns None when no hint matches."""
    q = query.lower()
    for hints, qtype in _ORDER:
        if any(h in q for h in hints):
            return qtype
    return None


def classify_with_llm(query: str, llm: LLM) -> QueryType:
    """Ask the LLM for a category; SIMPLE if the call fails or the reply is unclear."""
    try:
        answer = llm.generate(CLASSIFY_PROMPT.format(query=query), max_tokens=20).strip().lower()
    except Exception as exc:
        logger.warning("LLM classification failed, using simple: %s", exc)
        return QueryType.SIMPLE
    for qt in QueryType:
        if qt.value in answer:
            return qt
    return QueryType.SIMPLE


def classify(query: str, llm: LLM | None = None) -> QueryType:
    """Keywords first; the LLM only when no keyword matches (SIMPLE without an LLM)."""
    fast = classify_fast(query)
    if fast is not None:
        return fast
    if llm is None:
        return QueryType.SIMPLE
    return classify_with_llm(query, llm)
