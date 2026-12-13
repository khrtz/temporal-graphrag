"""Classify, retrieve, then let the LLM answer from the retrieved context only."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from temporal_graphrag.llm import LLM
from temporal_graphrag.query.classifier import QueryType, classify
from temporal_graphrag.query.retriever import HybridRetriever, Retrieval

logger = logging.getLogger(__name__)

_COMMON = (
    "Use only the context below, which comes from the user's own notes and the "
    "knowledge graph built from them. If the context does not contain the answer, say so. "
    "Cite note paths in parentheses. Answer in the language of the question."
)

SYSTEM_PROMPTS: dict[QueryType, str] = {
    QueryType.SIMPLE: f"You answer questions about the user's notes. {_COMMON}",
    QueryType.RELATIONAL: (
        "You explain how entities in the user's knowledge graph are connected. "
        "Walk through the graph paths step by step, then list what the entities share "
        f"and where they differ. Do not bring in entities absent from the paths. {_COMMON}"
    ),
    QueryType.TEMPORAL: (
        "You explain how the user's knowledge changed over time. Go through the timeline "
        "in date order, point out where a statement was replaced (a relation that ends "
        f"when another begins), and give a possible reason only if the notes suggest one. "
        f"{_COMMON}"
    ),
    QueryType.CONTRADICTION: (
        "You check the user's notes for consistency. For each pair of differing statements, "
        "quote both with dates and sources and judge whether it is a real contradiction, a "
        "partial inconsistency, or a change of view over time (CHANGE pairs do not overlap "
        f"in time). Stay neutral about which side is right. {_COMMON}"
    ),
    QueryType.EXPLORATORY: (
        "You give an overview of the user's knowledge base: the most connected entities, "
        f"the groups they form, and recurring themes, with concrete counts. {_COMMON}"
    ),
}


@dataclass
class Answer:
    answer: str
    query_type: QueryType
    sources: list[str]
    reasoning_path: list[str]
    context: str
    retrieval: Retrieval


class QueryEngine:
    def __init__(self, retriever: HybridRetriever, llm: LLM | None = None) -> None:
        self.retriever = retriever
        self.llm = llm

    def retrieve(self, question: str, query_type: QueryType | None = None) -> Retrieval:
        qtype = query_type or classify(question, self.llm)
        logger.info("Query type: %s", qtype.value)
        return self.retriever.retrieve(question, qtype)

    def ask(
        self,
        question: str,
        *,
        query_type: QueryType | None = None,
        max_tokens: int = 1024,
    ) -> Answer:
        if self.llm is None:
            raise ValueError("ask() needs an LLM; use retrieve() for context only")
        retrieval = self.retrieve(question, query_type)
        context = retrieval.to_context()
        prompt = f"---\n{context}\n---\n\nQuestion: {question}"
        text = self.llm.generate(
            prompt,
            system=SYSTEM_PROMPTS[retrieval.query_type],
            temperature=0.3,
            max_tokens=max_tokens,
        )
        return Answer(
            answer=text.strip(),
            query_type=retrieval.query_type,
            sources=retrieval.sources(),
            reasoning_path=retrieval.reasoning_path(),
            context=context,
            retrieval=retrieval,
        )
