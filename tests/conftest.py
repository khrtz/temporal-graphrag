"""Fake embedder / LLM / NER so the whole pipeline runs without models."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypeVar

import pytest
from pydantic import BaseModel

from temporal_graphrag.models import NamedEntity

T = TypeVar("T", bound=BaseModel)

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


class FakeEmbedder:
    """Character-trigram hashing: strings that share trigrams get similar vectors."""

    dim = 128

    def _vec(self, text: str) -> list[float]:
        t = f"  {text.lower()}  "
        v = [0.0] * self.dim
        for i in range(len(t) - 2):
            h = int(hashlib.md5(t[i : i + 3].encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class DictNER:
    """Finds a fixed vocabulary of entity names in the text."""

    def __init__(self, vocab: dict[str, str]) -> None:
        self.vocab = vocab

    def extract(self, text: str) -> list[NamedEntity]:
        low = text.lower()
        return [
            NamedEntity(text=name, label=label, score=0.9)
            for name, label in self.vocab.items()
            if name.lower() in low
        ]


class ScriptedLLM:
    """generate() returns ``answer``; generate_json() asks ``relations_for(prompt)``."""

    def __init__(
        self,
        relations_for: Callable[[str], list[dict[str, object]]] | None = None,
        answer: str = "fake answer",
        classify_as: str = "simple",
    ) -> None:
        self.relations_for = relations_for or (lambda _p: [])
        self.answer = answer
        self.classify_as = classify_as
        self.prompts: list[tuple[str | None, str]] = []

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        self.prompts.append((system, prompt))
        if prompt.startswith("Classify this user query"):
            return self.classify_as
        return self.answer

    def generate_json(self, prompt: str, schema: type[T], *, system: str | None = None) -> T:
        self.prompts.append((system, prompt))
        return schema.model_validate_json(json.dumps({"relations": self.relations_for(prompt)}))


# Vocabulary and rules that mimic what NER + an LLM would pull out of examples/notes.
EXAMPLE_VOCAB = {
    "Peter Drucker": "person",
    "Drucker": "person",
    "Alfred Adler": "person",
    "Adler": "person",
    "Seneca": "person",
    "Team Atlas": "organization",
    "daily standups": "technique",
    "written updates": "technique",
    "remote work": "concept",
    "time": "concept",
    "contribution": "concept",
    "social interest": "concept",
    "Individual Psychology": "theory",
    "The Effective Executive": "book",
    "On the Shortness of Life": "book",
}

_RULES: list[tuple[str, str, str, str]] = [
    (r"Team Atlas adopted daily standups", "Team Atlas", "adopted", "daily standups"),
    (r"Team Atlas dropped daily standups", "Team Atlas", "dropped", "daily standups"),
    (r"written updates", "Team Atlas", "uses", "written updates"),
    (r"Team Atlas adopted remote work", "Team Atlas", "adopted", "remote work"),
    (r"Team Atlas ended fully remote work", "Team Atlas", "ended", "remote work"),
    (r"The Effective Executive by Peter Drucker", "Peter Drucker", "wrote",
     "The Effective Executive"),
    (r"Drucker treats time", "Drucker", "emphasized", "time"),
    (r"Alfred Adler founded Individual Psychology", "Alfred Adler", "founded",
     "Individual Psychology"),
    (r"Both Drucker and Adler put contribution", "Drucker", "emphasized", "contribution"),
    (r"Both Drucker and Adler put contribution", "Adler", "emphasized", "contribution"),
    (r"Adler treats social interest", "Alfred Adler", "linked", "social interest"),
    (r"Seneca wrote On the Shortness of Life", "Seneca", "wrote", "On the Shortness of Life"),
    (r"Seneca argues that life", "Seneca", "emphasized", "time"),
]


def example_relations(prompt: str) -> list[dict[str, object]]:
    text = prompt.split("Text:\n", 1)[-1]
    return [
        {"subject": s, "predicate": p, "object": o, "confidence": 0.9}
        for pattern, s, p, o in _RULES
        if re.search(pattern, text)
    ]


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def example_ner() -> DictNER:
    return DictNER(EXAMPLE_VOCAB)


@pytest.fixture
def example_llm() -> ScriptedLLM:
    return ScriptedLLM(example_relations, answer="answer from the fake LLM")
