"""Pluggable embedders: sentence-transformers (Hugging Face IDs) and Ollama.

Model names differ per backend. ``nomic-embed-text`` is an Ollama model tag;
the same model on Hugging Face is ``nomic-ai/nomic-embed-text-v1.5``. Passing
an Ollama tag to sentence-transformers fails, which is why the two backends
are separate classes.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import httpx

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# Task prefixes some embedding models are trained with: (query, document).
_KNOWN_PREFIXES: dict[str, tuple[str, str]] = {
    "nomic-embed-text": ("search_query: ", "search_document: "),
    "nomic-ai/nomic-embed-text": ("search_query: ", "search_document: "),
    "intfloat/multilingual-e5": ("query: ", "passage: "),
    "intfloat/e5": ("query: ", "passage: "),
}


def default_prefixes(model_name: str) -> tuple[str, str]:
    """Return the (query, document) prefixes a known model expects, else empty strings."""
    for key, prefixes in _KNOWN_PREFIXES.items():
        if model_name.startswith(key):
            return prefixes
    return ("", "")


@runtime_checkable
class Embedder(Protocol):
    """Anything that turns text into vectors."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Vectors for passages to be stored (chunks, entity names)."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Vector for a search query."""
        ...


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return [float(x) for x in vec]
    return [float(x) / norm for x in vec]


class SentenceTransformerEmbedder:
    """Local embeddings through ``sentence-transformers`` (extra ``[st]``).

    ``model_name`` must be a Hugging Face model ID. The default is a small
    multilingual model (Japanese and English notes in one index).
    ``prefixes=None`` picks the task prefixes a known model expects.
    """

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        *,
        prefixes: tuple[str, str] | None = None,
        device: str | None = None,
        batch_size: int = 32,
        trust_remote_code: bool = False,
    ) -> None:
        if "/" not in model_name:
            raise ValueError(
                f"{model_name!r} looks like an Ollama tag, not a Hugging Face model ID. "
                "Use OllamaEmbedder for Ollama models, or pass an ID such as "
                "'nomic-ai/nomic-embed-text-v1.5'."
            )
        self.model_name = model_name
        self.query_prefix, self.document_prefix = (
            prefixes if prefixes is not None else default_prefixes(model_name)
        )
        self.device = device
        self.batch_size = batch_size
        # nomic-ai models ship custom code; opt in automatically for them.
        self.trust_remote_code = trust_remote_code or model_name.startswith("nomic-ai/")
        self._model: SentenceTransformer | None = None

    def _load(self) -> SentenceTransformer:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model %s", self.model_name)
            self._model = SentenceTransformer(
                self.model_name, device=self.device, trust_remote_code=self.trust_remote_code
            )
        return self._model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._load().encode(
            texts, normalize_embeddings=True, batch_size=self.batch_size
        )
        return [[float(x) for x in v] for v in vectors]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self.query_prefix + text])[0]


class OllamaEmbedder:
    """Embeddings from an Ollama server.

    Uses the batched ``/api/embed`` endpoint and falls back to the older
    one-text-per-request ``/api/embeddings`` when the server does not have it.
    """

    def __init__(
        self,
        model: str = "nomic-embed-text",
        *,
        host: str = "http://localhost:11434",
        prefixes: tuple[str, str] | None = None,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.query_prefix, self.document_prefix = (
            prefixes if prefixes is not None else default_prefixes(model)
        )
        self._client = client or httpx.Client(timeout=timeout)
        self._legacy = False

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self._legacy:
            resp = self._client.post(
                f"{self.host}/api/embed", json={"model": self.model, "input": texts}
            )
            if resp.status_code != 404:
                resp.raise_for_status()
                data: dict[str, Any] = resp.json()
                return [_normalize(v) for v in data["embeddings"]]
            logger.info("/api/embed not available; using /api/embeddings")
            self._legacy = True
        out: list[list[float]] = []
        for text in texts:
            resp = self._client.post(
                f"{self.host}/api/embeddings", json={"model": self.model, "prompt": text}
            )
            resp.raise_for_status()
            out.append(_normalize(resp.json()["embedding"]))
        return out

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]
