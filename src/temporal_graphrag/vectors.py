"""Vector indexes for chunks and entity names.

``DuckDBVectorStore`` keeps vectors in the same DuckDB file as the graph and
scans them with ``list_cosine_similarity``; that is enough for a personal note
collection (thousands of chunks) and needs no extra dependency.
``ChromaVectorStore`` (extra ``[chroma]``) uses an HNSW index instead.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from temporal_graphrag.models import Chunk, ChunkHit
from temporal_graphrag.store import DBLike, connect

logger = logging.getLogger(__name__)


@runtime_checkable
class VectorStore(Protocol):
    def add_chunks(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        ...

    def search_chunks(self, embedding: Sequence[float], k: int = 8) -> list[ChunkHit]:
        ...

    def add_entity(self, entity_id: str, name: str, embedding: Sequence[float]) -> None:
        ...

    def nearest_entity(self, embedding: Sequence[float]) -> tuple[str, float] | None:
        """Closest entity id and its cosine similarity, or None if the index is empty."""
        ...

    def chunk_count(self) -> int:
        ...


def _chunk_meta(chunk: Chunk) -> dict[str, Any]:
    return {"document_id": chunk.document_id, "chunk_index": chunk.chunk_index, **chunk.metadata}


class DuckDBVectorStore:
    """Brute-force cosine search over vectors stored in DuckDB."""

    def __init__(self, db: DBLike = ":memory:") -> None:
        self._conn = connect(db)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS chunk_vectors (
                id VARCHAR PRIMARY KEY,
                content VARCHAR NOT NULL,
                metadata JSON,
                embedding FLOAT[] NOT NULL
            )
        """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS entity_vectors (
                id VARCHAR PRIMARY KEY,
                name VARCHAR NOT NULL,
                embedding FLOAT[] NOT NULL
            )
        """)

    def add_chunks(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        for chunk, emb in zip(chunks, embeddings):
            self._conn.execute(
                "INSERT OR REPLACE INTO chunk_vectors VALUES (?, ?, ?, ?)",
                [
                    chunk.id,
                    chunk.content,
                    json.dumps(_chunk_meta(chunk), ensure_ascii=False, default=str),
                    [float(x) for x in emb],
                ],
            )

    def search_chunks(self, embedding: Sequence[float], k: int = 8) -> list[ChunkHit]:
        rows = self._conn.execute(
            "SELECT id, content, metadata, "
            "list_cosine_similarity(embedding, ?::FLOAT[]) AS score "
            "FROM chunk_vectors ORDER BY score DESC LIMIT ?",
            [[float(x) for x in embedding], k],
        ).fetchall()
        return [
            ChunkHit(chunk_id=r[0], content=r[1], metadata=json.loads(r[2] or "{}"), score=r[3])
            for r in rows
        ]

    def add_entity(self, entity_id: str, name: str, embedding: Sequence[float]) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO entity_vectors VALUES (?, ?, ?)",
            [entity_id, name, [float(x) for x in embedding]],
        )

    def nearest_entity(self, embedding: Sequence[float]) -> tuple[str, float] | None:
        row = self._conn.execute(
            "SELECT id, list_cosine_similarity(embedding, ?::FLOAT[]) AS score "
            "FROM entity_vectors ORDER BY score DESC LIMIT 1",
            [[float(x) for x in embedding]],
        ).fetchone()
        return None if row is None else (row[0], float(row[1]))

    def chunk_count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()
        return int(row[0]) if row else 0


class ChromaVectorStore:
    """ChromaDB persistent collections with cosine distance (extra ``[chroma]``)."""

    def __init__(self, persist_dir: str | Path) -> None:
        import chromadb

        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._chunks = self._client.get_or_create_collection(
            name="chunks", metadata={"hnsw:space": "cosine"}
        )
        self._entities = self._client.get_or_create_collection(
            name="entities", metadata={"hnsw:space": "cosine"}
        )

    @staticmethod
    def _flat(meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
        # Chroma metadata values must be scalars.
        return {
            k: v if isinstance(v, (str, int, float, bool)) else json.dumps(v, default=str)
            for k, v in meta.items()
            if v is not None
        }

    def add_chunks(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        self._chunks.upsert(
            ids=[c.id for c in chunks],
            embeddings=[[float(x) for x in e] for e in embeddings],
            documents=[c.content for c in chunks],
            metadatas=[self._flat(_chunk_meta(c)) for c in chunks],
        )

    def search_chunks(self, embedding: Sequence[float], k: int = 8) -> list[ChunkHit]:
        count = self._chunks.count()
        if count == 0:
            return []
        res = self._chunks.query(
            query_embeddings=[[float(x) for x in embedding]],
            n_results=min(k, count),
            include=["documents", "metadatas", "distances"],
        )
        ids = res["ids"][0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        return [
            ChunkHit(
                chunk_id=ids[i],
                content=docs[i] or "",
                metadata=dict(metas[i] or {}),
                score=1.0 - float(dists[i]),
            )
            for i in range(len(ids))
        ]

    def add_entity(self, entity_id: str, name: str, embedding: Sequence[float]) -> None:
        self._entities.upsert(
            ids=[entity_id],
            embeddings=[[float(x) for x in embedding]],
            documents=[name],
            metadatas=[{"name": name}],
        )

    def nearest_entity(self, embedding: Sequence[float]) -> tuple[str, float] | None:
        if self._entities.count() == 0:
            return None
        res = self._entities.query(
            query_embeddings=[[float(x) for x in embedding]], n_results=1, include=["distances"]
        )
        if not res["ids"] or not res["ids"][0]:
            return None
        return res["ids"][0][0], 1.0 - float((res.get("distances") or [[1.0]])[0][0])

    def chunk_count(self) -> int:
        return int(self._chunks.count())
