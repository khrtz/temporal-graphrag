"""High-level entry point: ingest notes, then ask questions."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any

from temporal_graphrag.builder import BuildStats, GraphBuilder
from temporal_graphrag.chunker import SemanticChunker
from temporal_graphrag.config import DEFAULT_CONFIG, GraphRAGConfig
from temporal_graphrag.connectors import KindleConnector, ObsidianConnector
from temporal_graphrag.embeddings import Embedder
from temporal_graphrag.extraction import EntityRecognizer, ExtractionPipeline, RelationExtractor
from temporal_graphrag.llm import LLM
from temporal_graphrag.models import Document
from temporal_graphrag.query import Answer, HybridRetriever, QueryEngine, QueryType, Retrieval
from temporal_graphrag.store import DBLike, GraphStore, connect
from temporal_graphrag.temporal import document_timestamp
from temporal_graphrag.vectors import DuckDBVectorStore, VectorStore

logger = logging.getLogger(__name__)


@dataclass
class IngestReport:
    documents: int = 0
    skipped: int = 0
    chunks: int = 0
    graph: BuildStats = field(default_factory=BuildStats)
    errors: list[str] = field(default_factory=list)


def _extraction_header(doc: Document) -> str:
    """Book and author for highlights, which rarely name them in the quoted text."""
    book = doc.metadata.get("book_title")
    if not book:
        return ""
    author = doc.metadata.get("author")
    return f'Highlight from "{book}"' + (f" by {author}" if author else "") + ":\n"


class TemporalGraphRAG:
    """Notes in, time-aware answers out.

    Without ``llm`` and ``ner`` the instance still chunks and embeds documents
    (vector search works); the knowledge graph is only built when both are given.
    """

    def __init__(
        self,
        db: DBLike = ":memory:",
        *,
        embedder: Embedder,
        llm: LLM | None = None,
        ner: EntityRecognizer | None = None,
        vectors: VectorStore | None = None,
        config: GraphRAGConfig = DEFAULT_CONFIG,
    ) -> None:
        self.config = config
        self._conn = connect(db)
        self._owns_conn = self._conn is not db
        self.store = GraphStore(self._conn)
        self.vectors: VectorStore = vectors or DuckDBVectorStore(self._conn)
        self.embedder = embedder
        self.llm = llm
        self.chunker = SemanticChunker(chunk_size=config.chunk_size, overlap=config.chunk_overlap)
        self.builder = GraphBuilder(self.store, self.vectors, embedder, config)
        self.extractor: ExtractionPipeline | None = None
        if llm is not None and ner is not None:
            self.extractor = ExtractionPipeline(
                ner, RelationExtractor(llm, threshold=config.relation_threshold)
            )
        self.engine = QueryEngine(HybridRetriever(self.store, self.vectors, embedder, config), llm)

    # ------------------------------------------------------------------ ingest

    def ingest_documents(self, documents: Iterable[Document]) -> IngestReport:
        """Chunk, embed and extract each new document (skips known content hashes).

        Documents are processed oldest first so that later statements close
        earlier ones in the right order.
        """
        report = IngestReport()
        dated = sorted(((document_timestamp(d), d) for d in documents), key=lambda p: p[0])
        for ts, doc in dated:
            if self.store.document_exists(doc.content_hash):
                report.skipped += 1
                continue
            try:
                self._ingest_one(doc, ts, report)
            except Exception as exc:  # keep going; report per document
                logger.exception("Failed to ingest %s", doc.source_path)
                report.errors.append(f"{doc.source_path}: {exc}")
        return report

    def _ingest_one(self, doc: Document, ts: datetime, report: IngestReport) -> None:
        chunks = self.chunker.chunk_document(doc)
        if chunks:
            vecs = self.embedder.embed_documents([c.content for c in chunks])
            self.vectors.add_chunks(chunks, vecs)
        if self.extractor is not None:
            header = _extraction_header(doc)
            for chunk in chunks:
                result = self.extractor.extract_from_chunk(header + chunk.content, doc.source_path)
                report.graph.merge(
                    self.builder.add_extraction(result, source=doc.source_path, timestamp=ts)
                )
        self.store.add_document_record(doc)
        report.documents += 1
        report.chunks += len(chunks)

    def ingest_obsidian(self, vault: str | Path) -> IngestReport:
        conn = ObsidianConnector(Path(vault))
        conn.connect()
        return self.ingest_documents(conn.fetch_documents())

    def ingest_kindle(self, path: str | Path) -> IngestReport:
        conn = KindleConnector(Path(path))
        conn.connect()
        return self.ingest_documents(conn.fetch_documents())

    def ingest_text(
        self,
        text: str,
        *,
        title: str,
        date: datetime | None = None,
        source_path: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> IngestReport:
        meta = dict(metadata or {})
        if date is not None:
            meta["date"] = date
        doc = Document(
            source="manual",
            source_path=source_path or title,
            title=title,
            content=text,
            metadata=meta,
            content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        )
        return self.ingest_documents([doc])

    # ------------------------------------------------------------------- query

    def retrieve(self, question: str, query_type: QueryType | None = None) -> Retrieval:
        """Classify and gather context without calling the LLM for an answer."""
        return self.engine.retrieve(question, query_type)

    def ask(self, question: str, *, query_type: QueryType | None = None) -> Answer:
        return self.engine.ask(question, query_type=query_type)

    # --------------------------------------------------------------- lifecycle

    def close(self) -> None:
        if self._owns_conn:
            self._conn.close()

    def __enter__(self) -> TemporalGraphRAG:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
