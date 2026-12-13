"""temporal-graphrag: a time-aware knowledge graph and GraphRAG over personal notes."""

from temporal_graphrag.builder import BuildStats, GraphBuilder
from temporal_graphrag.chunker import SemanticChunker
from temporal_graphrag.config import DEFAULT_CONFIG, GraphRAGConfig
from temporal_graphrag.connectors import KindleConnector, ObsidianConnector
from temporal_graphrag.embeddings import (
    Embedder,
    OllamaEmbedder,
    SentenceTransformerEmbedder,
    cosine_similarity,
)
from temporal_graphrag.extraction import (
    EntityRecognizer,
    ExtractionPipeline,
    GlinerRecognizer,
    RelationExtractor,
)
from temporal_graphrag.llm import LLM, LLMError, OllamaLLM, OpenAICompatibleLLM
from temporal_graphrag.models import (
    Chunk,
    ChunkHit,
    Contradiction,
    Document,
    Entity,
    EntityType,
    ExtractionResult,
    KnowledgeTriple,
    NamedEntity,
    PathStep,
    Relation,
)
from temporal_graphrag.query import (
    Answer,
    HybridRetriever,
    QueryEngine,
    QueryType,
    Retrieval,
    classify,
    classify_fast,
)
from temporal_graphrag.rag import IngestReport, TemporalGraphRAG
from temporal_graphrag.store import GraphStore
from temporal_graphrag.temporal import document_timestamp, extract_temporal_context
from temporal_graphrag.vectors import ChromaVectorStore, DuckDBVectorStore, VectorStore

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_CONFIG",
    "LLM",
    "Answer",
    "BuildStats",
    "ChromaVectorStore",
    "Chunk",
    "ChunkHit",
    "Contradiction",
    "Document",
    "DuckDBVectorStore",
    "Embedder",
    "Entity",
    "EntityRecognizer",
    "EntityType",
    "ExtractionPipeline",
    "ExtractionResult",
    "GlinerRecognizer",
    "GraphBuilder",
    "GraphRAGConfig",
    "GraphStore",
    "HybridRetriever",
    "IngestReport",
    "KindleConnector",
    "KnowledgeTriple",
    "LLMError",
    "NamedEntity",
    "ObsidianConnector",
    "OllamaEmbedder",
    "OllamaLLM",
    "OpenAICompatibleLLM",
    "PathStep",
    "QueryEngine",
    "QueryType",
    "Relation",
    "RelationExtractor",
    "Retrieval",
    "SemanticChunker",
    "SentenceTransformerEmbedder",
    "TemporalGraphRAG",
    "VectorStore",
    "__version__",
    "classify",
    "classify_fast",
    "cosine_similarity",
    "document_timestamp",
    "extract_temporal_context",
]
