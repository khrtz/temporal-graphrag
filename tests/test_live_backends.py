"""Tests against real backends. Skipped by default; run with

    pytest -m ollama   # needs Ollama with qwen2.5:7b and nomic-embed-text
    pytest -m models   # downloads GLiNER and a sentence-transformers model
"""

import os

import pytest

from temporal_graphrag import (
    GlinerRecognizer,
    OllamaEmbedder,
    OllamaLLM,
    QueryType,
    SentenceTransformerEmbedder,
    TemporalGraphRAG,
    cosine_similarity,
)
from temporal_graphrag.extraction import RelationExtractionResult

from .conftest import EXAMPLES, DictNER, EXAMPLE_VOCAB

HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


@pytest.mark.ollama
def test_ollama_embedder_live():
    emb = OllamaEmbedder("nomic-embed-text", host=HOST)
    a, b, c = emb.embed_documents(["remote work", "working from home", "Seneca"])
    assert cosine_similarity(a, b) > cosine_similarity(a, c)


@pytest.mark.ollama
def test_ollama_structured_relations_live():
    llm = OllamaLLM("qwen2.5:7b", host=HOST)
    out = llm.generate_json(
        "Entities found: [Team Atlas, daily standups]\n\nText:\nTeam Atlas dropped daily "
        "standups.",
        RelationExtractionResult,
    )
    assert any(r.subject == "Team Atlas" for r in out.relations)


@pytest.mark.ollama
def test_pipeline_live_with_dictionary_ner():
    rag = TemporalGraphRAG(
        embedder=OllamaEmbedder("nomic-embed-text", host=HOST),
        llm=OllamaLLM("qwen2.5:7b", host=HOST),
        ner=DictNER(EXAMPLE_VOCAB),
    )
    rag.ingest_obsidian(EXAMPLES / "notes")
    assert rag.store.get_graph_stats()["relations"] > 0
    ans = rag.ask("How has Team Atlas changed over time?")
    assert ans.query_type == QueryType.TEMPORAL and ans.answer


@pytest.mark.models
def test_gliner_live():
    ents = GlinerRecognizer().extract("Alfred Adler founded Individual Psychology in Vienna.")
    assert "Alfred Adler" in {e.text for e in ents}


@pytest.mark.models
def test_sentence_transformer_live():
    emb = SentenceTransformerEmbedder()
    q = emb.embed_query("time management")
    d1, d2 = emb.embed_documents(["record where your time goes", "a recipe for bread"])
    assert cosine_similarity(q, d1) > cosine_similarity(q, d2)
