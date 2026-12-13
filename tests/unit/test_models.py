"""Tests for storage models."""

from temporal_graphrag.models import (
    Chunk,
    Document,
    Entity,
    EntityType,
    ExtractionResult,
    KnowledgeTriple,
    Relation,
)


def test_entity_creation():
    e = Entity(name="外山滋比古", entity_type=EntityType.PERSON)
    assert e.name == "外山滋比古"
    assert e.entity_type == EntityType.PERSON
    assert len(e.id) == 32  # uuid4 hex


def test_relation_creation():
    from datetime import datetime

    r = Relation(
        id="abc123",
        subject_id="s1",
        predicate="主張した",
        object_id="o1",
        valid_from=datetime(2025, 1, 1),
        source="思考の整理学",
        confidence=0.8,
    )
    assert r.valid_until is None
    assert r.confidence == 0.8


def test_document_creation():
    d = Document(
        id="doc1",
        source="obsidian",
        source_path="/notes/test.md",
        title="Test Note",
        content="Hello world",
        content_hash="abc123",
    )
    assert d.source == "obsidian"


def test_chunk_creation():
    c = Chunk(
        id="chunk1",
        document_id="doc1",
        content="Some text",
        chunk_index=0,
    )
    assert c.chunk_index == 0


def test_knowledge_triple():
    kt = KnowledgeTriple(
        subject="ドラッカー",
        relation="主張した",
        object="強みに集中すべき",
        source_book="経営者の条件",
        confidence=0.9,
    )
    assert kt.confidence == 0.9


def test_extraction_result():
    er = ExtractionResult(
        triples=[
            KnowledgeTriple(
                subject="A", relation="rel", object="B", confidence=0.7
            )
        ],
        entities=["A", "B"],
    )
    assert len(er.triples) == 1
    assert len(er.entities) == 2
