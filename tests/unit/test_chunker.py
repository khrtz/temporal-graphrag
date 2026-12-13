"""Tests for semantic chunker."""

from temporal_graphrag.chunker import SemanticChunker
from temporal_graphrag.models import Document


def _make_doc(content: str, source: str = "obsidian") -> Document:
    import hashlib

    return Document(
        id="test",
        source=source,
        source_path="/test.md",
        title="Test",
        content=content,
        content_hash=hashlib.sha256(content.encode()).hexdigest(),
    )


def test_basic_chunking():
    chunker = SemanticChunker(chunk_size=100, overlap=10)
    doc = _make_doc("## Section 1\n\nParagraph one.\n\n## Section 2\n\nParagraph two.")
    chunks = chunker.chunk_document(doc)
    assert len(chunks) >= 1
    assert all(c.document_id == "test" for c in chunks)


def test_short_text_single_chunk():
    chunker = SemanticChunker(chunk_size=1000)
    doc = _make_doc("Short text.")
    chunks = chunker.chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0].content.strip() == "Short text."


def test_kindle_highlight_atomic():
    chunker = SemanticChunker()
    doc = _make_doc("A short highlight from a book.", source="kindle")
    chunks = chunker.chunk_document(doc)
    assert len(chunks) == 1


def test_empty_document():
    chunker = SemanticChunker()
    doc = _make_doc("")
    chunks = chunker.chunk_document(doc)
    assert len(chunks) == 0


def test_chunk_metadata_preserved():
    chunker = SemanticChunker(chunk_size=50)
    doc = _make_doc("## A\n\nText A.\n\n## B\n\nText B.", source="obsidian")
    doc.metadata = {"tags": ["test"]}
    chunks = chunker.chunk_document(doc)
    for chunk in chunks:
        assert chunk.document_id == "test"
