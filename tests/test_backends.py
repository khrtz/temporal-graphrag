"""Embedder and LLM clients against mocked HTTP servers, and the vector stores."""

import importlib
import importlib.util
import json

import httpx
import pytest
from pydantic import BaseModel

from temporal_graphrag import (
    Chunk,
    DuckDBVectorStore,
    LLMError,
    OllamaEmbedder,
    OllamaLLM,
    OpenAICompatibleLLM,
    SentenceTransformerEmbedder,
    cosine_similarity,
)
from temporal_graphrag.embeddings import default_prefixes


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


# ---------------------------------------------------------------- embedders


def test_sentence_transformer_rejects_ollama_tag():
    # The original server passed "nomic-embed-text" (an Ollama tag) to sentence-transformers.
    with pytest.raises(ValueError, match="Ollama tag"):
        SentenceTransformerEmbedder("nomic-embed-text")


def test_sentence_transformer_prefixes_and_lazy_load():
    emb = SentenceTransformerEmbedder("nomic-ai/nomic-embed-text-v1.5")
    assert (emb.query_prefix, emb.document_prefix) == ("search_query: ", "search_document: ")
    assert emb.trust_remote_code is True
    assert emb._model is None  # nothing downloaded at construction
    e5 = SentenceTransformerEmbedder()
    assert e5.model_name == "intfloat/multilingual-e5-small"
    assert (e5.query_prefix, e5.document_prefix) == ("query: ", "passage: ")
    plain = SentenceTransformerEmbedder("org/model", prefixes=("", ""))
    assert plain.query_prefix == ""


def test_default_prefixes_unknown_model():
    assert default_prefixes("mxbai-embed-large") == ("", "")


def test_ollama_embedder_uses_batched_endpoint():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append((req.url.path, body))
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0] for _ in body["input"]]})

    emb = OllamaEmbedder("nomic-embed-text", client=_client(handler))
    vecs = emb.embed_documents(["a", "b"])
    q = emb.embed_query("c")
    assert vecs == [[0.6, 0.8], [0.6, 0.8]]  # normalised
    assert q == [0.6, 0.8]
    assert seen[0] == ("/api/embed", {"model": "nomic-embed-text",
                                      "input": ["search_document: a", "search_document: b"]})
    assert seen[1][1]["input"] == ["search_query: c"]


def test_ollama_embedder_falls_back_to_legacy_endpoint():
    paths = []

    def handler(req: httpx.Request) -> httpx.Response:
        paths.append(req.url.path)
        if req.url.path == "/api/embed":
            return httpx.Response(404, json={"error": "not found"})
        body = json.loads(req.content)
        assert body["model"] == "m" and body["prompt"] in ("x", "y")
        return httpx.Response(200, json={"embedding": [1.0, 0.0]})

    emb = OllamaEmbedder("m", client=_client(handler))
    assert emb.embed_documents(["x", "y"]) == [[1.0, 0.0], [1.0, 0.0]]
    emb.embed_query("x")
    assert paths == ["/api/embed", "/api/embeddings", "/api/embeddings", "/api/embeddings"]


def test_cli_module_imports():
    # The original CLI imported an OllamaEmbedder that did not exist.
    cli = importlib.import_module("temporal_graphrag.cli")
    assert cli.OllamaEmbedder is OllamaEmbedder


def test_cosine_similarity():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([0, 0], [1, 0]) == 0.0


# --------------------------------------------------------------------- LLMs


class Pair(BaseModel):
    a: str
    b: int


def test_ollama_llm_generate_json_sends_schema_and_retries():
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        calls.append(body)
        content = "not json" if len(calls) == 1 else '{"a": "x", "b": 2}'
        return httpx.Response(200, json={"message": {"content": content}})

    llm = OllamaLLM("m", client=_client(handler))
    assert llm.generate_json("p", Pair, system="s") == Pair(a="x", b=2)
    assert calls[0]["format"]["properties"].keys() == {"a", "b"}
    assert calls[0]["messages"][0] == {"role": "system", "content": "s"}
    assert len(calls) == 2


def test_ollama_llm_gives_up_after_retries():
    def handler(req):
        return httpx.Response(200, json={"message": {"content": "{}"}})

    with pytest.raises(LLMError):
        OllamaLLM("m", retries=0, client=_client(handler)).generate_json("p", Pair)


def test_ollama_llm_generate_options():
    def handler(req):
        body = json.loads(req.content)
        assert "format" not in body
        assert body["options"] == {"temperature": 0.3, "num_predict": 10}
        return httpx.Response(200, json={"message": {"content": " hi "}})

    assert OllamaLLM("m", client=_client(handler)).generate(
        "p", temperature=0.3, max_tokens=10
    ) == " hi "


def test_openai_compatible_llm():
    def handler(req):
        assert req.url.path == "/v1/chat/completions"
        body = json.loads(req.content)
        if "response_format" in body:
            assert body["response_format"]["json_schema"]["name"] == "Pair"
            content = '```json\n{"a": "y", "b": 3}\n```'
        else:
            content = "plain"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    llm = OpenAICompatibleLLM("m", base_url="http://x/v1", client=_client(handler))
    assert llm.generate("p") == "plain"
    assert llm.generate_json("p", Pair) == Pair(a="y", b=3)


# ------------------------------------------------------------ vector stores


def _chunks():
    return [
        Chunk(id=f"c{i}", document_id="d", content=t, chunk_index=i,
              metadata={"source_path": f"{i}.md"})
        for i, t in enumerate(["north", "east", "north-east"])
    ]


VECS = [[1.0, 0.0], [0.0, 1.0], [0.7071, 0.7071]]


def _check_store(vs):
    vs.add_chunks(_chunks(), VECS)
    assert vs.chunk_count() == 3
    hits = vs.search_chunks([1.0, 0.1], k=2)
    assert [h.chunk_id for h in hits] == ["c0", "c2"]
    assert hits[0].metadata["source_path"] == "0.md"
    assert hits[0].score > hits[1].score
    vs.add_entity("e1", "Drucker", [1.0, 0.0])
    vs.add_entity("e2", "Adler", [0.0, 1.0])
    eid, sim = vs.nearest_entity([0.9, 0.1])
    assert eid == "e1" and sim == pytest.approx(0.9939, abs=1e-3)
    with pytest.raises(ValueError):
        vs.add_chunks(_chunks(), VECS[:1])


def test_duckdb_vector_store():
    vs = DuckDBVectorStore()
    assert vs.nearest_entity([1.0, 0.0]) is None
    _check_store(vs)


@pytest.mark.skipif(importlib.util.find_spec("chromadb") is None, reason="chromadb not installed")
def test_chroma_vector_store(tmp_path):
    from temporal_graphrag import ChromaVectorStore

    vs = ChromaVectorStore(tmp_path / "chroma")
    assert vs.nearest_entity([1.0, 0.0]) is None
    _check_store(vs)
