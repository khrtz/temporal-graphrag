"""End to end over examples/ with the fake embedder, NER and LLM."""

from datetime import datetime

import pytest

from temporal_graphrag import QueryType, TemporalGraphRAG, classify
from temporal_graphrag.temporal import extract_dates, extract_temporal_context

from .conftest import EXAMPLES, DictNER, ScriptedLLM


@pytest.fixture
def rag(fake_embedder, example_ner, example_llm):
    r = TemporalGraphRAG(embedder=fake_embedder, llm=example_llm, ner=example_ner)
    report = r.ingest_obsidian(EXAMPLES / "notes")
    assert report.documents == 8 and report.errors == []
    yield r
    r.close()


def _names(rag, rels):
    names = rag.store.entity_names()
    return [(names[r.subject_id], r.predicate, names[r.object_id]) for r in rels]


def test_ingest_builds_graph_with_note_dates(rag):
    atlas = rag.store.get_entity_by_name("Team Atlas")
    timeline = rag.store.timeline(atlas.id)
    got = [(r.valid_from.date().isoformat(), r.predicate, r.valid_until) for r in timeline]
    assert got[0] == ("2023-04-03", "adopted", datetime(2024, 6, 5))  # standups closed
    assert ("2023-06-19", "adopted", datetime(2025, 3, 10)) in got  # remote work closed
    assert ("2025-03-10", "ended", None) in got
    assert all(r.source.endswith(".md") for r in timeline)


def test_snapshots_differ_by_time(rag):
    before = set(_names(rag, rag.store.relations_at(datetime(2024, 1, 1))))
    after = set(_names(rag, rag.store.relations_at(datetime(2025, 6, 1))))
    assert ("Team Atlas", "adopted", "remote work") in before
    assert ("Team Atlas", "adopted", "remote work") not in after
    assert ("Team Atlas", "ended", "remote work") in after


def test_reingest_skips_known_notes(rag):
    report = rag.ingest_obsidian(EXAMPLES / "notes")
    assert report.documents == 0 and report.skipped == 8


def test_relational_question_finds_path(rag):
    r = rag.retrieve("What do Drucker and Adler have in common?")
    assert r.query_type == QueryType.RELATIONAL
    assert [e.name for e in r.entities][:2] == ["Drucker", "Adler"]
    assert r.paths, "expected a path through 'contribution'"
    assert "contribution" in r.describe_path(r.paths[0])


def test_temporal_question_returns_ordered_timeline(rag):
    r = rag.retrieve("How has Team Atlas changed over time?")
    assert r.query_type == QueryType.TEMPORAL
    dates = [x.valid_from for x in r.timeline]
    assert dates == sorted(dates) and len(dates) >= 4
    assert "[2023-06-19 .. 2025-03-10] Team Atlas --adopted--> remote work" in r.to_context()


def test_contradiction_question_reports_changes(rag):
    r = rag.retrieve("Are there contradictions in my notes?")
    assert r.query_type == QueryType.CONTRADICTION
    pairs = {(c.relation_a.predicate, c.relation_b.predicate, c.kind) for c in r.contradictions}
    assert ("adopted", "dropped", "change") in pairs
    assert ("adopted", "ended", "change") in pairs


def test_exploratory_question_lists_hubs(rag):
    r = rag.retrieve("What themes run through my notes?")
    assert r.query_type == QueryType.EXPLORATORY
    assert r.hubs[0][0] == "Team Atlas"
    assert r.stats["documents"] == 8


def test_ask_sends_names_not_ids_and_returns_sources(rag, example_llm):
    ans = rag.ask("How has Team Atlas changed over time?")
    assert ans.answer == "answer from the fake LLM"
    system, prompt = example_llm.prompts[-1]
    assert "timeline" in system.lower()
    assert "Team Atlas --dropped--> daily standups" in prompt
    atlas = rag.store.get_entity_by_name("Team Atlas")
    assert atlas.id not in prompt
    assert "2024-06-05-atlas-written-updates.md" in ans.sources
    assert ans.reasoning_path


def test_simple_question_uses_vector_search(rag):
    r = rag.retrieve("Seneca On the Shortness of Life")
    assert r.query_type == QueryType.SIMPLE
    assert r.chunks[0].metadata["source_path"] == "2024-03-08-seneca-time.md"


def test_kindle_ingest_uses_added_on_date(fake_embedder):
    with TemporalGraphRAG(embedder=fake_embedder) as r:
        report = r.ingest_kindle(EXAMPLES / "kindle" / "My Clippings.txt")
        assert report.documents == 2
        assert r.vectors.chunk_count() == 2
        # No LLM / NER given: vector search only, no graph.
        assert r.store.get_graph_stats()["entities"] == 0
        with pytest.raises(ValueError):
            r.ask("anything")


def test_ingest_text_with_explicit_date(fake_embedder, example_ner, example_llm):
    with TemporalGraphRAG(embedder=fake_embedder, llm=example_llm, ner=example_ner) as r:
        r.ingest_text("Team Atlas adopted remote work.", title="t", date=datetime(2020, 5, 1))
        rel = r.store.get_all_relations()[0]
        assert rel.valid_from == datetime(2020, 5, 1)


def test_classify_uses_llm_only_without_keyword():
    llm = ScriptedLLM(classify_as="relational")
    assert classify("What are the contradictions?", llm) == QueryType.CONTRADICTION
    assert classify("Tell me about Seneca", llm) == QueryType.RELATIONAL
    assert classify("Tell me about Seneca") == QueryType.SIMPLE
    assert classify("Tell me about Seneca", ScriptedLLM(classify_as="no idea")) == QueryType.SIMPLE


def test_temporal_context_prefers_metadata_over_text():
    assert extract_temporal_context("published 1954-01-01", {"date": "2024-02-03"}) == datetime(
        2024, 2, 3
    )
    assert extract_temporal_context("2024年3月5日に読んだ") == datetime(2024, 3, 5)
    assert extract_temporal_context("I read 3 chapters") is None  # no invented dates
    assert extract_dates("Added on Sunday, March 10, 2024")[0].date().isoformat() == "2024-03-10"


def test_llm_endpoints_found_in_text_become_entities(fake_embedder):
    from temporal_graphrag import ExtractionPipeline, RelationExtractor

    def rels(_prompt):
        return [
            {"subject": "Team Atlas", "predicate": "adopted", "object": "remote work",
             "confidence": 0.9},
            {"subject": "Team Atlas", "predicate": "invented", "object": "time travel",
             "confidence": 0.9},
            {"subject": "everyone", "predicate": "likes", "object": "Team Atlas",
             "confidence": 0.9},
            {"subject": "office", "predicate": "is", "object": "Everyone left the office today",
             "confidence": 0.9},
        ]

    ner = DictNER({"Team Atlas": "organization", "everyone": "person", "office": "concept"})
    pipe = ExtractionPipeline(ner, RelationExtractor(ScriptedLLM(rels)))
    out = pipe.extract_from_chunk(
        "Team Atlas adopted remote work. Everyone left the office today."
    )
    # "remote work" occurs in the text; "time travel" does not; "everyone" is a stop word;
    # the five-word clause is too long to be an entity.
    assert out.entities == ["Team Atlas", "office", "remote work"]
    assert [(t.subject, t.object) for t in out.triples] == [
        ("Team Atlas", "remote work"),
        ("Team Atlas", "time travel"),
        ("office", "Everyone left the office today"),
    ]
    strict = ExtractionPipeline(ner, RelationExtractor(ScriptedLLM(rels)),
                                ground_llm_entities=False)
    assert "remote work" not in strict.extract_from_chunk("Team Atlas adopted remote work.").entities


def test_kindle_highlights_get_book_and_author_for_extraction(fake_embedder):
    llm = ScriptedLLM()
    ner = DictNER({"Marcus Aurelius": "person", "Death": "concept"})
    with TemporalGraphRAG(embedder=fake_embedder, llm=llm, ner=ner) as r:
        r.ingest_kindle(EXAMPLES / "kindle" / "My Clippings.txt")
    texts = [p for _, p in llm.prompts]
    assert any('Highlight from "Meditations" by Marcus Aurelius' in t for t in texts)


def test_minimal_example_runs(tmp_path, monkeypatch, capsys):
    import runpy

    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(EXAMPLES / "minimal.py"), run_name="__main__")
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "2024-01-01 ['Team Atlas adopted remote work']"
    assert out[2] == "Drucker -> contribution -> Adler"
    assert out[3] == "change adopted 2025-03-10 00:00:00 | ended"
