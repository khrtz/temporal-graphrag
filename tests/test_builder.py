"""GraphBuilder: entity resolution and the supersede policy."""

from datetime import datetime

from temporal_graphrag import (
    DuckDBVectorStore,
    ExtractionResult,
    GraphBuilder,
    GraphRAGConfig,
    GraphStore,
    KnowledgeTriple,
)


def _builder(fake_embedder, **cfg):
    store = GraphStore()
    vectors = DuckDBVectorStore(store.connection)
    return GraphBuilder(store, vectors, fake_embedder, GraphRAGConfig(**cfg)), store


def _ex(*triples, entities=None, labels=None):
    ts = [KnowledgeTriple(subject=s, relation=p, object=o, confidence=0.9) for s, p, o in triples]
    ents = entities or sorted({x for s, _, o in triples for x in (s, o)})
    return ExtractionResult(triples=ts, entities=ents, entity_labels=labels or {})


def test_later_statement_closes_earlier_one(fake_embedder):
    b, store = _builder(fake_embedder)
    b.add_extraction(_ex(("Team Atlas", "adopted", "remote work")),
                     source="2023.md", timestamp=datetime(2023, 6, 19))
    stats = b.add_extraction(_ex(("Team Atlas", "ended", "remote work")),
                             source="2025.md", timestamp=datetime(2025, 3, 10))
    assert stats.relations_closed == 1
    rels = store.get_all_relations()
    assert [(r.predicate, r.valid_until) for r in rels] == [
        ("adopted", datetime(2025, 3, 10)),
        ("ended", None),
    ]
    assert [c.kind for c in store.find_contradictions()] == ["change"]


def test_out_of_order_ingestion_gives_the_same_intervals(fake_embedder):
    b, store = _builder(fake_embedder)
    b.add_extraction(_ex(("Team Atlas", "ended", "remote work")),
                     timestamp=datetime(2025, 3, 10))
    b.add_extraction(_ex(("Team Atlas", "adopted", "remote work")),
                     timestamp=datetime(2023, 6, 19))
    got = {r.predicate: (r.valid_from, r.valid_until) for r in store.get_all_relations()}
    assert got == {
        "adopted": (datetime(2023, 6, 19), datetime(2025, 3, 10)),
        "ended": (datetime(2025, 3, 10), None),
    }


def test_repeated_statement_is_not_duplicated(fake_embedder):
    b, store = _builder(fake_embedder)
    b.add_extraction(_ex(("Drucker", "emphasized", "time")), timestamp=datetime(2023, 1, 1))
    stats = b.add_extraction(_ex(("Drucker", "Emphasized", "time")),
                             timestamp=datetime(2024, 1, 1))
    assert stats.relations_repeated == 1 and stats.relations_added == 0
    assert len(store.get_all_relations()) == 1


def test_policy_none_keeps_everything_open(fake_embedder):
    b, store = _builder(fake_embedder, supersede="none")
    b.add_extraction(_ex(("A", "supports", "B")), timestamp=datetime(2023, 1, 1))
    b.add_extraction(_ex(("A", "opposes", "B")), timestamp=datetime(2024, 1, 1))
    assert all(r.valid_until is None for r in store.get_all_relations())
    assert [c.kind for c in store.find_contradictions()] == ["conflict"]


def test_entities_resolve_by_exact_name_and_case(fake_embedder):
    b, store = _builder(fake_embedder)
    s1 = b.add_extraction(_ex(("Seneca", "wrote", "On the Shortness of Life"),
                              labels={"seneca": "person", "on the shortness of life": "book"}))
    assert s1.entities_added == 2
    b2 = GraphBuilder(store, b.vectors, fake_embedder)  # fresh cache, same database
    s2 = b2.add_extraction(_ex(("seneca", "emphasized", "time")))
    assert s2.entities_added == 1 and s2.entities_merged == 1
    seneca = store.get_entity_by_name("Seneca")
    assert seneca is not None and seneca.entity_type.value == "person"
    assert len(store.get_relations_for_entity(seneca.id)) == 2


def test_substring_candidate_merges_when_embedding_is_close(fake_embedder):
    b, store = _builder(fake_embedder, resolution_threshold=0.5)
    b.add_extraction(_ex(entities=["Individual Psychology"]))
    # New name inside an existing one.
    stats = b.add_extraction(_ex(entities=["Psychology"]))
    assert stats.entities_merged == 1
    # Existing name inside the new one (whole words only).
    stats = b.add_extraction(_ex(entities=["Individual Psychology school"]))
    assert stats.entities_merged == 1
    merged = store.get_entity_by_name("Individual Psychology")
    assert merged is not None
    assert merged.aliases == ["Psychology", "Individual Psychology school"]
    assert len(store.get_all_entities()) == 1


def test_reverse_containment_needs_whole_words():
    store = GraphStore()
    from temporal_graphrag import Entity, EntityType

    store.add_entity(Entity(name="art", entity_type=EntityType.CONCEPT))
    store.add_entity(Entity(name="Adler", entity_type=EntityType.PERSON))
    assert [e.name for e in store.find_similar_entities("Alfred Adler")] == ["Adler"]
    assert store.find_similar_entities("start") == []


def test_substring_candidate_rejected_below_threshold(fake_embedder):
    b, store = _builder(fake_embedder)  # 0.85
    b.add_extraction(_ex(entities=["remote work"]))
    stats = b.add_extraction(_ex(entities=["work"]))
    assert stats.entities_added == 1
    assert len(store.get_all_entities()) == 2


def test_unresolvable_triple_endpoint_is_skipped(fake_embedder):
    b, store = _builder(fake_embedder)
    ex = ExtractionResult(
        triples=[KnowledgeTriple(subject="Adler", relation="founded", object="zzz qqq",
                                 confidence=0.9)],
        entities=["Adler"],
    )
    stats = b.add_extraction(ex)
    assert stats.triples_skipped == 1 and stats.relations_added == 0
