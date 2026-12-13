"""Graph store: time-bounded add, update (close) and point-in-time queries."""

from datetime import date, datetime, timedelta, timezone

import pytest

from temporal_graphrag import Document, Entity, EntityType, GraphStore, Relation


@pytest.fixture
def store():
    s = GraphStore(":memory:")
    yield s
    s.close()


def _pair(store: GraphStore) -> tuple[str, str]:
    a = Entity(name="Team Atlas", entity_type=EntityType.ORGANIZATION)
    b = Entity(name="remote work", entity_type=EntityType.CONCEPT)
    store.add_entity(a)
    store.add_entity(b)
    return a.id, b.id


def test_relation_round_trips_validity_interval(store):
    a, b = _pair(store)
    rel = Relation(
        subject_id=a, predicate="adopted", object_id=b,
        valid_from=datetime(2023, 6, 19), valid_until=datetime(2025, 3, 10),
        source="note.md", confidence=0.9, metadata={"temporal_context": "June"},
    )
    store.add_relation(rel)
    got = store.get_relation(rel.id)
    assert got is not None
    assert got.valid_from == datetime(2023, 6, 19)
    assert got.valid_until == datetime(2025, 3, 10)
    assert got.metadata == {"temporal_context": "June"}


def test_invalidate_keeps_history_and_changes_snapshots(store):
    a, b = _pair(store)
    old = Relation(subject_id=a, predicate="adopted", object_id=b,
                   valid_from=datetime(2023, 6, 19))
    store.add_relation(old)
    assert [r.id for r in store.relations_at(datetime(2024, 1, 1))] == [old.id]

    store.invalidate_relation(old.id, datetime(2025, 3, 10))
    new = Relation(subject_id=a, predicate="ended", object_id=b,
                   valid_from=datetime(2025, 3, 10))
    store.add_relation(new)

    assert [r.predicate for r in store.relations_at(datetime(2024, 1, 1))] == ["adopted"]
    # Half-open interval: at the switch time only the new relation holds.
    assert [r.predicate for r in store.relations_at(datetime(2025, 3, 10))] == ["ended"]
    assert store.relations_at(datetime(2023, 1, 1)) == []
    # History is kept.
    assert [r.predicate for r in store.timeline(a)] == ["adopted", "ended"]
    stats = store.get_graph_stats()
    assert stats["relations"] == 2 and stats["open_relations"] == 1


def test_relations_for_entity_at_time(store):
    a, b = _pair(store)
    store.add_relation(Relation(subject_id=a, predicate="adopted", object_id=b,
                                valid_from=datetime(2023, 1, 1),
                                valid_until=datetime(2024, 1, 1)))
    assert len(store.get_relations_for_entity(a)) == 1
    assert len(store.get_relations_for_entity(a, at=datetime(2023, 6, 1))) == 1
    assert store.get_relations_for_entity(a, at=datetime(2024, 6, 1)) == []
    assert len(store.get_relations_for_entity(b, direction="incoming")) == 1
    assert store.get_relations_for_entity(b, direction="outgoing") == []


def test_temporal_range_query_uses_interval_overlap(store):
    a, b = _pair(store)
    store.add_relation(Relation(subject_id=a, predicate="adopted", object_id=b,
                                valid_from=datetime(2023, 1, 1),
                                valid_until=datetime(2023, 12, 31)))
    hit = store.get_temporal_relations(a, datetime(2023, 6, 1), datetime(2024, 6, 1))
    miss = store.get_temporal_relations(a, datetime(2024, 1, 1), datetime(2024, 6, 1))
    assert len(hit) == 1 and miss == []


def test_timezone_aware_input_is_stored_as_utc(store):
    a, b = _pair(store)
    jst = timezone(timedelta(hours=9))
    rel = Relation(subject_id=a, predicate="p", object_id=b,
                   valid_from=datetime(2024, 1, 1, 9, 0, tzinfo=jst))
    store.add_relation(rel)
    got = store.get_relation(rel.id)
    assert got is not None and got.valid_from == datetime(2024, 1, 1, 0, 0)


def test_update_entity_adds_alias_and_name_lookup_uses_it(store):
    e = Entity(name="Peter Drucker", entity_type=EntityType.PERSON)
    store.add_entity(e)
    e.aliases.append("Drucker")
    store.update_entity(e)
    assert store.get_entity_by_name("drucker").id == e.id
    assert store.get_entity_by_name("PETER DRUCKER").id == e.id
    assert store.get_entity_by_name("Adler") is None
    assert [x.id for x in store.find_similar_entities("druck")] == [e.id]


def test_document_with_yaml_date_metadata_is_stored(store):
    # Obsidian frontmatter "date: 2024-01-22" arrives as datetime.date.
    doc = Document(source="obsidian", source_path="a.md", title="A", content="x",
                   metadata={"date": date(2024, 1, 22), "tags": ["t"]}, content_hash="h1")
    store.add_document_record(doc)
    assert store.document_exists("h1")
    assert not store.document_exists("h2")


def test_file_backed_store_persists(tmp_path):
    path = tmp_path / "sub" / "g.duckdb"
    with GraphStore(path) as s:
        s.add_entity(Entity(name="Seneca", entity_type=EntityType.PERSON))
    with GraphStore(path) as s:
        assert s.get_entity_by_name("Seneca") is not None
