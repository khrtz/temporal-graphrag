"""Tests for DuckDB graph store."""

from datetime import datetime

import pytest

from temporal_graphrag.store import GraphStore
from temporal_graphrag.models import Entity, EntityType, Relation


@pytest.fixture
def store(tmp_path):
    db_path = tmp_path / "test.duckdb"
    s = GraphStore(db_path)
    yield s
    s.close()


def test_add_and_get_entity(store):
    entity = Entity(name="ドラッカー", entity_type=EntityType.PERSON)
    store.add_entity(entity)

    result = store.get_entity_by_name("ドラッカー")
    assert result is not None
    assert result.name == "ドラッカー"
    assert result.entity_type == EntityType.PERSON


def test_add_and_get_relation(store):
    e1 = Entity(name="A", entity_type=EntityType.PERSON)
    e2 = Entity(name="B", entity_type=EntityType.CONCEPT)
    store.add_entity(e1)
    store.add_entity(e2)

    rel = Relation(
        id="r1",
        subject_id=e1.id,
        predicate="主張した",
        object_id=e2.id,
        valid_from=datetime(2025, 1, 1),
        source="test",
        confidence=0.8,
    )
    store.add_relation(rel)

    rels = store.get_relations_for_entity(e1.id)
    assert len(rels) == 1
    assert rels[0].predicate == "主張した"


def test_graph_stats(store):
    e1 = Entity(name="X", entity_type=EntityType.CONCEPT)
    store.add_entity(e1)

    stats = store.get_graph_stats()
    assert stats["entities"] >= 1


def test_traverse(store):
    e1 = Entity(name="A", entity_type=EntityType.PERSON)
    e2 = Entity(name="B", entity_type=EntityType.CONCEPT)
    e3 = Entity(name="C", entity_type=EntityType.CONCEPT)
    store.add_entity(e1)
    store.add_entity(e2)
    store.add_entity(e3)

    store.add_relation(Relation(
        id="r1", subject_id=e1.id, predicate="knows",
        object_id=e2.id, valid_from=datetime.now(), source="test", confidence=0.9,
    ))
    store.add_relation(Relation(
        id="r2", subject_id=e2.id, predicate="related_to",
        object_id=e3.id, valid_from=datetime.now(), source="test", confidence=0.8,
    ))

    paths = store.traverse(e1.id, max_hops=2)
    assert len(paths) > 0


def test_find_contradictions(store):
    e1 = Entity(name="Self", entity_type=EntityType.PERSON)
    e2 = Entity(name="Remote Work", entity_type=EntityType.CONCEPT)
    store.add_entity(e1)
    store.add_entity(e2)

    store.add_relation(Relation(
        id="r1", subject_id=e1.id, predicate="supports",
        object_id=e2.id, valid_from=datetime(2025, 3, 1), source="note1", confidence=0.9,
    ))
    store.add_relation(Relation(
        id="r2", subject_id=e1.id, predicate="opposes",
        object_id=e2.id, valid_from=datetime(2026, 1, 1), source="note2", confidence=0.8,
    ))

    contradictions = store.find_contradictions(e1.id)
    assert len(contradictions) >= 1
