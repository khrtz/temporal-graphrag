"""Path search (BFS) and contradiction detection on a hand-built graph."""

from datetime import datetime

import pytest

from temporal_graphrag import Entity, EntityType, GraphStore, Relation


def _ent(store: GraphStore, name: str) -> str:
    e = Entity(name=name, entity_type=EntityType.CONCEPT)
    store.add_entity(e)
    return e.id


def _rel(store, s, p, o, start, end=None, src="n.md"):
    r = Relation(subject_id=s, predicate=p, object_id=o, valid_from=start,
                 valid_until=end, source=src)
    store.add_relation(r)
    return r


@pytest.fixture
def graph():
    """Drucker -> time <- Seneca ; Drucker -> contribution <- Adler ; Adler -> X (2023 only)."""
    s = GraphStore()
    ids = {n: _ent(s, n) for n in ["Drucker", "Adler", "Seneca", "time", "contribution", "X"]}
    t0 = datetime(2023, 1, 1)
    _rel(s, ids["Drucker"], "emphasized", ids["time"], t0)
    _rel(s, ids["Seneca"], "emphasized", ids["time"], datetime(2024, 3, 8))
    _rel(s, ids["Drucker"], "emphasized", ids["contribution"], datetime(2024, 1, 22))
    _rel(s, ids["Adler"], "emphasized", ids["contribution"], datetime(2024, 1, 22))
    _rel(s, ids["Adler"], "linked", ids["X"], t0, datetime(2024, 1, 1))
    yield s, ids
    s.close()


def test_two_hop_path_walks_edges_in_both_directions(graph):
    s, ids = graph
    paths = s.find_paths(ids["Drucker"], ids["Adler"], max_hops=2)
    assert len(paths) == 1
    path = paths[0]
    assert [st.to_id for st in path] == [ids["contribution"], ids["Adler"]]
    assert path[0].from_id == ids["Drucker"]
    assert path[1].relation.subject_id == ids["Adler"]  # walked against the edge


def test_paths_respect_max_hops_and_shortest_first(graph):
    s, ids = graph
    assert s.find_paths(ids["Seneca"], ids["Adler"], max_hops=3) == []
    four = s.find_paths(ids["Seneca"], ids["Adler"], max_hops=4)
    assert len(four) == 1 and len(four[0]) == 4
    short = s.find_paths(ids["Drucker"], ids["time"], max_hops=4)
    assert len(short[0]) == 1


def test_paths_at_a_point_in_time(graph):
    s, ids = graph
    # Before 2024-01-22 the contribution edges do not exist yet.
    assert s.find_paths(ids["Drucker"], ids["Adler"], 2, at=datetime(2023, 6, 1)) == []
    assert len(s.find_paths(ids["Drucker"], ids["Adler"], 2, at=datetime(2024, 6, 1))) == 1


def test_path_limit_and_same_node(graph):
    s, ids = graph
    assert s.find_paths(ids["Drucker"], ids["Drucker"]) == []
    extra = _ent(s, "Y")
    _rel(s, ids["Drucker"], "r", extra, datetime(2023, 1, 1))
    _rel(s, extra, "r", ids["Adler"], datetime(2023, 1, 1))
    assert len(s.find_paths(ids["Drucker"], ids["Adler"], 2)) == 2
    assert len(s.find_paths(ids["Drucker"], ids["Adler"], 2, limit=1)) == 1


def test_traverse_hops_and_names(graph):
    s, ids = graph
    out = s.traverse(ids["Drucker"], max_hops=1)
    assert {o["entity_name"] for o in out} == {"Drucker", "time", "contribution"}
    two = s.traverse(ids["Drucker"], max_hops=2)
    assert {o["entity_name"] for o in two if o["hop"] == 2} == {"Seneca", "Adler"}
    assert s.traverse("missing") == []


def test_degree_and_components(graph):
    s, ids = graph
    deg = s.degree()
    assert deg[ids["Drucker"]] == 2 and deg[ids["X"]] == 1
    assert len(s.components()) == 1
    # X's only edge ended in 2024, so it is disconnected later.
    later = s.components(at=datetime(2024, 6, 1))
    assert all(ids["X"] not in c for c in later)


def test_contradiction_change_vs_conflict():
    s = GraphStore()
    a, b = _ent(s, "Team Atlas"), _ent(s, "remote work")
    _rel(s, a, "adopted", b, datetime(2023, 6, 19), datetime(2025, 3, 10), "a.md")
    _rel(s, a, "ended", b, datetime(2025, 3, 10), None, "b.md")
    _rel(s, a, "Adopted", b, datetime(2023, 7, 1), None, "c.md")  # same predicate, other case
    found = s.find_contradictions(a)
    kinds = sorted((c.relation_a.source, c.relation_b.source, c.kind) for c in found)
    # adopted(a) ended before ended(b) began -> change; Adopted(c) is still open -> conflict.
    assert kinds == [("a.md", "b.md", "change"), ("c.md", "b.md", "conflict")]
    # The earlier statement always comes first.
    assert all(c.relation_a.valid_from <= c.relation_b.valid_from for c in found)


def test_contradictions_scan_all_and_ignore_other_pairs():
    s = GraphStore()
    a, b, c = _ent(s, "A"), _ent(s, "B"), _ent(s, "C")
    _rel(s, a, "supports", b, datetime(2024, 1, 1))
    _rel(s, a, "opposes", b, datetime(2024, 1, 1))
    _rel(s, a, "supports", c, datetime(2024, 1, 1))
    _rel(s, b, "opposes", a, datetime(2024, 2, 1))  # reverse direction is a different pair
    found = s.find_contradictions()
    assert len(found) == 1
    assert found[0].kind == "conflict"
    assert {found[0].relation_a.predicate, found[0].relation_b.predicate} == {"supports", "opposes"}
    assert s.find_contradictions(c) == []
