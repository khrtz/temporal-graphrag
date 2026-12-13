"""No models needed: a time-bounded graph, two snapshots, a path and a change."""

from datetime import datetime

from temporal_graphrag import GraphBuilder, GraphStore

store = GraphStore("graph.duckdb")  # GraphStore() keeps everything in memory
builder = GraphBuilder(store)  # without an embedder: exact-name merging only

atlas = builder.resolve_entity("Team Atlas", "organization")
remote = builder.resolve_entity("remote work")
builder.add_relation(atlas, "adopted", remote, valid_from=datetime(2023, 6, 19),
                     source="2023-06-19-atlas-remote.md")
# A later statement on the same pair closes the earlier one (supersede="same_pair").
builder.add_relation(atlas, "ended", remote, valid_from=datetime(2025, 3, 10),
                     source="2025-03-10-atlas-office-days.md")

drucker = builder.resolve_entity("Drucker", "person")
adler = builder.resolve_entity("Adler", "person")
contribution = builder.resolve_entity("contribution")
builder.add_relation(drucker, "emphasized", contribution, valid_from=datetime(2024, 1, 22))
builder.add_relation(adler, "emphasized", contribution, valid_from=datetime(2024, 1, 22))

names = store.entity_names()
for at in (datetime(2024, 1, 1), datetime(2025, 6, 1)):
    print(at.date(), [f"{names[r.subject_id]} {r.predicate} {names[r.object_id]}"
                      for r in store.relations_at(at)])

path = store.find_paths(drucker, adler, max_hops=2)[0]
print(" -> ".join([names[path[0].from_id]] + [names[s.to_id] for s in path]))

for c in store.find_contradictions():
    print(c.kind, c.relation_a.predicate, c.relation_a.valid_until, "|", c.relation_b.predicate)
store.close()
