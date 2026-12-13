"""DuckDB-backed temporal graph store.

Relations carry a validity interval ``[valid_from, valid_until)``. The store
answers point-in-time questions (``relations_at``), keeps history when a
relation is closed (``invalidate_relation``), and finds paths and
contradictions over the edges.
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict, deque
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any

import duckdb

from temporal_graphrag.models import (
    Contradiction,
    Document,
    Entity,
    EntityType,
    PathStep,
    Relation,
    to_naive_utc,
)

logger = logging.getLogger(__name__)

DBLike = str | Path | duckdb.DuckDBPyConnection

_REL_COLS = (
    "id, subject_id, predicate, object_id, valid_from, valid_until, source, confidence, metadata"
)
_ENT_COLS = "id, name, type, aliases, created_at, metadata"


def connect(db: DBLike = ":memory:") -> duckdb.DuckDBPyConnection:
    """Open (or pass through) a DuckDB connection."""
    if isinstance(db, duckdb.DuckDBPyConnection):
        return db
    if str(db) != ":memory:":
        Path(db).parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db))


def _dumps(value: Any) -> str:
    # default=str keeps YAML dates from note frontmatter serialisable.
    return json.dumps(value, ensure_ascii=False, default=str)


def _loads(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if isinstance(raw, (list, dict)):
        return raw
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return default


class GraphStore:
    """Entities, time-bounded relations and document records in DuckDB."""

    def __init__(self, db: DBLike = ":memory:") -> None:
        self._owns_conn = not isinstance(db, duckdb.DuckDBPyConnection)
        self._conn = connect(db)
        self.init_schema()

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        return self._conn

    # ------------------------------------------------------------------ schema

    def init_schema(self) -> None:
        c = self._conn
        c.execute("""
            CREATE TABLE IF NOT EXISTS entities (
                id VARCHAR PRIMARY KEY,
                name VARCHAR NOT NULL,
                type VARCHAR NOT NULL,
                aliases JSON,
                created_at TIMESTAMP NOT NULL,
                metadata JSON
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS relations (
                id VARCHAR PRIMARY KEY,
                subject_id VARCHAR NOT NULL,
                predicate VARCHAR NOT NULL,
                object_id VARCHAR NOT NULL,
                valid_from TIMESTAMP NOT NULL,
                valid_until TIMESTAMP,
                source VARCHAR NOT NULL,
                confidence DOUBLE NOT NULL,
                metadata JSON
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id VARCHAR PRIMARY KEY,
                source VARCHAR NOT NULL,
                source_path VARCHAR NOT NULL,
                title VARCHAR NOT NULL,
                content_hash VARCHAR NOT NULL,
                created_at TIMESTAMP NOT NULL,
                metadata JSON
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(name)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_relations_subject ON relations(subject_id)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_relations_object ON relations(object_id)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash)")

    # ---------------------------------------------------------------- entities

    def add_entity(self, entity: Entity) -> str:
        self._conn.execute(
            f"INSERT INTO entities ({_ENT_COLS}) VALUES (?, ?, ?, ?, ?, ?)",
            [
                entity.id,
                entity.name,
                entity.entity_type.value,
                _dumps(entity.aliases),
                to_naive_utc(entity.created_at),
                _dumps(entity.metadata),
            ],
        )
        return entity.id

    def update_entity(self, entity: Entity) -> None:
        """Overwrite name, type, aliases and metadata of an existing entity."""
        self._conn.execute(
            "UPDATE entities SET name = ?, type = ?, aliases = ?, metadata = ? WHERE id = ?",
            [
                entity.name,
                entity.entity_type.value,
                _dumps(entity.aliases),
                _dumps(entity.metadata),
                entity.id,
            ],
        )

    def get_entity_by_id(self, entity_id: str) -> Entity | None:
        row = self._conn.execute(
            f"SELECT {_ENT_COLS} FROM entities WHERE id = ?", [entity_id]
        ).fetchone()
        return None if row is None else self._row_to_entity(row)

    def get_entity_by_name(self, name: str) -> Entity | None:
        """Exact match on the name, then a case-insensitive match on name or alias."""
        row = self._conn.execute(
            f"SELECT {_ENT_COLS} FROM entities WHERE name = ? LIMIT 1", [name]
        ).fetchone()
        if row is not None:
            return self._row_to_entity(row)
        key = name.strip().lower()
        rows = self._conn.execute(
            f"SELECT {_ENT_COLS} FROM entities "
            "WHERE lower(name) = ? OR CAST(aliases AS VARCHAR) ILIKE ? ORDER BY created_at",
            [key, f"%{key}%"],
        ).fetchall()
        for entity in (self._row_to_entity(r) for r in rows):
            if entity.name.lower() == key or key in (a.lower() for a in entity.aliases):
                return entity
        return None

    def find_similar_entities(self, name: str) -> list[Entity]:
        """Merge candidates for ``name`` (case-insensitive).

        Entities whose name or aliases contain ``name`` ("Drucker" -> "Peter
        Drucker"), and entities whose whole-word name occurs inside ``name``
        ("Alfred Adler" -> "Adler").
        """
        pattern = f"%{name}%"
        rows = self._conn.execute(
            f"SELECT {_ENT_COLS} FROM entities "
            "WHERE name ILIKE ? OR CAST(aliases AS VARCHAR) ILIKE ? "
            "OR (length(name) >= 3 AND strpos(lower(?), lower(name)) > 0) "
            "ORDER BY created_at",
            [pattern, pattern, name],
        ).fetchall()
        out: list[Entity] = []
        for entity in (self._row_to_entity(r) for r in rows):
            inside = entity.name.lower() in name.lower()
            if inside and not re.search(rf"\b{re.escape(entity.name)}\b", name, re.IGNORECASE):
                continue  # "art" inside "start" is not a candidate
            out.append(entity)
        return out

    def get_all_entities(self, limit: int | None = None) -> list[Entity]:
        return list(self._iter_entities(limit))

    def _iter_entities(self, limit: int | None = None) -> Iterable[Entity]:
        sql = f"SELECT {_ENT_COLS} FROM entities ORDER BY created_at, name"
        params: list[Any] = []
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        for row in self._conn.execute(sql, params).fetchall():
            yield self._row_to_entity(row)

    def entity_names(self) -> dict[str, str]:
        """Map of entity id to name."""
        rows = self._conn.execute("SELECT id, name FROM entities").fetchall()
        return {r[0]: r[1] for r in rows}

    # --------------------------------------------------------------- relations

    def add_relation(self, relation: Relation) -> str:
        self._conn.execute(
            f"INSERT INTO relations ({_REL_COLS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                relation.id,
                relation.subject_id,
                relation.predicate,
                relation.object_id,
                to_naive_utc(relation.valid_from),
                None if relation.valid_until is None else to_naive_utc(relation.valid_until),
                relation.source,
                relation.confidence,
                _dumps(relation.metadata),
            ],
        )
        return relation.id

    def get_relation(self, relation_id: str) -> Relation | None:
        row = self._conn.execute(
            f"SELECT {_REL_COLS} FROM relations WHERE id = ?", [relation_id]
        ).fetchone()
        return None if row is None else self._row_to_relation(row)

    def invalidate_relation(self, relation_id: str, valid_until: datetime) -> None:
        """Close a relation. The row is kept so history stays queryable."""
        self._conn.execute(
            "UPDATE relations SET valid_until = ? WHERE id = ?",
            [to_naive_utc(valid_until), relation_id],
        )

    def get_relations_for_entity(
        self, entity_id: str, direction: str = "both", at: datetime | None = None
    ) -> list[Relation]:
        """Relations touching ``entity_id``; with ``at``, only those valid at that time."""
        if direction == "outgoing":
            where, params = "subject_id = ?", [entity_id]
        elif direction == "incoming":
            where, params = "object_id = ?", [entity_id]
        else:
            where, params = "(subject_id = ? OR object_id = ?)", [entity_id, entity_id]
        params_any: list[Any] = list(params)
        if at is not None:
            where += " AND valid_from <= ? AND (valid_until IS NULL OR valid_until > ?)"
            at = to_naive_utc(at)
            params_any += [at, at]
        rows = self._conn.execute(
            f"SELECT {_REL_COLS} FROM relations WHERE {where} ORDER BY valid_from, id",
            params_any,
        ).fetchall()
        return [self._row_to_relation(r) for r in rows]

    def relations_between(self, subject_id: str, object_id: str) -> list[Relation]:
        rows = self._conn.execute(
            f"SELECT {_REL_COLS} FROM relations WHERE subject_id = ? AND object_id = ? "
            "ORDER BY valid_from, id",
            [subject_id, object_id],
        ).fetchall()
        return [self._row_to_relation(r) for r in rows]

    def relations_at(self, at: datetime) -> list[Relation]:
        """Every relation valid at ``at`` (point-in-time snapshot of the graph)."""
        at = to_naive_utc(at)
        rows = self._conn.execute(
            f"SELECT {_REL_COLS} FROM relations "
            "WHERE valid_from <= ? AND (valid_until IS NULL OR valid_until > ?) "
            "ORDER BY valid_from, id",
            [at, at],
        ).fetchall()
        return [self._row_to_relation(r) for r in rows]

    def get_temporal_relations(
        self, entity_id: str, start: datetime, end: datetime
    ) -> list[Relation]:
        """Relations touching ``entity_id`` whose interval overlaps ``[start, end]``."""
        rows = self._conn.execute(
            f"SELECT {_REL_COLS} FROM relations "
            "WHERE (subject_id = ? OR object_id = ?) AND valid_from <= ? "
            "AND (valid_until IS NULL OR valid_until > ?) ORDER BY valid_from, id",
            [entity_id, entity_id, to_naive_utc(end), to_naive_utc(start)],
        ).fetchall()
        return [self._row_to_relation(r) for r in rows]

    def timeline(self, entity_id: str) -> list[Relation]:
        """All relations touching ``entity_id``, open or closed, oldest first."""
        return self.get_relations_for_entity(entity_id)

    def get_all_relations(self, limit: int | None = None) -> list[Relation]:
        sql = f"SELECT {_REL_COLS} FROM relations ORDER BY valid_from, id"
        params: list[Any] = []
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        return [self._row_to_relation(r) for r in self._conn.execute(sql, params).fetchall()]

    # --------------------------------------------------------------- traversal

    def _adjacency(self, at: datetime | None) -> dict[str, list[Relation]]:
        rels = self.relations_at(at) if at is not None else self.get_all_relations()
        adj: dict[str, list[Relation]] = defaultdict(list)
        for rel in rels:
            adj[rel.subject_id].append(rel)
            if rel.object_id != rel.subject_id:
                adj[rel.object_id].append(rel)
        return adj

    def traverse(
        self, start_entity_id: str, max_hops: int = 2, at: datetime | None = None
    ) -> list[dict[str, Any]]:
        """Breadth-first neighbourhood of an entity, edges walked in both directions.

        Returns dicts with ``entity_id``, ``entity_name``, ``hop`` and ``path``
        (relation ids from the start).
        """
        start = self.get_entity_by_id(start_entity_id)
        if start is None:
            return []
        names = self.entity_names()
        adj = self._adjacency(at)
        results: list[dict[str, Any]] = [
            {"entity_id": start.id, "entity_name": start.name, "hop": 0, "path": []}
        ]
        visited = {start.id}
        queue: deque[tuple[str, int, list[str]]] = deque([(start.id, 0, [])])
        while queue:
            node, hop, path = queue.popleft()
            if hop >= max_hops:
                continue
            for rel in adj.get(node, []):
                nxt = rel.object_id if rel.subject_id == node else rel.subject_id
                if nxt in visited:
                    continue
                visited.add(nxt)
                new_path = [*path, rel.id]
                results.append(
                    {
                        "entity_id": nxt,
                        "entity_name": names.get(nxt, "<unknown>"),
                        "hop": hop + 1,
                        "path": new_path,
                    }
                )
                queue.append((nxt, hop + 1, new_path))
        return results

    def find_paths(
        self,
        start_id: str,
        end_id: str,
        max_hops: int = 2,
        *,
        at: datetime | None = None,
        limit: int = 5,
    ) -> list[list[PathStep]]:
        """Simple paths from ``start_id`` to ``end_id`` with at most ``max_hops`` edges.

        Breadth-first, so shorter paths come first. Edges are walked in both
        directions. With ``at``, only relations valid at that time are used.
        """
        if start_id == end_id:
            return []
        adj = self._adjacency(at)
        paths: list[list[PathStep]] = []
        queue: deque[tuple[str, list[PathStep], frozenset[str]]] = deque(
            [(start_id, [], frozenset({start_id}))]
        )
        while queue and len(paths) < limit:
            node, path, seen = queue.popleft()
            if len(path) >= max_hops:
                continue
            for rel in adj.get(node, []):
                nxt = rel.object_id if rel.subject_id == node else rel.subject_id
                if nxt in seen:
                    continue
                new_path = [*path, PathStep(from_id=node, relation=rel, to_id=nxt)]
                if nxt == end_id:
                    paths.append(new_path)
                    if len(paths) >= limit:
                        break
                else:
                    queue.append((nxt, new_path, seen | {nxt}))
        return paths

    def degree(self, at: datetime | None = None) -> dict[str, int]:
        """Number of relations per entity id (optionally at a point in time)."""
        return {node: len(rels) for node, rels in self._adjacency(at).items()}

    def components(self, at: datetime | None = None) -> list[set[str]]:
        """Connected components of the (undirected) relation graph, largest first."""
        adj = self._adjacency(at)
        seen: set[str] = set()
        comps: list[set[str]] = []
        for node in adj:
            if node in seen:
                continue
            comp: set[str] = set()
            stack = [node]
            while stack:
                cur = stack.pop()
                if cur in comp:
                    continue
                comp.add(cur)
                for rel in adj.get(cur, []):
                    stack.append(rel.object_id if rel.subject_id == cur else rel.subject_id)
            seen |= comp
            comps.append(comp)
        comps.sort(key=len, reverse=True)
        return comps

    # ---------------------------------------------------------- contradictions

    def find_contradictions(self, entity_id: str | None = None) -> list[Contradiction]:
        """Relation pairs on the same (subject, object) with different predicates.

        A heuristic signal for review, not a semantic judgement: two different
        predicates may well be compatible. Each pair is labelled ``"change"``
        when the intervals do not overlap and ``"conflict"`` when they do.
        """
        a_cols = ", ".join(f"r1.{c.strip()}" for c in _REL_COLS.split(","))
        b_cols = ", ".join(f"r2.{c.strip()}" for c in _REL_COLS.split(","))
        sql = f"""
            SELECT {a_cols}, {b_cols}
            FROM relations r1
            JOIN relations r2
              ON r1.subject_id = r2.subject_id
             AND r1.object_id = r2.object_id
             AND lower(r1.predicate) != lower(r2.predicate)
             AND (r1.valid_from < r2.valid_from
                  OR (r1.valid_from = r2.valid_from AND r1.id < r2.id))
        """
        params: list[Any] = []
        if entity_id is not None:
            sql += " WHERE r1.subject_id = ? OR r1.object_id = ?"
            params = [entity_id, entity_id]
        sql += " ORDER BY r1.valid_from, r2.valid_from"
        out: list[Contradiction] = []
        for row in self._conn.execute(sql, params).fetchall():
            a = self._row_to_relation(row[:9])
            b = self._row_to_relation(row[9:])
            overlap = a.valid_until is None or a.valid_until > b.valid_from
            out.append(Contradiction(a, b, "conflict" if overlap else "change"))
        return out

    # --------------------------------------------------------------- documents

    def document_exists(self, content_hash: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM documents WHERE content_hash = ? LIMIT 1", [content_hash]
        ).fetchone()
        return row is not None

    def add_document_record(self, doc: Document) -> None:
        self._conn.execute(
            "INSERT INTO documents (id, source, source_path, title, content_hash, created_at, "
            "metadata) VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                doc.id,
                doc.source,
                doc.source_path,
                doc.title,
                doc.content_hash,
                to_naive_utc(doc.created_at),
                _dumps(doc.metadata),
            ],
        )

    # ------------------------------------------------------------------- stats

    def get_graph_stats(self) -> dict[str, int]:
        def count(table: str) -> int:
            row = self._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
            return int(row[0]) if row else 0

        open_row = self._conn.execute(
            "SELECT COUNT(*) FROM relations WHERE valid_until IS NULL"
        ).fetchone()
        return {
            "entities": count("entities"),
            "relations": count("relations"),
            "open_relations": int(open_row[0]) if open_row else 0,
            "documents": count("documents"),
        }

    # --------------------------------------------------------------- lifecycle

    def close(self) -> None:
        if self._owns_conn:
            self._conn.close()

    def __enter__(self) -> GraphStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # ---------------------------------------------------------------- helpers

    @staticmethod
    def _row_to_entity(row: tuple[Any, ...]) -> Entity:
        return Entity(
            id=row[0],
            name=row[1],
            entity_type=EntityType(row[2]),
            aliases=_loads(row[3], []),
            created_at=row[4],
            metadata=_loads(row[5], {}),
        )

    @staticmethod
    def _row_to_relation(row: tuple[Any, ...]) -> Relation:
        return Relation(
            id=row[0],
            subject_id=row[1],
            predicate=row[2],
            object_id=row[3],
            valid_from=row[4],
            valid_until=row[5],
            source=row[6],
            confidence=row[7],
            metadata=_loads(row[8], {}),
        )
