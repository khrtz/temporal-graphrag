"""Run the full pipeline on examples/ with Ollama + GLiNER and save the result.

Needs a running Ollama with the chat and embedding models pulled, and the
``[gliner]`` extra. Writes ``docs/data/example_run.json``, which
``scripts/make_figures.py`` and the README output examples are built from.

    ollama pull qwen2.5:7b
    ollama pull nomic-embed-text
    python scripts/run_example.py
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

from temporal_graphrag import (
    GlinerRecognizer,
    OllamaEmbedder,
    OllamaLLM,
    TemporalGraphRAG,
    __version__,
)

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = [
    "What did I note about Seneca?",
    "What do Drucker and Adler have in common?",
    "How has Team Atlas changed over time?",
    "What themes run through my notes?",
    "Are there contradictions in my notes?",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="qwen2.5:7b")
    ap.add_argument("--embed", default="nomic-embed-text")
    ap.add_argument("--gliner", default="urchade/gliner_medium-v2.1")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "data" / "example_run.json")
    args = ap.parse_args()

    llm = OllamaLLM(args.llm)
    rag = TemporalGraphRAG(
        embedder=OllamaEmbedder(args.embed), llm=llm, ner=GlinerRecognizer(args.gliner)
    )
    t0 = time.perf_counter()
    notes = rag.ingest_obsidian(ROOT / "examples" / "notes")
    kindle = rag.ingest_kindle(ROOT / "examples" / "kindle" / "My Clippings.txt")
    ingest_s = time.perf_counter() - t0
    print(f"ingest: {ingest_s:.1f}s  notes={notes}  kindle={kindle}")

    names = rag.store.entity_names()
    answers = []
    for q in QUESTIONS:
        t = time.perf_counter()
        ans = rag.ask(q)
        dt = time.perf_counter() - t
        print(f"\n### {q}  [{ans.query_type.value}, {dt:.1f}s]\n{ans.answer}")
        answers.append(
            {
                "question": q,
                "query_type": ans.query_type.value,
                "seconds": round(dt, 1),
                "reasoning_path": ans.reasoning_path,
                "sources": ans.sources,
                "answer": ans.answer,
            }
        )

    out = {
        "conditions": {
            "library_version": __version__,
            "llm": args.llm,
            "embedder": args.embed,
            "ner": args.gliner,
            "python": platform.python_version(),
            "note": "Ollama on a local GPU; GLiNER on CPU (torch CPU build).",
        },
        "ingest_seconds": round(ingest_s, 1),
        "stats": rag.store.get_graph_stats(),
        "entities": [
            {"id": e.id, "name": e.name, "type": e.entity_type.value, "aliases": e.aliases}
            for e in rag.store.get_all_entities()
        ],
        "relations": [
            {
                "subject": names[r.subject_id],
                "predicate": r.predicate,
                "object": names[r.object_id],
                "valid_from": r.valid_from.isoformat(),
                "valid_until": r.valid_until.isoformat() if r.valid_until else None,
                "source": r.source,
                "confidence": r.confidence,
            }
            for r in rag.store.get_all_relations()
        ],
        "contradictions": [
            {
                "kind": c.kind,
                "a": f"{names[c.relation_a.subject_id]} --{c.relation_a.predicate}--> "
                f"{names[c.relation_a.object_id]}",
                "b": f"{names[c.relation_b.subject_id]} --{c.relation_b.predicate}--> "
                f"{names[c.relation_b.object_id]}",
            }
            for c in rag.store.find_contradictions()
        ],
        "answers": answers,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out.relative_to(ROOT)}")
    rag.close()


if __name__ == "__main__":
    main()
