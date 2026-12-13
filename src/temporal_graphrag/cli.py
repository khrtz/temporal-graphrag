"""Command line: ``temporal-graphrag ingest|ask|context``.

Uses Ollama for the LLM and embeddings and GLiNER for entities. For other
backends, use the Python API.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from temporal_graphrag.embeddings import OllamaEmbedder
from temporal_graphrag.llm import OllamaLLM
from temporal_graphrag.query import QueryType


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="temporal-graphrag", description=__doc__)
    p.add_argument("--db", type=Path, default=Path("graph.duckdb"), help="DuckDB file")
    p.add_argument("--host", default="http://localhost:11434", help="Ollama server")
    p.add_argument("--llm", default="qwen2.5:7b", help="Ollama chat model")
    p.add_argument("--embed", default="nomic-embed-text", help="Ollama embedding model")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest", help="build the graph from notes")
    ing.add_argument("--vault", type=Path, help="Obsidian vault (folder of .md files)")
    ing.add_argument("--kindle", type=Path, help="My Clippings.txt or KOReader JSON folder")
    ing.add_argument("--gliner", default="urchade/gliner_medium-v2.1", help="GLiNER model")

    ask = sub.add_parser("ask", help="answer a question with the LLM")
    ask.add_argument("question")
    ask.add_argument("--type", choices=[t.value for t in QueryType], default=None)

    ctx = sub.add_parser("context", help="print the retrieved context, no LLM answer")
    ctx.add_argument("question")
    ctx.add_argument("--type", choices=[t.value for t in QueryType], default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    from temporal_graphrag.rag import TemporalGraphRAG

    embedder = OllamaEmbedder(args.embed, host=args.host)
    llm = OllamaLLM(args.llm, host=args.host)

    if args.cmd == "ingest":
        if not args.vault and not args.kindle:
            print("give --vault and/or --kindle", file=sys.stderr)
            return 2
        from temporal_graphrag.extraction import GlinerRecognizer

        with TemporalGraphRAG(
            args.db, embedder=embedder, llm=llm, ner=GlinerRecognizer(args.gliner)
        ) as rag:
            for label, path, fn in (
                ("obsidian", args.vault, rag.ingest_obsidian),
                ("kindle", args.kindle, rag.ingest_kindle),
            ):
                if path:
                    rep = fn(path)
                    g = rep.graph
                    print(
                        f"{label}: {rep.documents} documents, {rep.skipped} skipped, "
                        f"{rep.chunks} chunks, {g.entities_added} entities, "
                        f"{g.relations_added} relations ({g.relations_closed} closed by later "
                        f"notes), {len(rep.errors)} errors"
                    )
            print(rag.store.get_graph_stats())
        return 0

    qtype = QueryType(args.type) if args.type else None
    with TemporalGraphRAG(args.db, embedder=embedder, llm=llm) as rag:
        if args.cmd == "context":
            r = rag.retrieve(args.question, qtype)
            print(f"type: {r.query_type.value}")
            print(r.to_context())
            return 0
        ans = rag.ask(args.question, query_type=qtype)
        print(f"type: {ans.query_type.value}")
        if ans.reasoning_path:
            print("path:")
            for line in ans.reasoning_path:
                print(f"  {line}")
        print(f"sources: {', '.join(ans.sources)}")
        print()
        print(ans.answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
