# temporal-graphrag

A Python library (GraphRAG) that builds a knowledge graph from notes and book highlights in which every relation records **from when and until when it held**, and answers questions from it.

[日本語](README.md) ・ English

![license AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-257de0?style=flat-square)
![python 3.10-3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-257de0?style=flat-square)
![storage DuckDB](https://img.shields.io/badge/storage-DuckDB-666666?style=flat-square)
![LLM Ollama](https://img.shields.io/badge/LLM-Ollama%20(default)-666666?style=flat-square)

![The graph built from examples/, cut at two dates. On 2024-03-01 Team Atlas has adopted daily standups and remote work; on 2025-06-01 those are replaced by dropped and ended](docs/images/hero.png)

<sub>The figure shows two parts of the actual graph built from the bundled fictional notes (8 notes, 2 highlights) with GLiNER and qwen2.5:7b, cut at two dates (`scripts/run_example.py` then `scripts/make_figures.py`). Blue marks pairs whose predicate changed between the two dates.</sub>

---

It reads Obsidian Markdown and Kindle `My Clippings.txt`, extracts entity mentions (GLiNER) and the relations between them (LLM, JSON output), and stores them in DuckDB. Each relation gets `valid_from` from the note's date. When a later note states a different predicate for the same subject and object, the older relation gets a `valid_until`. Relations are closed, not deleted, so you can still ask what held in January 2024.

Questions are sorted into five types (simple / relational / temporal / exploratory / contradiction); each type gathers context its own way before the LLM answers.

## What it solves

| Approach | What it cannot do | This library |
| --- | --- | --- |
| RAG with vector search only | Questions that join facts from different notes ("what do A and B have in common?"); telling whether an old or a new note reflects the current view | Relations form a graph and paths answer joins; every relation has a validity interval |
| GraphRAG without validity intervals | Shows "the team was remote, now it is in the office" as two contradicting edges side by side | A later statement closes the earlier one; point-in-time snapshots (`relations_at`) and per-entity timelines (`timeline`) |
| Server-based temporal knowledge graphs (a separate graph database) | Heavy setup for a personal note collection | One DuckDB file, vectors included; LLM and embeddings from a local Ollama |

## Install

Not on PyPI; install from GitHub.

```bash
pip install "temporal-graphrag[gliner] @ git+https://github.com/khrtz/temporal-graphrag"
```

| extra | Contents | Needed for |
| --- | --- | --- |
| (none) | duckdb, pydantic, httpx, python-frontmatter, python-dateutil | storing and querying the graph; Ollama LLM and embeddings |
| `[gliner]` | gliner (pulls torch) | entity extraction from notes |
| `[st]` | sentence-transformers | local embeddings without Ollama |
| `[chroma]` | chromadb | keeping vectors in Chroma instead of DuckDB |
| `[figures]` | matplotlib, networkx | regenerating the figures |

With Ollama, pull the models first:

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

## Minimal example (no models)

The graph part runs without any model ([examples/minimal.py](examples/minimal.py)).

```python
from datetime import datetime
from temporal_graphrag import GraphBuilder, GraphStore

store = GraphStore("graph.duckdb")  # GraphStore() for in-memory
builder = GraphBuilder(store)       # no embedder: exact-name merging only

atlas = builder.resolve_entity("Team Atlas", "organization")
remote = builder.resolve_entity("remote work")
builder.add_relation(atlas, "adopted", remote, valid_from=datetime(2023, 6, 19))
builder.add_relation(atlas, "ended", remote, valid_from=datetime(2025, 3, 10))  # closes the first

drucker = builder.resolve_entity("Drucker", "person")
adler = builder.resolve_entity("Adler", "person")
contribution = builder.resolve_entity("contribution")
builder.add_relation(drucker, "emphasized", contribution, valid_from=datetime(2024, 1, 22))
builder.add_relation(adler, "emphasized", contribution, valid_from=datetime(2024, 1, 22))

store.relations_at(datetime(2024, 1, 1))          # what held at that time
store.find_paths(drucker, adler, max_hops=2)      # Drucker -> contribution -> Adler
store.find_contradictions()                       # kind="change" (adopted closed on 2025-03-10)
```

Output:

```
2024-01-01 ['Team Atlas adopted remote work']
2025-06-01 ['Adler emphasized contribution', 'Drucker emphasized contribution', 'Team Atlas ended remote work']
Drucker -> contribution -> Adler
change adopted 2025-03-10 00:00:00 | ended
```

## Build from notes and ask

```python
from temporal_graphrag import GlinerRecognizer, OllamaEmbedder, OllamaLLM, TemporalGraphRAG

rag = TemporalGraphRAG(
    "graph.duckdb",
    embedder=OllamaEmbedder("nomic-embed-text"),
    llm=OllamaLLM("qwen2.5:7b"),
    ner=GlinerRecognizer("urchade/gliner_medium-v2.1"),
)
rag.ingest_obsidian("path/to/vault")              # frontmatter date becomes valid_from
rag.ingest_kindle("path/to/My Clippings.txt")     # uses the "Added on" date

answer = rag.ask("How has Team Atlas changed over time?")
print(answer.query_type, answer.reasoning_path, answer.sources)
print(answer.answer)

ctx = rag.retrieve("Are there contradictions in my notes?")  # context only, no LLM answer
print(ctx.to_context())
```

The same from the command line (Ollama + GLiNER):

```bash
temporal-graphrag --db graph.duckdb ingest --vault examples/notes --kindle "examples/kindle/My Clippings.txt"
temporal-graphrag --db graph.duckdb ask "How has Team Atlas changed over time?"
temporal-graphrag --db graph.duckdb context "Are there contradictions in my notes?"   # no LLM answer
```

### Example output

Actual output of one run of `scripts/run_example.py` over the bundled `examples/` (qwen2.5:7b, nomic-embed-text, urchade/gliner_medium-v2.1; everything is in [docs/data/example_run.json](docs/data/example_run.json)). The answer text is written by the LLM and varies between runs.

```
$ temporal-graphrag --db graph.duckdb ask "How has Team Atlas changed over time?"
type: temporal
path:
  [2023-04-03 .. now] Team Atlas --are--> half of us
  [2023-04-03 .. 2024-06-05] Team Atlas --adopted--> daily standups
  [2023-04-03 .. now] daily standups --keep--> Team Atlas
  [2023-06-19 .. 2025-03-10] Team Atlas --adopted--> remote work
  [2024-06-05 .. now] Team Atlas --dropped--> daily standups
  [2025-03-10 .. now] Team Atlas --ended--> remote work
sources: 2024-06-05-atlas-written-updates.md, 2025-03-10-atlas-office-days.md, 2023-06-19-atlas-remote.md, 2023-04-03-atlas-standups.md, My Clippings.txt

Team Atlas initially adopted daily standups in April 2023 to keep the team in sync while half of the members were fully remote (2023-04-03-atlas-standups.md). However, by June 2024, daily standups were dropped as they had turned into status reports for the manager, and the team switched to written updates posted once a day, with meetings reserved only for decisions (2024-06-05-atlas-written-updates.md). In March 2025, the team ended fully remote work and began meeting in the office two days a week, as some new members found virtual mentoring challenging (2025-03-10-atlas-office-days.md). Initially, the team went fully remote in June 2023 due to the lease ending in August of the same year, and people reported fewer interruptions and more focused time (2023-06-19-atlas-remote.md).

The timeline shows a shift from daily standups to written updates, and from fully remote work to a hybrid model with in-office meetings.
```

The first and third `path` lines ("Team Atlas --are--> half of us" and so on) are extraction errors. The timeline goes to the LLM as is, errors included.

For the contradiction question, three pairs changed predicate on the same subject and object, all `change` (non-overlapping intervals):

```
$ temporal-graphrag --db graph.duckdb ask "Are there contradictions in my notes?"
type: contradiction
path:
  change: Team Atlas --adopted--> daily standups | Team Atlas --dropped--> daily standups
  change: Team Atlas --adopted--> remote work | Team Atlas --ended--> remote work
  change: Adler --saw as the basis of a meaningful life--> Social interest | Adler --applied--> Social interest
```

The third pair is a paraphrase taken as a change (see Limitations). The answering LLM called all three "a change over time, not a contradiction".

"What do Drucker and Adler have in common?" was classified as relational, but in this run's graph Peter Drucker and Adler are not connected within two hops, so no path was found; the answer came from note text found by vector search.

## API at a glance

| Name | Role |
| --- | --- |
| `TemporalGraphRAG(db, embedder=, llm=, ner=, config=)` | Entry point: `ingest_obsidian` / `ingest_kindle` / `ingest_documents` / `ingest_text` / `retrieve` / `ask` |
| `GraphStore(db)` | DuckDB storage: `add_relation`, `invalidate_relation`, `relations_at(t)`, `get_relations_for_entity(id, at=t)`, `timeline(id)`, `find_paths(a, b, max_hops, at=t)`, `traverse`, `find_contradictions`, `degree`, `components` |
| `GraphBuilder(store, vectors=, embedder=, config=)` | Turns extraction results into entities and relations; name merging and closing earlier statements |
| `Embedder` (Protocol) | `embed_documents(texts)`, `embed_query(text)`. Implementations: `OllamaEmbedder` (`/api/embed`, falling back to `/api/embeddings`) and `SentenceTransformerEmbedder` (Hugging Face IDs) |
| `LLM` (Protocol) | `generate(prompt, system=)`, `generate_json(prompt, schema)`. Implementations: `OllamaLLM` (structured outputs) and `OpenAICompatibleLLM` (`/v1/chat/completions`) |
| `EntityRecognizer` (Protocol) | `extract(text) -> list[NamedEntity]`. Implementation: `GlinerRecognizer` |
| `VectorStore` (Protocol) | `DuckDBVectorStore` (default, same file) and `ChromaVectorStore` |
| `classify(question, llm=None)` | Query type; asks the LLM only when no keyword (English or Japanese) matches |
| `GraphRAGConfig` | Thresholds and other defaults ([docs/tuning.md](docs/tuning.md)) |

LLM, embedder and entity recognizer are Protocols: any object with the same methods works. The tests use this to run the whole pipeline with a fake LLM, embedder and recognizer.

## How it works

![Ingest: notes, chunker, GLiNER, LLM JSON extraction, name resolution, DuckDB; the note date becomes valid_from. Ask: classify, per-type retrieval, LLM answer](docs/images/pipeline.png)

1. **Date** — Obsidian frontmatter `date` / `created`, Kindle `Added on`, else the file's modification time. Dates in the body come last (they are often about the subject, e.g. "published in 1954", not about when the note was written).
2. **Chunking** — split by heading, paragraph, line, sentence; merged up to 512 tokens (estimated as characters / 4). One chunk per Kindle highlight.
3. **Entities** — GLiNER, score >= 0.35. Pronouns (everyone, people, thee, ...) are dropped.
4. **Relations** — the LLM gets the entity list and the text and returns `{subject, predicate, object, confidence}` JSON (Ollama structured outputs, validated with pydantic). Triples with self-reported confidence below 0.5 are dropped. An endpoint missing from the entity list is kept as an entity if it appears verbatim in the text and has at most four words.
5. **Name resolution** — exact match (case-insensitive, aliases included); then substring candidates accepted at embedding cosine similarity >= 0.85; else a new entity.
6. **Time** — when a different predicate arrives later for the same subject and object, the earlier relation's `valid_until` is set to the new `valid_from`. Ingesting an older note afterwards yields the same intervals. Repeating the same predicate adds nothing.

### Five query types

![Example question and retrieval method for each query type](docs/images/query_types.png)

### Time-bounded edges

![Relations of Team Atlas on a time axis. adopted daily standups from 2023-04-03 to 2024-06-05; adopted remote work from 2023-06-19 to 2025-03-10. Only relations holding at the dashed date are blue](docs/images/temporal_edges.png)

Intervals are half-open, `[valid_from, valid_until)`: on the closing date only the new relation holds.

## Numbers

**Accuracy has not been evaluated.** There are no measured numbers for extraction quality or answer quality, and none from other papers or libraries are quoted here.

The only measurements are size and time for one run over the bundled examples:

| Item | Value |
| --- | --- |
| Input | 8 notes, 2 highlights (10 chunks) |
| Entities | 36 |
| Relations | 25 (22 open, 3 closed by a later note) |
| Relations dropped (endpoint not resolved) | 15 |
| Pairs whose predicate changed (contradiction check) | 3 (all change; one is a paraphrase) |
| Ingest time | 186.9 s (including loading GLiNER) |
| Time per question | 1.2-4.3 s (5 questions) |

Conditions: Windows 11, Python 3.12.10, Ollama 0.40.21 (qwen2.5:7b Q4_K_M and nomic-embed-text on an RTX 3080 10 GB), GLiNER on the CPU build of torch. The GPU was shared with other work, so treat the times as rough. These are the values of the run that completed with this version of the code, out of four runs made while fixing it (a later fourth run was stopped because relation-extraction calls timed out while the GPU was busy).

There is no chart: one run gives one set of counts, and a table is enough.

## Design decisions and what was dropped

- **Closing earlier statements (`supersede="same_pair"`) is the default.** The original code never set `valid_until`, so every relation stayed open and snapshots meant nothing. Now a different predicate on the same subject and object closes the earlier relation. `supersede="none"` restores the original behaviour.
- **The note's date wins over dates in the text.** The original preferred dates in the text and also fuzzy-parsed the whole text as a date, which could turn "3 chapters" into a date. The whole-text parse is gone.
- **Vectors live in DuckDB by default.** Requiring Chroma makes the install heavy; a brute-force cosine scan is enough for a personal note collection. Chroma remains available via `[chroma]`.
- **Instructor was replaced by Ollama structured outputs.** The JSON schema goes into Ollama's `format`, the reply is validated with pydantic and retried once if invalid. The only HTTP dependency is httpx.
- **Synchronous API.** Parts of the original were async for the API server; a synchronous library is easier to embed.
- **The FastAPI server and the Tauri desktop app were removed** to keep the library small.
- **`practice` was added to the GLiNER labels.** On the example notes "remote work" scored 0.32 as `concept` (below the threshold) and 0.37 as `practice`.
- **LLM endpoints found verbatim in the text are kept as entities.** In the first run (before this change), 17 LLM triples were dropped because an endpoint was missing from the entity list, while 13 were kept. Keeping them without a length limit turned whole clauses ("Drucker argues that knowledge workers should ...") into entities, so they are limited to four words.
- **Pronouns are dropped.** GLiNER tagged everyone, People, we, thee and thou as person.

## Limitations and known issues

- **Paraphrases count as changes.** A different wording of the predicate on the same pair closes the earlier relation. In the example run, "Adler --saw as the basis of a meaningful life--> Social interest" was closed by the next note's "Adler --applied--> Social interest". Predicates are not normalised or compared by meaning.
- **Contradiction detection is only a signal.** It lists pairs with the same subject and object and different predicates; whether they really contradict is left to the answering LLM. Reverse pairs (B -> A) are not compared.
- **LLM confidence is not calibrated.** Almost every triple in the example run reported 1.0, so the 0.5 threshold does little.
- **Extraction quality depends on the LLM.** The example run also produced "Team Atlas --are--> half of us".
- **Thresholds are not tuned.** 0.35 / 0.5 / 0.85 and the rest are the original project's values ([docs/tuning.md](docs/tuning.md)).
- **`urchade/gliner_medium-v2.1` is English-centred.** For Japanese notes use `urchade/gliner_multi-v2.1`. The query classifier has Japanese keywords too.
- **Token counts are characters / 4.** Japanese chunks come out larger than configured.
- **Vector search scans every row.** Beyond tens of thousands of chunks, use `ChromaVectorStore`.
- **An edited note is added as a new document.** Duplicates are detected by content hash, so relations from the old version stay.

## Bugs fixed from the original code

- The server passed the Ollama model name `nomic-embed-text` to sentence-transformers, which needs a Hugging Face ID. Embedders are now a Protocol, and `SentenceTransformerEmbedder` refuses an Ollama tag with an explanation.
- The ingest command imported an `OllamaEmbedder` (and other classes) that did not exist. `OllamaEmbedder` is implemented and the command rewritten.
- Merging a name as an alias re-INSERTed the entity with the same id (primary key violation). `update_entity` was added.
- A frontmatter `date: 2024-01-22` (a YAML date) could not be serialised to JSON, so recording the document failed.
- The context sent to the LLM contained internal ids (32 hex digits) instead of entity names.
- For contradiction questions, the detected pairs never reached the LLM's context.
- Context sources were always `unknown` (chunks did not carry `source_path`).

## Tests

```bash
pip install -e ".[dev]"
pytest                 # no models (fake LLM, embedder, recognizer)
pytest -m ollama       # Ollama with qwen2.5:7b and nomic-embed-text
pytest -m models       # downloads and runs GLiNER and sentence-transformers models
```

## License

AGPL-3.0-or-later ([LICENSE](LICENSE)), inherited from the original project.

The notes in `examples/notes/` are fictional, written for this repository, and released under CC0. The highlights in `examples/kindle/` quote public-domain English translations (Marcus Aurelius, *Meditations*, tr. George Long, 1862; Seneca, *Moral Letters to Lucilius*, tr. Richard M. Gummere, 1917).

| Dependency | License | Used for |
| --- | --- | --- |
| duckdb | MIT | storage and queries |
| pydantic | MIT | data models, JSON validation |
| httpx | BSD-3-Clause | HTTP to Ollama and others |
| python-frontmatter | MIT | Obsidian frontmatter |
| python-dateutil | Apache-2.0 / BSD-3-Clause | date parsing |
| gliner (`[gliner]`) | Apache-2.0 | entity extraction |
| sentence-transformers (`[st]`) | Apache-2.0 | local embeddings |
| chromadb (`[chroma]`) | Apache-2.0 | alternative vector store |

| Model (not bundled) | License | Default use |
| --- | --- | --- |
| `urchade/gliner_medium-v2.1` | Apache-2.0 | `GlinerRecognizer` |
| `qwen2.5:7b` (Qwen2.5-7B-Instruct) | Apache-2.0 | `OllamaLLM`, CLI |
| `nomic-embed-text` (nomic-embed-text-v1.5) | Apache-2.0 | `OllamaEmbedder`, CLI |
| `intfloat/multilingual-e5-small` | MIT | `SentenceTransformerEmbedder` |

Model weights are not bundled; `ollama pull` and the first automatic download from Hugging Face fetch them.
