# Tuning values

All defaults live in `GraphRAGConfig` (`src/temporal_graphrag/config.py`).
**None of them has been tuned against a measured benchmark.** They are the
values of the private project this library was extracted from, kept so that
behaviour stays comparable. Treat them as starting points.

| Name | Default | Where it acts | Raising it | Lowering it |
| --- | --- | --- | --- | --- |
| `entity_threshold` | 0.35 | GLiNER span score | fewer, cleaner entities; misses rare names | more entities, more noise nodes |
| `relation_threshold` | 0.5 | LLM self-reported confidence per triple | fewer edges; the score is not calibrated, so this is a coarse filter | more edges, more paraphrased duplicates |
| `resolution_threshold` | 0.85 | cosine similarity for merging entity names | fewer merges ("Drucker" and "Peter Drucker" may stay apart) | more merges, including wrong ones; short names embed close together |
| `chunk_size` / `chunk_overlap` | 512 / 64 | chunker, tokens estimated as characters / 4 | more context per LLM call, fewer calls | more calls, relations across sentences get lost |
| `supersede` | `"same_pair"` | builder | — | `"none"` keeps every relation open (original behaviour) |
| `max_hops` | 2 | relational path search | finds distant links, more irrelevant paths | only direct neighbours and shared neighbours |
| `max_paths` | 5 | relational path search | longer prompt | — |
| `top_k_chunks` | 8 | vector search | longer prompt | less supporting text |
| `top_k_hubs` | 10 | exploratory overview | longer prompt | — |

The character-per-token ratio (4.0) in the chunker is an estimate for English;
Japanese text has roughly one to two characters per token, so Japanese chunks
come out larger in tokens than `chunk_size` says.
