---
number: 1
title: "hoopdb — Project Inception & Design Document"
author: "hoops around"
component: All
tags: [change-me]
created: 2026-05-22
updated: 2026-05-22
state: Draft
supersedes: null
superseded-by: null
version: 1.0
---

# hoopdb — Project Inception & Design Document

> **Status:** Inception / pre-implementation
> **Date:** 2026-05-22
> **Authors:** Duncan + Claude (research & synthesis)
> **License intent:** Apache-2.0 (matches `barrel_vectordb`, whose modules we reuse)

---

## 0. Name & Positioning

**hoopdb** — a lightweight, bring-your-own-everything retrieval substrate for
Erlang RAG systems.

> If you want the full barrel, use Benoit Chesneau's
> [barrel-db](https://github.com/barrel-db) — a complete, clustered vector
> database with RocksDB persistence, embedders, a gateway, and a Raft cluster
> story. **If bring-your-own-boards fits your needs, we've got the hoops.**

The metaphor is load-bearing, not decorative. A barrel is staves (boards)
bound by hoops around a chosen volume. `barrel_vectordb` ships the assembled
cask: its own storage (RocksDB), its own embedding boundary (Python via
`barrel_embed`), its own clustering. **hoopdb provides the hoops** — the
retrieval algorithms and the seams — and lets *you* supply the boards: your
persistence (DETS/Mnesia), your embeddings (offline/sidecar), your process
architecture.

We **publicly and proudly** build on `barrel_vectordb`. hoopdb is not a fork
that hides its origins; it is a deliberately narrowed assembly of specific,
well-engineered modules from that project, re-bound around different boards.
Attribution is a feature, not a footnote.

---

## 1. Origin & Problem Statement

The originating goal: build a graph-based RAG (retrieval-augmented generation)
system **in Erlang**, replicating a stack previously built in Rust:

| Concern | Rust stack (prior art) | Erlang target |
|---|---|---|
| In-memory graph | `petgraph` | (graph layer — deferred; see §8) |
| Full-text search | `tantivy` | BM25 (pure Erlang) |
| Vector / semantic search | `lancedb` | HNSW + brute-force (pure Erlang) |

### Hard constraints (non-negotiable)

These emerged over the course of research and are the spine of the project:

1. **Erlang-only, OR Erlang + a C/C++ NIF.** Native code is acceptable *only*
   as plain C/C++ (Rust is fine as a tool to *generate* C/C++ or to build
   artifacts in CI, but the **end user must never need a Rust toolchain**).
2. **Absolutely no Elixir** — not at runtime, not as a build dependency, not
   Mix, not Hex-via-Mix.
3. **No other language runtimes or tooling at the user's install/runtime time**
   — no Python, no JVM, no Node in the deployed system.
4. **A prebuilt `.so`/`.dll` in `priv/` plus Erlang source is acceptable.**
   What is *not* acceptable is forcing the end user to install Rust / Elixir /
   Python to build or run hoopdb. A C compiler at build time is acceptable
   (the BEAM build already assumes one); a prebuilt artifact is preferable.

### Target scale (this is the defining design input)

The corpus is **book/textbook-sized chapters**, one chapter per `.md` file:

- 5–8 books maximum per project; typically 3–5 books.
- Chunked at ~512 tokens with overlap → ~40–60 chunks/chapter, ~600–900
  chunks/book.
- **Total corpus: ~3,000–10,000 vectors.** This is *small*.
- One-time vector-generation (ingest) cost is explicitly acceptable.
- Interest is in (a) ingest/processing cost and (b) run-time search cost.

This scale number is the single most important fact in the document. It
reframes nearly every downstream decision (see §3).

---

## 2. Research Trail (how we got here)

A condensed record of the investigation, so future contributors understand the
*why* behind the decisions and don't re-litigate settled ground.

### 2.1 Graph / FTS / vector landscape on the BEAM

- **Graph:** Erlang stdlib `digraph`/`digraph_utils` is ETS-backed, mutable
  (a handle, not a value), owner-writes-only, and provides topsort / SCCs /
  reachability out of the box. The historical ~1,400 ETS-table cap was removed
  in OTP 20. `libgraph` (Elixir, dormant since 2022) offers immutable
  value-semantics graphs but is Elixir-source. **Graph layer deferred** (§8).
- **FTS:** No maintained pure-Erlang Lucene-equivalent exists standalone.
  Options were SQLite FTS5 via `esqlite` (C NIF), Tantivy via a NIF, or a
  hand-rolled inverted index. **Superseded** by the discovery that
  `barrel_vectordb` ships a complete pure-Erlang BM25.
- **Vector:** Thinnest area. Options surveyed: `hnswlib`/`sqlite-vec`/`pgvector`
  bindings (all either Elixir-fronted or external services), or pure-Erlang
  brute-force. **Superseded** by `barrel_vectordb`'s pure-Erlang HNSW.

### 2.2 The Rust-NIF detour (and why we abandoned it)

We seriously investigated wrapping `lancedb` and `tantivy` as Erlang NIFs:
- **Rustler** *can* target pure Erlang (the `rustler::init!` macro accepts a
  plain atom; `rebar3_cargo` + `rebar3_rustler` wire the build), but it drags
  in async-Rust-in-a-NIF complexity (Tokio runtime + dirty schedulers +
  `enif_send` message-back patterns) and, critically, **requires a Rust
  toolchain at the user's build time** unless we build the
  precompilation/distribution machinery ourselves (no Erlang equivalent of
  `rustler_precompiled` exists).
- **Decision:** This violates constraint #1's spirit for an Erlang-developer
  audience. **Abandoned.** Asking Erlang devs to install cargo is a bridge too
  far.

### 2.3 The pivot: `barrel_vectordb`

Found two pure-Erlang vector DB projects; took
[`barrel_vectordb`](https://github.com/barrel-db/barrel_vectordb) seriously
(trusted author; Apache-2.0; on Hex; v1.5.0 dated 2026-02; real EUnit suite +
benchmarks). Inspection findings:

- It is far more than a toy: HNSW + FAISS + DiskANN + BM25 backends, optional
  Raft clustering, an HTTP gateway, TurboQuant quantization.
- **Its distance layer is pure Erlang with an *optional* plain-C SIMD NIF**
  (AVX2/NEON, ~1,200 LOC C, CMake-built) that it falls back from gracefully
  via `try/catch`. No Rust anywhere.
- **But the assembled product is not "no dependencies":** the store is
  **hardwired to RocksDB** (a C++ NIF — allowed by our rules but a heavyweight
  C++ build, not a drop-in `.so`), and the default `{local, ...}` embedder
  **shells out to Python + sentence-transformers** (violates constraint #3).

The key structural discovery (verified in source): **the HNSW, distance, and
BM25 modules are decoupled from the storage and embedding layers.**
`barrel_vectordb_hnsw.erl` contains zero references to `rocksdb`, `ets`,
`dets`, or `mnesia`. The index is an opaque value passed by the caller, with
`serialize/1` ↔ `deserialize/1` as a clean persistence seam.

**This decoupling is the entire basis for hoopdb.**

---

## 3. The Central Design Tension (named, not hidden)

> **At 3–10k vectors, brute-force k-NN is arguably the *optimal* choice, and
> HNSW is overhead — yet we plan to lift HNSW. Why?**

This is a real tension and we refuse to paper over it. The facts:

- Brute-force over 10k × 768-dim vectors is **exact** (no recall loss), has
  **zero index-build cost**, parallelizes trivially across schedulers, and is
  ~40 lines of Erlang. HNSW trades exactness for sublinear query time — a trade
  that only pays off at much larger N.
- A partial pure-Erlang brute-force benchmark was begun (single-scheduler
  container) but **not completed** — a measurement bug (`ets:info(_, memory)`
  undercounting off-heap refc-binary payload) and a harness timeout cut it
  short. **We have no trustworthy numbers yet.** This is logged as an open item,
  not a finding.

> **Correction (2026-05-22, verified in the lifted `barrel_vectordb_hnsw`
> source — supersedes the "HNSW trades exactness for sublinear query time"
> framing above, which was too simple):** the lifted HNSW does **not** run on
> float32. `insert/3`, `insert_node`, and `search/3` all scalar-quantize every
> vector and query to **int8** unconditionally (`<<MaxAbs:32/float-little,
> Int8Components/binary>>`), and compute distance with a pure-Erlang int8 binary
> fold plus cached norms. A `none`/float32 mode exists in the module but is **not
> wired into the insert/search path**, so float-precision HNSW would require
> patching the library. Three consequences: (a) HNSW is approximate on **two
> axes** — graph-navigation recall loss *and* int8 quantization error — not just
> the navigation loss this section originally implied; (b) the optional **C SIMD
> NIF is a float32 kernel and therefore does not apply to HNSW** — it can only
> accelerate the brute-force float path, so Q3 has an arm-dependent answer; and
> (c) HNSW's memory advantage is partly quantization (int8 ≈ N×D bytes vs the
> §7 float32 figure of ≈ 4×N×D), not purely the graph. Track 1 is directed to
> compare on a precision-matched grid (float32 brute-force, int8 brute-force,
> and the lifted int8 HNSW) and to separate the two HNSW approximation sources.

### Decision: HNSW is a **hypothesis to validate**, not a settled choice.

We lift HNSW because: (a) we trust the implementation and don't want to own a
hand-rolled graph we'd have to test from scratch; (b) the `serialize`/
`deserialize` seam is clean; (c) it buys headroom if a project outgrows the
brute-force comfort zone. **But** the measurement track (Track 1) is mandated to
benchmark brute-force *against* HNSW at target scale and is **explicitly
permitted to recommend brute-force as the default**, demoting HNSW to an
optional larger-corpus backend with a measured crossover threshold N.

If the benchmark shows brute-force winning decisively at 10k, that is a
first-class finding that changes the default — the measurement track is
load-bearing, not ceremonial.

---

## 4. Architecture (the hoops and the boards)

```
                         ┌─────────────────────────────────────┐
                         │            hoopdb (the hoops)        │
                         │                                      │
   YOUR boards ─────────►│  ┌────────────┐   ┌──────────────┐  │
   (you supply these)    │  │ retrieval  │   │   fusion     │  │
                         │  │  - HNSW*   │   │ - RRF        │  │
   ┌──────────────┐      │  │  - brute   │   │ - linear     │  │
   │ embeddings   │─────►│  │  - BM25*   │   └──────────────┘  │
   │ (offline or  │      │  └────────────┘                     │
   │  sidecar)    │      │  ┌────────────┐   ┌──────────────┐  │
   └──────────────┘      │  │ distance*  │   │  persistence │  │
   ┌──────────────┐      │  │ - Erlang   │   │  seam        │  │
   │ persistence  │◄────►│  │ - C SIMD   │   │ - DETS       │  │
   │ DETS/Mnesia  │      │  │   NIF (opt)│   │ - Mnesia     │  │
   └──────────────┘      │  └────────────┘   └──────────────┘  │
                         │                                      │
                         │  * = lifted from barrel_vectordb     │
                         └─────────────────────────────────────┘

   Stage A: chunking (pure Erlang, hoopdb owns)
   Stage B: embedding (LEAVES the BEAM — offline tool or sidecar; see §6)
   Stage C: storage + ANN/BM25 search (hoopdb, in-process Erlang)
```

### 4.1 Modules lifted from `barrel_vectordb` (proudly cited)

| Module | Role | Why lift it |
|---|---|---|
| `barrel_vectordb_hnsw` (915 LOC) | Pure-Erlang HNSW index | Value-semantic, storage-agnostic, versioned (de)serialize |
| `barrel_vectordb_distance` (209 LOC) | Distance kernels + optional C NIF fallback | The exact pure-Erlang kernels we need; graceful degradation |
| `barrel_vectordb_bm25` (399 LOC) | Pure-Erlang BM25 | Symmetric API to HNSW; zero ML dependency |
| `barrel_vectordb_turboquant`* | Vector quantization | Optional; configurable off; memory reduction if ever needed |

*TurboQuant is optional and off by the default config we choose.

### 4.2 Verified API seams (real signatures, from source)

**HNSW** (`hnsw_index()` is an opaque value; insert/delete return a new value):
```erlang
-spec new(map()) -> hnsw_index().
    %% Options: m (16), m_max0 (M*2), ef_construction (200),
    %%          distance_fn (cosine), dimension, quantization (scalar)
-spec insert(hnsw_index(), binary(), [float()]) -> hnsw_index().
-spec search(hnsw_index(), [float()], pos_integer()) -> [{binary(), float()}].
-spec search(hnsw_index(), [float()], pos_integer(), map()) -> [{binary(), float()}].
    %% Options: ef_search (max(K,50)), ...
-spec delete(hnsw_index(), binary()) -> hnsw_index().
-spec serialize(hnsw_index()) -> binary().          %% the persistence seam
-spec deserialize(binary()) -> {ok, hnsw_index()} | {error, term()}.
    %% format is versioned: <<2:8, Size:32, MaxLayer:8, Dim:16, Rest/binary>>
    %% with a <<1:8, ...>> v1 fallback path
```

**BM25** (symmetric shape — same value-semantic pattern):
```erlang
-spec new(map()) -> bm25_index().
-spec add(bm25_index(), binary(), binary()) -> bm25_index().      %% DocId, Text
-spec search(bm25_index(), binary(), pos_integer()) -> [{binary(), float()}].
-spec encode(bm25_index(), binary()) -> sparse_vector().
-spec stats(bm25_index()) -> map().
```

**Distance** (binary path tries NIF, falls back to Erlang list kernel):
```erlang
-spec dot_product(vector(), vector()) -> float().
-spec cosine_distance(vector(), vector()) -> float().
-spec cosine_distance_normalized(vector(), vector()) -> float().  %% pre-normalized fast path
-spec nif_available() -> boolean().
```

The symmetry between HNSW `search/3` and BM25 `search/3` — both returning
`[{binary(), float()}]` — is what makes hybrid fusion (§5) trivial.

### 4.3 What hoopdb writes itself

- **Chunking** (`hoopdb_chunk`): Markdown-structure-aware splitting (§6, Track 2).
- **Persistence seam** (`hoopdb_store`): a `gen_server` owning a DETS or Mnesia
  table; persists the serialized index blob + document rows. **Does NOT model
  the graph itself** — the index stays an opaque blob (single source of truth).
- **Fusion** (`hoopdb_fusion`): RRF and linear combination over the two result
  lists.
- **Top-level API** (`hoopdb`): `add_vector/`, `search_vector/`, `search_text/`
  (BM25), `search_hybrid/`.

---

## 5. Retrieval Strategy

Three retrievers, fused:

1. **BM25** (pure Erlang, **no embedding required**) — the workhorse for live
   text queries. Lexical, exact, zero ML dependency.
2. **Vector** (HNSW or brute-force) — semantic recall for paraphrase/synonymy.
3. **Hybrid** — RRF or linear fusion of (1) and (2).

A key realization that loops back to the original problem: **a pure-Erlang RAG
over textbooks may reasonably lean on BM25 as the *primary* retriever** (no
embedding runtime at all for queries), with vector search as an enhancement.
Hybrid BM25+vector is frequently *better* than vector alone for technical
corpora. Track 2 measures this directly.

---

## 6. The Embedding Boundary (the part LanceDB was hiding)

The prior Rust stack let `lancedb` quietly own three stages. hoopdb makes them
explicit:

- **Stage A — Chunking** (pure Erlang, hoopdb owns). Structure-aware Markdown
  splitting. Quality is won or lost here. → **Track 2.**
- **Stage B — Embedding** (MUST leave the BEAM). Running a sentence-transformer
  is matrix math over learned weights; nothing on the BEAM does this at speed.
  **This is the one stage that requires something outside Erlang.**
  - **Corpus embedding: offline.** A build-time tool (Python sentence-
    transformers / `llama.cpp` / Ollama) produces `{chunk_id, text, [floats]}`;
    Erlang ingests the file. The tool **never ships** with hoopdb — it's a
    build-time instrument, like a compiler. Runtime stays pure Erlang. This fits
    the "one-time vector generation is acceptable" stance.
  - **Query embedding: the genuine wrinkle.** A live text query must be embedded
    by the *same model* as the corpus. Options: (1) a tiny runtime sidecar
    (Ollama/`llama.cpp` `--embedding`) called via `hackney` — one model, one
    short string, low load; (2) precompute if queries are from a fixed set; (3)
    **the escape hatch: route live text queries through BM25** (no embedding
    needed) and reserve vector search for when a query vector already exists.
- **Stage C — Storage + search** (hoopdb, in-process). This is *all LanceDB was
  actually doing.* Replaced fully in Erlang.

**Constraint compliance:** offline corpus embedding keeps the *runtime* free of
Python. The only place a runtime non-Erlang dependency can appear is query
embedding for the vector path — and option (3) eliminates even that.

---

## 7. Persistence Design (DETS vs Mnesia)

Two things to persist, different access patterns:

1. **The HNSW/BM25 index** — one logical blob via `serialize/1`. Written rarely
   (post-batch / checkpoint), read once at startup.
2. **The document store** — `id → {text, metadata, vector}`. Random-access by
   id, read on every query to hydrate results.

**Decision: start with DETS; design the seam so Mnesia is a swap, not a rewrite.**

- **DETS** fits the scale: whole corpus ≪ the 2 GB/file cap (10k × 768-dim f32
  ≈ 30 MB of vectors). Simple (`open_file`/`insert`/`lookup`/`close`). The
  classic DETS risk — corruption-requiring-repair on unclean shutdown — is
  mitigated by treating the serialized index blob as *rebuildable*: on
  unhealthy reopen, `deserialize` the last good checkpoint or rebuild from the
  stored vectors. Repair of a 30 MB file is fast.
- **Mnesia** buys transactions, `disc_copies` (RAM-speed reads + disk
  durability), and a multi-node story — none of which a single-node few-thousand-
  doc RAG needs *yet*. Choose Mnesia from day one only if ACID-on-concurrent-
  writes, RAM+disk reads, or clustering are foreseeable.

**Architectural rule (MUST):** persist the index as one **opaque blob**; persist
documents as individual rows. Do **not** model the HNSW graph as per-node
DETS/Mnesia records. The library owns graph serialization; the store is a dumb
durable bucket. Mixing the two creates two sources of truth that drift.

---

## 8. Explicitly Deferred (out of scope for inception)

- **The graph layer** (the original "graphDB RAG" / `petgraph` analogue).
  hoopdb's inception focuses on vector + BM25 + hybrid retrieval. A
  knowledge-graph layer (entities/relations over chunks) is a *later* milestone
  once retrieval is measured and solid.
- **TurboQuant quantization** — available (lifted) but configured off; revisit
  only if memory becomes a constraint (it won't at 10k vectors).
- **FAISS / DiskANN backends** — explicitly not lifted (FAISS = C++ NIF +
  system lib; DiskANN = larger-scale concern).
- **Clustering / HTTP gateway** — `barrel_vectordb` has these; hoopdb does not
  need them. Use the full barrel if you do.

---

## 9. Open Questions → routed to discovery tracks

| # | Question | Track |
|---|---|---|
| Q1 | At 3–10k vectors, does brute-force beat HNSW on query latency? Where is the crossover N? | Track 1 |
| Q2 | What is the real per-element/per-query cost of the pure-Erlang distance kernel (single-core measured, multi-core projected)? | Track 1 |
| Q3 | Does the C SIMD NIF meaningfully help at this scale, or is it irrelevant? | Track 1 |
| Q4 | Ingest cost: index-build time for HNSW vs brute-force (which has none)? | Track 1 |
| Q5 | What Markdown-aware chunking strategy maximizes retrieval quality on textbook chapters? | Track 2 |
| Q6 | BM25 vs vector vs hybrid: which retriever (or fusion) is best for this corpus, and is the vector path even necessary as the primary? | Track 2 |
| Q7 | Memory footprint of the corpus under each store representation? | Track 1 |

---

## 10. Decisions Locked at Inception

1. **Project = hoopdb**, Apache-2.0, proudly built on (and citing)
   `barrel_vectordb`.
2. **Lift** `barrel_vectordb_hnsw`, `_distance`, `_bm25` (+ `_turboquant`
   optional/off). Do **not** lift store/embed/cluster/gateway/faiss/diskann.
3. **Runtime is pure Erlang + optional plain-C SIMD NIF.** No Rust/Elixir/
   Python at runtime. Offline embedding is a build-time tool that never ships.
4. **Persistence: DETS first, Mnesia-swappable seam.** Index = opaque blob;
   docs = rows; single source of truth for the graph stays in the library.
5. **HNSW is a hypothesis.** Track 1 may recommend brute-force as default and
   demote HNSW to an optional larger-corpus backend with a measured threshold.
   Findings drive the decision. *(Correction 2026-05-22: the lifted HNSW is
   int8-scalar-quantized on its hot path — approximate on two axes, and the C
   SIMD NIF does not apply to it. See the correction note in §3. This widens the
   Track 1 grid and means "HNSW vs brute-force" is also "int8 vs float32," not a
   pure algorithm comparison.)*
6. **Retrieval: BM25 + vector + hybrid**, with BM25 viable as primary — and
   Track 2 is authorized to find the vector path *unnecessary* as primary if
   the data supports it.
7. **Graph layer deferred** to a post-retrieval milestone.
8. **The two discovery tracks are run goal-oriented**, not prescriptively: the
   CDC prompts define the questions, the hard boundaries (runtime purity,
   lift-don't-reinvent, attribution, reproducibility), and the acceptance bar —
   and leave module names, harness structure, the measurement grid, and
   technique to CDC/CC's judgment. Hard-won methodology (core-count labeling,
   binary-memory accounting, recall-needs-structure, pre-registered judgments)
   is carried as *known traps that invalidate results*, not as prescribed steps.
   The track framing follows the open-question cleavage in §9 (Q1–Q4,Q7 =
   performance → Track 1; Q5–Q6 = quality → Track 2) rather than any pre-drawn
   boundary.

---

## 11. Environment Note (for reproducibility)

Research-phase measurements used OTP 25 (ERTS 13.2.2.5) in a
**single-scheduler / single-logical-CPU** container. Consequence: single-core
and per-element numbers are *measurable and trustworthy*; multi-core scaling
must be *projected* (brute-force k-NN is embarrassingly parallel — independent
dot products — so linear projection to N cores is sound but must be labeled as
projection, not measurement). Tracks should re-run on representative
multi-core hardware where possible and label measured-vs-projected explicitly.
