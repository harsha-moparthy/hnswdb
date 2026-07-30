# hnswdb

A vector database built from scratch in Go: HNSW index, filtered search
with selectivity-adaptive strategy switching, tombstone deletions with
compaction, binary snapshots, and an HTTP API. Zero dependencies
(stdlib only). Benchmarked honestly against exact brute-force ground
truth on SIFT1M (1M x 128d).

## Why

Vector search sits under every RAG and memory system, and the hard part
is not the textbook index — it is *filtered* search ("nearest neighbors
where tenant = X and year > Y"), which breaks naive HNSW at both ends
of the selectivity spectrum: pre-filtering strands the beam when few
nodes match, post-filtering throws away almost all its work. This repo
implements the index and treats the filtered-search problem as a query
planning problem, with measurements to back every claim.

## Results (SIFT1M, Apple M4 Pro, single-threaded queries)

### Recall@10 vs latency

![recall vs latency](docs/recall_latency.png)

| M | efC | efSearch | recall@10 | p50 | p99 | QPS |
|---|-----|----------|-----------|-----|-----|-----|
| 16 | 200 | 40  | 0.915 | 0.52 ms | 1.6 ms | 1,787 |
| 16 | 200 | 80  | 0.971 | 0.76 ms | 1.3 ms | 1,290 |
| 16 | 200 | 200 | 0.994 | 1.8 ms  | 4.0 ms | 519 |
| 32 | 200 | 120 | 0.994 | 1.5 ms  | 5.0 ms | 599 |
| 32 | 200 | 400 | 0.998 | 2.8 ms  | 6.6 ms | 337 |

Exact brute-force scan of the same 1M vectors: **~81 ms/query** — the
graph is ~100x faster at 0.97 recall. Build: 1M vectors in 127 s
(~7,900 vec/s) at M=16/efC=200 with 14 parallel workers. Ground truth
is the dataset's official `sift_groundtruth.ivecs`.
Full grid: [`bench/results/recall_sift1m.csv`](bench/results/recall_sift1m.csv).

### Filtered search: strategy vs selectivity

![filter strategies](docs/filter_strategies.png)

Three execution strategies and a cost-based `auto` switch
(k=10, ef=100, filter = uniform bitmap over 1M vectors, recall measured
against exact filtered ground truth):

| selectivity | brute_force | filtered_traversal | post_filter | auto picks | auto p50 |
|-------------|------------|--------------------|-------------|------------|----------|
| 0.1% (1k match)   | **0.08 ms** | 208 ms | 78 ms | brute_force | 0.08 ms |
| 1% (10k)          | **1.2 ms** | 39 ms | 32 ms | brute_force | 0.9 ms |
| 5% (50k)          | **4.9 ms** | 9.9 ms | 10.4 ms | brute_force | 4.4 ms |
| 10% (100k)        | 9.4 ms | **5.2 ms** | 5.7 ms | filtered_traversal | 5.5 ms |
| 25% (250k)        | 18.4 ms | **2.5 ms** | 2.5 ms | filtered_traversal | 2.4 ms |
| 50% (500k)        | 40.6 ms | **1.5 ms** | 1.7 ms | post_filter | 1.7 ms |
| 90% (900k)        | 79.4 ms | 1.0 ms | **1.9 ms** (recall 0.996 vs 0.988) | post_filter | 2.1 ms |

The switch stays within ~25% of the per-point winner on latency at
every selectivity except 90%, where it deliberately pays 2x latency for
post-filter's higher recall (0.996 vs 0.988) — and it avoids the
catastrophic corners (a fixed graph-traversal policy is **2,500x
slower** than auto at 0.1% selectivity). All strategies hold recall
≥ 0.987; brute force is exact by construction. Because the match bitmap
comes from inverted metadata indexes, selectivity is known exactly
before choosing — no cardinality estimation involved.
Data: [`bench/results/filter_sift1m.csv`](bench/results/filter_sift1m.csv).

### Deletions

![deletion behavior](docs/deletion.png)

Deletes are tombstones: the node keeps routing searches (removing edges
would fracture the graph) but is excluded from results.

| state | live | recall@10 | p50 |
|-------|------|-----------|-----|
| baseline | 1,000,000 | 0.977 | 0.56 ms |
| 10% deleted | 900,000 | 0.980 | 0.60 ms |
| 30% deleted | 700,000 | 0.984 | 0.77 ms |
| 50% deleted | 500,000 | 0.989 | 1.44 ms |
| rebuilt at 50% | 500,000 | 0.981 | 0.83 ms |

Recall stays healthy but latency grows ~2.6x at 50% tombstones (the
beam wades through dead nodes); a parallel rebuild (56 s for 500k
vectors) restores it. This is why real vector databases compact.
Data: [`bench/results/delete_sift1m.csv`](bench/results/delete_sift1m.csv).

## Usage

### HTTP API

```bash
go run ./cmd/hnswdb            # listens on :6333
```

```bash
# create a collection
curl -X PUT localhost:6333/collections/docs \
  -d '{"dim":384,"metric":"cosine","m":16,"ef_construction":200}'

# upsert points with metadata
curl -X POST localhost:6333/collections/docs/points -d '{
  "points":[{"id":"a1","vector":[...],
             "metadata":{"tenant":"acme","year":2026}}]}'

# filtered search — response reports which strategy executed
curl -X POST localhost:6333/collections/docs/search -d '{
  "vector":[...], "k":5,
  "filter":{"must":[{"field":"tenant","eq":"acme"},
                    {"field":"year","gte":2025}]}}'
# -> {"hits":[...], "strategy":"brute_force", "match_count":1207, ...}

curl -X DELETE localhost:6333/collections/docs/points/a1
curl -X POST   localhost:6333/collections/docs/compact -d '{}'
curl -X POST   localhost:6333/collections/docs/snapshot -d '{"path":"docs.snap"}'
```

Filters support `eq`, `in`, and numeric ranges (`gt/gte/lt/lte`) over
JSON metadata, combined with `must` (AND). `strategy` can be forced to
`brute_force`, `filtered_traversal`, or `post_filter`; default `auto`.

### Library

```go
ix, _ := hnsw.New(hnsw.Config{Dim: 128, M: 16, EfConstruction: 200})
id, _ := ix.Add(vec)                     // concurrency-safe
res, _ := ix.Search(q, 10, hnsw.SearchOptions{Ef: 100})
ix.Delete(id)                            // tombstone
```

## Reproduce

```bash
make test                # unit tests
make race                # race-detector pass (concurrent add/search/delete)
make bench-sift          # downloads SIFT1M (~500 MB) and runs all three suites
make plots               # render docs/*.png from bench/results/*.csv
```

Benchmarks were run on an Apple M4 Pro (14 cores, 48 GB); queries are
single-threaded, builds use all cores. Synthetic mode
(`-synth-dim`) exists for quick runs and CI smoke tests.

## Design

See [docs/DESIGN.md](docs/DESIGN.md). Highlights:

- **Lock-free reads**: storage is chunked behind an atomic snapshot
  pointer (copy-on-write growth), neighbor lists take per-node RWMutex,
  visited-sets are pooled epoch arrays. Parallel build + concurrent
  search/delete pass `-race`.
- **Neighbor selection** uses the pruning heuristic from the paper
  (Algorithm 4), which is what keeps the graph navigable; plain
  closest-M selection clusters edges and quietly wrecks recall.
- **Strategy switch** is cost-based: brute force costs exactly
  `matchCount` distance computations; graph traversal costs roughly
  `ef·M/selectivity`. Thresholds (5%, 50%) come from the measured
  crossovers, not guesses.

## Limitations

- In-memory index (binary snapshots for persistence; no WAL, no mmap).
- Float32 vectors only — no quantization (PQ/SQ), so memory is
  `4·dim` bytes/vector plus graph overhead (~0.7 GB total for SIFT1M
  at M=16).
- Filters are conjunctions only; no nested boolean expressions.
- Single node; no sharding or replication.
- Tombstoned ids are excluded from results but still traversed;
  heavy-delete workloads need periodic `compact`.
