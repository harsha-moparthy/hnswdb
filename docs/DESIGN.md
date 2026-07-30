# Design notes

## HNSW core (`hnsw/`)

The graph follows Malkov & Yashunin (2016): each vector gets a level
drawn from a geometric distribution (`mL = 1/ln(M)`); searches descend
greedily from the top layer and run beam search (`efSearch`) on layer 0;
inserts run beam search per layer (`efConstruction`) and select
neighbors with the pruning heuristic (Algorithm 4), which keeps edges
spread across directions instead of clustered — that is what keeps the
graph navigable.

### Concurrency model

- **Storage** is chunked (8192 vectors/chunk) behind an
  `atomic.Pointer[snapshot]`. Growth copies the chunk-pointer slice,
  never chunk contents, so a reader's loaded snapshot stays valid
  forever. Vectors are written before the snapshot that makes their id
  visible is published; the release/acquire chain through node mutexes
  makes them safe to read lock-free.
- **Neighbor lists** take a per-node `RWMutex`. Searches copy a list
  out under `RLock` and traverse the copy; inserts mutate under `Lock`.
- **Tombstones** are an atomic bitmap (CAS loop in `Delete`).
- A pooled epoch-stamped visited array avoids clearing between
  searches and avoids allocation on the hot path.

`go test ./... -race` covers concurrent insert + search + delete.

### Deletions

`Delete` only sets a tombstone: the node keeps routing traffic (it
stays traversable) but is excluded from result sets. This preserves
graph connectivity — actually unlinking nodes from an HNSW graph
degrades recall for its former neighbors. The cost is that beams wade
through dead nodes, so latency grows with the tombstone fraction
(measured in `bench/results/delete_sift1m.csv`); compaction rebuilds
the graph from live vectors in parallel and restores latency.

## Filtered search (`db/strategy.go`)

Filtered k-NN ("nearest where tenant = X") breaks naive HNSW at both
ends of the selectivity spectrum:

- **Pre-filtering** (search only matching nodes) destroys graph
  connectivity when few nodes match — the beam gets stranded.
- **Post-filtering** (search, then drop non-matches) wastes almost all
  its work when few results survive the filter.

Three executable strategies, one cost-based switch:

| strategy | mechanism | wins when |
|---|---|---|
| `brute_force` | exact scan of exactly the matching ids | few matches (cost = matchCount dists, recall 1.0) |
| `filtered_traversal` | beam traverses the whole graph, only matches enter the result set | mid selectivity |
| `post_filter` | unfiltered search with beam widened by 1/selectivity, retry doubling, brute fallback | most vectors match |

`auto` picks by match count and selectivity; thresholds come from the
SIFT1M sweep (crossovers at ~5% and ~50%). The match bitmap comes from
inverted indexes (eq/in) or a numeric column scan (ranges), so
selectivity is known exactly before choosing — no cardinality
estimation needed.

## What is deliberately not here

- No product quantization / SQ compression (vectors are float32).
- No mmap or disk-resident graph; the index is in-memory with binary
  snapshots.
- No multi-node sharding/replication.
- Filter model is conjunction-only (`must`); no nested boolean trees.
