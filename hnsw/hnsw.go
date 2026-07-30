// Package hnsw implements the Hierarchical Navigable Small World graph
// index (Malkov & Yashunin, 2016) for approximate nearest neighbor
// search, with support for concurrent inserts/searches, predicate
// filtering during traversal, and tombstone deletions.
package hnsw

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
	"sync"
	"sync/atomic"
)

const (
	chunkBits = 13
	chunkSize = 1 << chunkBits // vectors per storage chunk
	chunkMask = chunkSize - 1
)

// Config holds index construction parameters.
type Config struct {
	Dim    int
	Metric Metric
	// M is the max neighbors per node on layers > 0; layer 0 allows 2M.
	// Higher M = denser graph = better recall, more memory, slower build.
	M int
	// EfConstruction is the beam width used while building. Higher =
	// better graph quality, slower build.
	EfConstruction int
	// Seed makes level assignment deterministic when non-zero.
	Seed int64
}

func (c *Config) defaults() error {
	if c.Dim <= 0 {
		return errors.New("hnsw: Dim must be positive")
	}
	if c.M <= 1 {
		c.M = 16
	}
	if c.EfConstruction < c.M {
		c.EfConstruction = 200
	}
	if c.Metric == "" {
		c.Metric = L2
	}
	return nil
}

// node is one graph vertex. Neighbor lists are guarded by mu; the
// vector and level are immutable after publication.
type node struct {
	mu        sync.RWMutex
	level     int
	neighbors [][]uint32 // per layer, 0..level
}

type nodeChunk [chunkSize]node

// snapshot is an immutable view of the index storage. Growth publishes
// a new snapshot; chunk contents for ids < count never change, so
// readers can use a loaded snapshot without locks.
type snapshot struct {
	count     int
	vecChunks [][]float32  // each len chunkSize*dim
	nodChunks []*nodeChunk // stable addresses
	entry     uint32       // entry point id (valid when count > 0)
	maxLevel  int
}

// Index is a thread-safe HNSW graph. Internal ids are assigned
// sequentially from 0 in insertion order and never reused.
type Index struct {
	cfg   Config
	dist  DistFunc
	mL    float64
	mmax0 int

	mu   sync.Mutex // serializes growth and entry-point updates
	snap atomic.Pointer[snapshot]
	rng  *rand.Rand

	deleted  []uint64 // atomic tombstone bitmap, sized on growth
	delMu    sync.Mutex
	delCount atomic.Int64

	visitedPool sync.Pool
}

// Result is one search hit.
type Result struct {
	ID   uint32
	Dist float32
}

// New creates an empty index.
func New(cfg Config) (*Index, error) {
	if err := cfg.defaults(); err != nil {
		return nil, err
	}
	seed := cfg.Seed
	if seed == 0 {
		seed = rand.Int63()
	}
	ix := &Index{
		cfg:   cfg,
		dist:  distFor(cfg.Metric),
		mL:    1 / math.Log(float64(cfg.M)),
		mmax0: cfg.M * 2,
		rng:   rand.New(rand.NewSource(seed)),
	}
	ix.snap.Store(&snapshot{})
	ix.visitedPool.New = func() any { return &visited{} }
	return ix, nil
}

// Config returns the effective configuration.
func (ix *Index) Config() Config { return ix.cfg }

// Len returns the number of vectors ever inserted (including deleted).
func (ix *Index) Len() int { return ix.snap.Load().count }

// DeletedCount returns the number of tombstoned vectors.
func (ix *Index) DeletedCount() int { return int(ix.delCount.Load()) }

// maxLayerFor caps sampled levels so a pathological RNG draw cannot
// allocate an absurd number of layers.
const maxLayer = 30

// Add inserts a vector and returns its internal id.
// Safe for concurrent use.
func (ix *Index) Add(vec []float32) (uint32, error) {
	if len(vec) != ix.cfg.Dim {
		return 0, fmt.Errorf("hnsw: dim %d, want %d", len(vec), ix.cfg.Dim)
	}
	if ix.cfg.Metric == Cosine {
		v := make([]float32, len(vec))
		copy(v, vec)
		Normalize(v)
		vec = v
	}

	id, level, snap := ix.reserve(vec)

	if id == 0 {
		return id, nil // first node: already the entry point
	}

	s := searcher{ix: ix, snap: snap}
	defer s.release()

	// Greedy descent through layers above the new node's level.
	ep := candidate{id: snap.entry, dist: ix.dist(vec, s.vec(snap.entry))}
	for lc := snap.maxLevel; lc > level; lc-- {
		ep = s.greedyClosest(vec, ep, lc)
	}

	// Beam search + connect on layers min(maxLevel, level)..0.
	// Tombstoned nodes stay linkable during construction: they are
	// still graph vertices until a rebuild removes them.
	eps := []candidate{ep}
	for lc := min(level, snap.maxLevel); lc >= 0; lc-- {
		w := s.searchLayer(vec, eps, ix.cfg.EfConstruction, lc, nil, 0, true)
		selected := ix.selectHeuristic(&s, vec, w, ix.cfg.M)
		ix.connect(&s, id, selected, lc)
		// selectHeuristic drains w, so seed the next layer with the
		// selected neighbors instead.
		eps = append(eps[:0], selected...)
	}

	// Promote to entry point if this node's level is a new maximum.
	if level > snap.maxLevel {
		ix.mu.Lock()
		cur := ix.snap.Load()
		if level > cur.maxLevel {
			ns := *cur
			ns.entry = id
			ns.maxLevel = level
			ix.snap.Store(&ns)
		}
		ix.mu.Unlock()
	}
	return id, nil
}

// reserve allocates a slot, copies the vector, samples a level, and
// publishes a snapshot in which the new id is visible.
func (ix *Index) reserve(vec []float32) (uint32, int, *snapshot) {
	ix.mu.Lock()
	cur := ix.snap.Load()
	id := uint32(cur.count)

	level := int(math.Floor(-math.Log(1-ix.rng.Float64()) * ix.mL))
	if level > maxLayer {
		level = maxLayer
	}

	ns := *cur
	ci, off := int(id)>>chunkBits, int(id)&chunkMask
	if ci == len(ns.vecChunks) {
		// Copy-on-write growth keeps old snapshots valid for readers.
		ns.vecChunks = append(append([][]float32{}, cur.vecChunks...),
			make([]float32, chunkSize*ix.cfg.Dim))
		ns.nodChunks = append(append([]*nodeChunk{}, cur.nodChunks...),
			new(nodeChunk))
		ix.growDeleted(len(ns.nodChunks) * chunkSize)
	}
	copy(ns.vecChunks[ci][off*ix.cfg.Dim:(off+1)*ix.cfg.Dim], vec)

	n := &ns.nodChunks[ci][off]
	n.level = level
	n.neighbors = make([][]uint32, level+1)
	cap0 := ix.mmax0 + 1
	capL := ix.cfg.M + 1
	n.neighbors[0] = make([]uint32, 0, cap0)
	for l := 1; l <= level; l++ {
		n.neighbors[l] = make([]uint32, 0, capL)
	}

	ns.count = cur.count + 1
	if id == 0 {
		ns.entry = 0
		ns.maxLevel = level
	}
	ix.snap.Store(&ns)
	ix.mu.Unlock()
	return id, level, ix.snap.Load()
}

func (ix *Index) growDeleted(bits int) {
	ix.delMu.Lock()
	words := (bits + 63) / 64
	if words > len(ix.deleted) {
		nd := make([]uint64, words)
		copy(nd, ix.deleted)
		ix.deleted = nd
	}
	ix.delMu.Unlock()
}

// Delete tombstones an id. The node stays in the graph (searches
// traverse through it) but is excluded from results. Returns false if
// already deleted or out of range.
func (ix *Index) Delete(id uint32) bool {
	if int(id) >= ix.Len() {
		return false
	}
	w, b := id>>6, uint64(1)<<(id&63)
	for {
		old := atomic.LoadUint64(&ix.deleted[w])
		if old&b != 0 {
			return false
		}
		if atomic.CompareAndSwapUint64(&ix.deleted[w], old, old|b) {
			ix.delCount.Add(1)
			return true
		}
	}
}

// IsDeleted reports whether id is tombstoned.
func (ix *Index) IsDeleted(id uint32) bool {
	if int(id) >= ix.Len() {
		return false
	}
	return atomic.LoadUint64(&ix.deleted[id>>6])&(uint64(1)<<(id&63)) != 0
}

// Vector returns a copy of the stored vector.
func (ix *Index) Vector(id uint32) []float32 {
	snap := ix.snap.Load()
	if int(id) >= snap.count {
		return nil
	}
	d := ix.cfg.Dim
	ci, off := int(id)>>chunkBits, int(id)&chunkMask
	out := make([]float32, d)
	copy(out, snap.vecChunks[ci][off*d:(off+1)*d])
	return out
}

// finalizeDists converts internal ordering distances to their
// user-facing form: Cosine reports 1 - cos(a,b) in [0,2] instead of
// the raw negated dot product used internally. L2 stays squared and
// Dot stays negated inner product (both documented; smaller = closer).
func (ix *Index) finalizeDists(res []Result) []Result {
	if ix.cfg.Metric == Cosine {
		for i := range res {
			res[i].Dist += 1
		}
	}
	return res
}

// SearchOptions tunes a query.
type SearchOptions struct {
	// Ef is the beam width at layer 0; effective value is max(Ef, k).
	Ef int
	// Filter restricts results to ids where Filter(id) is true. The
	// graph is still traversed through non-matching nodes.
	Filter func(uint32) bool
	// MaxVisit caps visited nodes (0 = unlimited); guards against
	// runaway traversal under highly selective filters.
	MaxVisit int
}

// Search returns the (approximate) k nearest non-deleted neighbors.
func (ix *Index) Search(q []float32, k int, opts SearchOptions) ([]Result, error) {
	if len(q) != ix.cfg.Dim {
		return nil, fmt.Errorf("hnsw: dim %d, want %d", len(q), ix.cfg.Dim)
	}
	snap := ix.snap.Load()
	if snap.count == 0 || k <= 0 {
		return nil, nil
	}
	if ix.cfg.Metric == Cosine {
		v := make([]float32, len(q))
		copy(v, q)
		Normalize(v)
		q = v
	}
	ef := max(opts.Ef, k)

	s := searcher{ix: ix, snap: snap}
	defer s.release()

	ep := candidate{id: snap.entry, dist: ix.dist(q, s.vec(snap.entry))}
	for lc := snap.maxLevel; lc >= 1; lc-- {
		ep = s.greedyClosest(q, ep, lc)
	}
	w := s.searchLayer(q, []candidate{ep}, ef, 0, opts.Filter, opts.MaxVisit, false)

	if len(w) > k {
		// w is a max-heap; pop down to k.
		for len(w) > k {
			w.pop()
		}
	}
	out := make([]Result, len(w))
	for i := len(w) - 1; i >= 0; i-- {
		c := w.pop()
		out[i] = Result{ID: c.id, Dist: c.dist}
	}
	return ix.finalizeDists(out), nil
}

// BruteSearch computes exact k nearest neighbors by linear scan,
// honoring the filter and tombstones. Used for ground truth and as the
// high-selectivity fallback strategy.
func (ix *Index) BruteSearch(q []float32, k int, filter func(uint32) bool) ([]Result, error) {
	if len(q) != ix.cfg.Dim {
		return nil, fmt.Errorf("hnsw: dim %d, want %d", len(q), ix.cfg.Dim)
	}
	if ix.cfg.Metric == Cosine {
		v := make([]float32, len(q))
		copy(v, q)
		Normalize(v)
		q = v
	}
	snap := ix.snap.Load()
	d := ix.cfg.Dim
	var res maxHeap
	for id := 0; id < snap.count; id++ {
		u := uint32(id)
		if ix.IsDeleted(u) || (filter != nil && !filter(u)) {
			continue
		}
		vec := snap.vecChunks[id>>chunkBits][(id&chunkMask)*d : (id&chunkMask+1)*d]
		dist := ix.dist(q, vec)
		if len(res) < k {
			res.push(candidate{id: u, dist: dist})
		} else if dist < res[0].dist {
			res.pop()
			res.push(candidate{id: u, dist: dist})
		}
	}
	out := make([]Result, len(res))
	for i := len(res) - 1; i >= 0; i-- {
		c := res.pop()
		out[i] = Result{ID: c.id, Dist: c.dist}
	}
	return ix.finalizeDists(out), nil
}

// BruteSearchIDs scans only the given candidate ids (already known to
// match a filter), skipping tombstones.
func (ix *Index) BruteSearchIDs(q []float32, k int, ids []uint32) []Result {
	if ix.cfg.Metric == Cosine {
		v := make([]float32, len(q))
		copy(v, q)
		Normalize(v)
		q = v
	}
	snap := ix.snap.Load()
	d := ix.cfg.Dim
	var res maxHeap
	for _, u := range ids {
		if int(u) >= snap.count || ix.IsDeleted(u) {
			continue
		}
		i := int(u)
		vec := snap.vecChunks[i>>chunkBits][(i&chunkMask)*d : (i&chunkMask+1)*d]
		dist := ix.dist(q, vec)
		if len(res) < k {
			res.push(candidate{id: u, dist: dist})
		} else if dist < res[0].dist {
			res.pop()
			res.push(candidate{id: u, dist: dist})
		}
	}
	out := make([]Result, len(res))
	for i := len(res) - 1; i >= 0; i-- {
		c := res.pop()
		out[i] = Result{ID: c.id, Dist: c.dist}
	}
	return ix.finalizeDists(out)
}
