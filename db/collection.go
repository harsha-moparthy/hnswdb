// Package db layers a vector-database collection on top of the hnsw
// index: external string ids, JSON metadata with inverted indexes,
// filtered search with selectivity-adaptive strategy switching,
// tombstone deletion with compaction, and binary snapshots.
package db

import (
	"encoding/json"
	"fmt"
	"math/bits"
	"runtime"
	"sync"

	"github.com/harsha-moparthy/hnswdb/hnsw"
)

// CollectionConfig configures a collection.
type CollectionConfig struct {
	Name           string      `json:"name"`
	Dim            int         `json:"dim"`
	Metric         hnsw.Metric `json:"metric"`
	M              int         `json:"m"`
	EfConstruction int         `json:"ef_construction"`
}

// Point is one vector with identity and metadata.
type Point struct {
	ID       string         `json:"id"`
	Vector   []float32      `json:"vector"`
	Metadata map[string]any `json:"metadata,omitempty"`
}

// SearchHit is one query result.
type SearchHit struct {
	ID       string         `json:"id"`
	Distance float32        `json:"distance"`
	Metadata map[string]any `json:"metadata,omitempty"`
}

// SearchResponse carries hits plus plan diagnostics.
type SearchResponse struct {
	Hits       []SearchHit `json:"hits"`
	Strategy   Strategy    `json:"strategy"`
	MatchCount int         `json:"match_count,omitempty"`
	Attempts   int         `json:"attempts"`
}

// Collection is a named, thread-safe vector collection.
//
// Locking: writeMu serializes writers (Upsert/Delete/Compact) so a
// compaction can never discard a concurrent write; mu guards the data
// structures and lets readers proceed while a compaction rebuilds.
type Collection struct {
	writeMu sync.Mutex
	mu      sync.RWMutex
	cfg     CollectionConfig
	ix      *hnsw.Index

	extToInt map[string]uint32
	intToExt []string         // by internal id ("" once re-deleted)
	meta     []map[string]any // by internal id

	// eqIndex maps field -> normalized value key -> id bitmap.
	eqIndex map[string]map[string]*Bitset
	// numIndex holds numeric field columns for range clauses:
	// value by internal id plus a presence bitmap.
	numIndex map[string]*numColumn
}

type numColumn struct {
	vals    []float64
	present *Bitset
}

// NewCollection creates an empty collection.
func NewCollection(cfg CollectionConfig) (*Collection, error) {
	if cfg.Name == "" {
		return nil, fmt.Errorf("collection name required")
	}
	ix, err := hnsw.New(hnsw.Config{
		Dim: cfg.Dim, Metric: cfg.Metric,
		M: cfg.M, EfConstruction: cfg.EfConstruction,
	})
	if err != nil {
		return nil, err
	}
	hc := ix.Config()
	cfg.Dim, cfg.Metric, cfg.M, cfg.EfConstruction = hc.Dim, hc.Metric, hc.M, hc.EfConstruction
	return &Collection{
		cfg:      cfg,
		ix:       ix,
		extToInt: map[string]uint32{},
		eqIndex:  map[string]map[string]*Bitset{},
		numIndex: map[string]*numColumn{},
	}, nil
}

// Config returns the collection configuration.
func (c *Collection) Config() CollectionConfig {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.cfg
}

// Stats summarizes collection state.
type Stats struct {
	Points     int `json:"points"`     // live vectors
	Tombstones int `json:"tombstones"` // deleted but not compacted
	IndexSize  int `json:"index_size"` // graph nodes incl. tombstones
}

// Stats returns current counts.
func (c *Collection) Stats() Stats {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return Stats{
		Points:     len(c.extToInt),
		Tombstones: c.ix.DeletedCount(),
		IndexSize:  c.ix.Len(),
	}
}

// Upsert inserts points; an existing external id is tombstoned and
// re-inserted with the new vector/metadata.
func (c *Collection) Upsert(points []Point) error {
	c.writeMu.Lock()
	defer c.writeMu.Unlock()
	c.mu.Lock()
	defer c.mu.Unlock()
	for i := range points {
		if err := c.upsertLocked(&points[i]); err != nil {
			return fmt.Errorf("point %q: %w", points[i].ID, err)
		}
	}
	return nil
}

func (c *Collection) upsertLocked(p *Point) error {
	if p.ID == "" {
		return fmt.Errorf("id required")
	}
	// Validate metadata is indexable before mutating anything.
	for k, v := range p.Metadata {
		if _, err := valueKey(v); err != nil {
			return fmt.Errorf("metadata field %q: %w", k, err)
		}
	}
	if old, ok := c.extToInt[p.ID]; ok {
		c.removeInternalLocked(old)
	}
	id, err := c.ix.Add(p.Vector)
	if err != nil {
		return err
	}
	c.extToInt[p.ID] = id
	for int(id) >= len(c.intToExt) {
		c.intToExt = append(c.intToExt, "")
		c.meta = append(c.meta, nil)
	}
	c.intToExt[id] = p.ID
	c.meta[id] = p.Metadata
	c.indexMetaLocked(id, p.Metadata)
	return nil
}

func (c *Collection) indexMetaLocked(id uint32, meta map[string]any) {
	for field, v := range meta {
		key, err := valueKey(v)
		if err != nil {
			continue // validated earlier; skip defensively
		}
		byVal := c.eqIndex[field]
		if byVal == nil {
			byVal = map[string]*Bitset{}
			c.eqIndex[field] = byVal
		}
		bs := byVal[key]
		if bs == nil {
			bs = NewBitset(int(id) + 1)
			byVal[key] = bs
		}
		bs.Set(id)
		if f, ok := numValue(v); ok {
			col := c.numIndex[field]
			if col == nil {
				col = &numColumn{present: NewBitset(int(id) + 1)}
				c.numIndex[field] = col
			}
			for int(id) >= len(col.vals) {
				col.vals = append(col.vals, 0)
			}
			col.vals[id] = f
			col.present.Set(id)
		}
	}
}

// removeInternalLocked tombstones an internal id and unindexes it.
func (c *Collection) removeInternalLocked(id uint32) {
	c.ix.Delete(id)
	if int(id) < len(c.meta) {
		for field, v := range c.meta[id] {
			if key, err := valueKey(v); err == nil {
				if bs := c.eqIndex[field][key]; bs != nil {
					bs.Clear(id)
				}
			}
			if col := c.numIndex[field]; col != nil {
				col.present.Clear(id)
			}
		}
		c.meta[id] = nil
		c.intToExt[id] = ""
	}
}

// Delete removes an external id. Returns false if not present.
func (c *Collection) Delete(extID string) bool {
	c.writeMu.Lock()
	defer c.writeMu.Unlock()
	c.mu.Lock()
	defer c.mu.Unlock()
	id, ok := c.extToInt[extID]
	if !ok {
		return false
	}
	c.removeInternalLocked(id)
	delete(c.extToInt, extID)
	return true
}

// Get returns a point by external id.
func (c *Collection) Get(extID string) (Point, bool) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	id, ok := c.extToInt[extID]
	if !ok {
		return Point{}, false
	}
	return Point{ID: extID, Vector: c.ix.Vector(id), Metadata: c.meta[id]}, true
}

// matchBitmap evaluates a filter into an id bitmap.
// Cost: eq/in clauses are O(matching) bitmap unions from the inverted
// index; range clauses scan the numeric column once, O(N).
func (c *Collection) matchBitmapLocked(f *Filter) (*Bitset, error) {
	var acc *Bitset
	for i := range f.Must {
		cl := &f.Must[i]
		if err := cl.validate(); err != nil {
			return nil, err
		}
		var cur *Bitset
		switch {
		case cl.Eq != nil:
			key, err := indexKey(cl.Eq)
			if err != nil {
				return nil, fmt.Errorf("field %q eq: %w", cl.Field, err)
			}
			if bs := c.eqIndex[cl.Field][key]; bs != nil {
				cur = bs.Clone()
			} else {
				cur = NewBitset(c.ix.Len())
			}
		case cl.In != nil:
			cur = NewBitset(c.ix.Len())
			for _, raw := range cl.In {
				key, err := indexKey(raw)
				if err != nil {
					return nil, fmt.Errorf("field %q in: %w", cl.Field, err)
				}
				if bs := c.eqIndex[cl.Field][key]; bs != nil {
					cur.Or(bs)
				}
			}
		default: // range
			cur = NewBitset(c.ix.Len())
			col := c.numIndex[cl.Field]
			if col != nil {
				for wi, w := range col.present.words {
					for w != 0 {
						id := uint32(wi<<6) + uint32(bits.TrailingZeros64(w))
						if int(id) < len(col.vals) && cl.matchRange(col.vals[id]) {
							cur.Set(id)
						}
						w &= w - 1
					}
				}
			}
		}
		if acc == nil {
			acc = cur
		} else {
			acc.And(cur)
		}
	}
	return acc, nil
}

// SearchParams is a collection-level query.
type SearchParams struct {
	Vector   []float32 `json:"vector"`
	K        int       `json:"k"`
	Ef       int       `json:"ef,omitempty"`
	Filter   *Filter   `json:"filter,omitempty"`
	Strategy Strategy  `json:"strategy,omitempty"`
}

// Search runs a filtered k-NN query.
func (c *Collection) Search(p SearchParams) (*SearchResponse, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()

	plan := SearchPlan{
		Query:    p.Vector,
		K:        p.K,
		Ef:       p.Ef,
		Strategy: p.Strategy,
		Live:     len(c.extToInt),
	}
	if p.Filter != nil && len(p.Filter.Must) > 0 {
		m, err := c.matchBitmapLocked(p.Filter)
		if err != nil {
			return nil, err
		}
		plan.Match = m
		plan.MatchCount = m.Count()
	}
	pr, err := ExecuteFiltered(c.ix, &plan)
	if err != nil {
		return nil, err
	}
	resp := &SearchResponse{
		Hits:       make([]SearchHit, 0, len(pr.Results)),
		Strategy:   pr.Used,
		MatchCount: plan.MatchCount,
		Attempts:   pr.Attempts,
	}
	for _, r := range pr.Results {
		resp.Hits = append(resp.Hits, SearchHit{
			ID:       c.intToExt[r.ID],
			Distance: r.Dist,
			Metadata: c.meta[r.ID],
		})
	}
	return resp, nil
}

// CompactThreshold is the tombstone fraction above which Compact is
// worthwhile (the HTTP layer reports it; compaction itself is manual).
const CompactThreshold = 0.2

// Compact rebuilds the index without tombstones. Writers are blocked
// for the duration (writeMu); readers keep querying the old graph and
// the rebuilt one is swapped in atomically at the end.
func (c *Collection) Compact() error {
	c.writeMu.Lock()
	defer c.writeMu.Unlock()

	// Snapshot live points. Safe: writers are excluded by writeMu.
	c.mu.RLock()
	live := make([]Point, 0, len(c.extToInt))
	for ext, id := range c.extToInt {
		live = append(live, Point{ID: ext, Vector: c.ix.Vector(id), Metadata: c.meta[id]})
	}
	cfg := c.cfg
	c.mu.RUnlock()

	nc, err := NewCollection(cfg)
	if err != nil {
		return err
	}
	// Parallel graph rebuild: hnsw.Add is concurrency-safe and runs
	// outside nc.mu; only the id/metadata bookkeeping is locked.
	nWorkers := runtime.GOMAXPROCS(0)
	errCh := make(chan error, nWorkers)
	var wg sync.WaitGroup
	for w := 0; w < nWorkers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := w; i < len(live); i += nWorkers {
				p := &live[i]
				id, err := nc.ix.Add(p.Vector)
				if err != nil {
					select {
					case errCh <- err:
					default:
					}
					return
				}
				nc.mu.Lock()
				nc.extToInt[p.ID] = id
				for int(id) >= len(nc.intToExt) {
					nc.intToExt = append(nc.intToExt, "")
					nc.meta = append(nc.meta, nil)
				}
				nc.intToExt[id] = p.ID
				nc.meta[id] = p.Metadata
				nc.indexMetaLocked(id, p.Metadata)
				nc.mu.Unlock()
			}
		}(w)
	}
	wg.Wait()
	select {
	case err := <-errCh:
		return err
	default:
	}

	c.mu.Lock()
	c.ix = nc.ix
	c.extToInt = nc.extToInt
	c.intToExt = nc.intToExt
	c.meta = nc.meta
	c.eqIndex = nc.eqIndex
	c.numIndex = nc.numIndex
	c.mu.Unlock()
	return nil
}

// MarshalJSONConfig round-trips config for snapshots.
func (c *CollectionConfig) MarshalJSONConfig() ([]byte, error) {
	return json.Marshal(c)
}
