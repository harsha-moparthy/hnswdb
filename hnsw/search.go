package hnsw

// visited tracks seen ids per search using an epoch array, so the
// buffer can be pooled and reused without clearing.
type visited struct {
	epoch uint32
	marks []uint32
}

func (v *visited) reset(n int) {
	if len(v.marks) < n {
		nm := make([]uint32, n+n/2)
		copy(nm, v.marks)
		v.marks = nm
	}
	v.epoch++
	if v.epoch == 0 { // wrapped: clear and restart
		for i := range v.marks {
			v.marks[i] = 0
		}
		v.epoch = 1
	}
}

func (v *visited) tryVisit(id uint32) bool {
	if int(id) >= len(v.marks) {
		nm := make([]uint32, int(id)+1+len(v.marks)/2)
		copy(nm, v.marks)
		v.marks = nm
	}
	if v.marks[id] == v.epoch {
		return false
	}
	v.marks[id] = v.epoch
	return true
}

// searcher bundles per-operation state: a storage snapshot, a pooled
// visited set, and a scratch buffer for neighbor copies.
type searcher struct {
	ix      *Index
	snap    *snapshot
	vis     *visited
	scratch []uint32
}

func (s *searcher) release() {
	if s.vis != nil {
		s.ix.visitedPool.Put(s.vis)
		s.vis = nil
	}
}

// vec returns the stored vector without copying. Refreshes the
// snapshot if id was added after this searcher started (possible when
// a concurrent insert links a newer node into a list we read).
func (s *searcher) vec(id uint32) []float32 {
	if int(id) >= s.snap.count {
		s.snap = s.ix.snap.Load()
	}
	d := s.ix.cfg.Dim
	i := int(id)
	return s.snap.vecChunks[i>>chunkBits][(i&chunkMask)*d : (i&chunkMask+1)*d]
}

func (s *searcher) node(id uint32) *node {
	if int(id) >= s.snap.count {
		s.snap = s.ix.snap.Load()
	}
	i := int(id)
	return &s.snap.nodChunks[i>>chunkBits][i&chunkMask]
}

// copyNeighbors snapshots a node's neighbor list at the given layer
// into the scratch buffer under the node's read lock.
func (s *searcher) copyNeighbors(id uint32, layer int) []uint32 {
	n := s.node(id)
	n.mu.RLock()
	if layer >= len(n.neighbors) {
		n.mu.RUnlock()
		return nil
	}
	s.scratch = append(s.scratch[:0], n.neighbors[layer]...)
	n.mu.RUnlock()
	return s.scratch
}

// greedyClosest walks layer lc greedily from ep to a local minimum.
func (s *searcher) greedyClosest(q []float32, ep candidate, lc int) candidate {
	for {
		improved := false
		for _, nb := range s.copyNeighbors(ep.id, lc) {
			if d := s.ix.dist(q, s.vec(nb)); d < ep.dist {
				ep = candidate{id: nb, dist: d}
				improved = true
			}
		}
		if !improved {
			return ep
		}
	}
}

// searchLayer runs beam search on one layer. Entry points are always
// traversed; the filter and tombstones gate membership in the result
// set only, never traversal. Returns a max-heap of at most ef results.
func (s *searcher) searchLayer(q []float32, eps []candidate, ef, layer int, filter func(uint32) bool, maxVisit int, includeDeleted bool) maxHeap {
	if s.vis == nil {
		s.vis = s.ix.visitedPool.Get().(*visited)
	}
	s.vis.reset(s.snap.count)

	var cands minHeap
	var res maxHeap
	visitCount := 0

	admit := func(id uint32) bool {
		if !includeDeleted && s.ix.IsDeleted(id) {
			return false
		}
		return filter == nil || filter(id)
	}

	for _, ep := range eps {
		if !s.vis.tryVisit(ep.id) {
			continue
		}
		cands.push(ep)
		if admit(ep.id) {
			res.push(ep)
		}
		visitCount++
	}

	// neighbor ids are copied out of scratch into a local buffer per
	// pop, because vec() refreshing plus recursion into copyNeighbors
	// would clobber scratch.
	var nbuf []uint32
	for len(cands) > 0 {
		c := cands.pop()
		if len(res) >= ef && c.dist > res[0].dist {
			break
		}
		if maxVisit > 0 && visitCount >= maxVisit {
			break
		}
		nbuf = append(nbuf[:0], s.copyNeighbors(c.id, layer)...)
		for _, nb := range nbuf {
			if !s.vis.tryVisit(nb) {
				continue
			}
			visitCount++
			d := s.ix.dist(q, s.vec(nb))
			if len(res) < ef || d < res[0].dist {
				cands.push(candidate{id: nb, dist: d})
				if admit(nb) {
					res.push(candidate{id: nb, dist: d})
					if len(res) > ef {
						res.pop()
					}
				}
			}
		}
	}
	return res
}

// selectHeuristic implements Algorithm 4 (neighbor selection with
// pruning): a candidate is kept only if it is closer to q than to any
// already-kept neighbor, which preserves graph navigability by keeping
// edges spread across directions rather than clustered.
func (ix *Index) selectHeuristic(s *searcher, q []float32, w maxHeap, m int) []candidate {
	// Sort candidates ascending by distance (pop max-heap backwards).
	sorted := make([]candidate, len(w))
	for i := len(w) - 1; i >= 0; i-- {
		sorted[i] = w.pop()
	}
	selected := make([]candidate, 0, m)
	for _, c := range sorted {
		if len(selected) >= m {
			break
		}
		keep := true
		cv := s.vec(c.id)
		for _, sel := range selected {
			if ix.dist(cv, s.vec(sel.id)) < c.dist {
				keep = false
				break
			}
		}
		if keep {
			selected = append(selected, c)
		}
	}
	return selected
}

// connect links the new node id to selected neighbors at the given
// layer (bidirectionally), pruning any list that overflows its cap.
func (ix *Index) connect(s *searcher, id uint32, selected []candidate, layer int) {
	mmax := ix.cfg.M
	if layer == 0 {
		mmax = ix.mmax0
	}

	n := s.node(id)
	n.mu.Lock()
	ids := make([]uint32, len(selected))
	for i, c := range selected {
		ids[i] = c.id
	}
	n.neighbors[layer] = append(n.neighbors[layer][:0], ids...)
	n.mu.Unlock()

	for _, c := range selected {
		ix.linkBack(s, c.id, id, layer, mmax)
	}
}

// linkBack adds `from` to node `to`'s neighbor list at layer, pruning
// with the selection heuristic if the list overflows.
func (ix *Index) linkBack(s *searcher, to, from uint32, layer, mmax int) {
	n := s.node(to)
	n.mu.Lock()
	defer n.mu.Unlock()
	if layer >= len(n.neighbors) {
		return // concurrent construction race; drop the back-link
	}
	list := n.neighbors[layer]
	for _, ex := range list {
		if ex == from {
			return
		}
	}
	if len(list) < mmax {
		n.neighbors[layer] = append(list, from)
		return
	}
	// Overflow: re-select the best mmax among current + new.
	tv := s.vec(to)
	var w maxHeap
	w.push(candidate{id: from, dist: ix.dist(tv, s.vec(from))})
	for _, ex := range list {
		w.push(candidate{id: ex, dist: ix.dist(tv, s.vec(ex))})
	}
	selected := ix.selectHeuristic(s, tv, w, mmax)
	nl := n.neighbors[layer][:0]
	for _, c := range selected {
		nl = append(nl, c.id)
	}
	n.neighbors[layer] = nl
}
