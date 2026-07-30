package hnsw

// candidate pairs an internal node id with its distance to the query.
type candidate struct {
	id   uint32
	dist float32
}

// minHeap orders candidates by ascending distance (closest on top).
// Hand-rolled instead of container/heap to avoid interface boxing on
// the search hot path.
type minHeap []candidate

func (h *minHeap) push(c candidate) {
	*h = append(*h, c)
	s := *h
	i := len(s) - 1
	for i > 0 {
		p := (i - 1) / 2
		if s[p].dist <= s[i].dist {
			break
		}
		s[p], s[i] = s[i], s[p]
		i = p
	}
}

func (h *minHeap) pop() candidate {
	s := *h
	top := s[0]
	n := len(s) - 1
	s[0] = s[n]
	*h = s[:n]
	siftDownMin(s[:n], 0)
	return top
}

func siftDownMin(s []candidate, i int) {
	n := len(s)
	for {
		l, r := 2*i+1, 2*i+2
		m := i
		if l < n && s[l].dist < s[m].dist {
			m = l
		}
		if r < n && s[r].dist < s[m].dist {
			m = r
		}
		if m == i {
			return
		}
		s[i], s[m] = s[m], s[i]
		i = m
	}
}

// maxHeap orders candidates by descending distance (farthest on top),
// used as the bounded result set during beam search.
type maxHeap []candidate

func (h *maxHeap) push(c candidate) {
	*h = append(*h, c)
	s := *h
	i := len(s) - 1
	for i > 0 {
		p := (i - 1) / 2
		if s[p].dist >= s[i].dist {
			break
		}
		s[p], s[i] = s[i], s[p]
		i = p
	}
}

func (h *maxHeap) pop() candidate {
	s := *h
	top := s[0]
	n := len(s) - 1
	s[0] = s[n]
	*h = s[:n]
	siftDownMax(s[:n], 0)
	return top
}

func siftDownMax(s []candidate, i int) {
	n := len(s)
	for {
		l, r := 2*i+1, 2*i+2
		m := i
		if l < n && s[l].dist > s[m].dist {
			m = l
		}
		if r < n && s[r].dist > s[m].dist {
			m = r
		}
		if m == i {
			return
		}
		s[i], s[m] = s[m], s[i]
		i = m
	}
}
