package hnsw

import (
	"math/rand"
	"sync"
	"testing"
)

func randVecs(rng *rand.Rand, n, dim int) [][]float32 {
	vs := make([][]float32, n)
	for i := range vs {
		v := make([]float32, dim)
		for j := range v {
			v[j] = rng.Float32()
		}
		vs[i] = v
	}
	return vs
}

func buildIndex(t *testing.T, vecs [][]float32, cfg Config) *Index {
	t.Helper()
	ix, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range vecs {
		id, err := ix.Add(v)
		if err != nil {
			t.Fatal(err)
		}
		if id != uint32(i) {
			t.Fatalf("id %d, want %d", id, i)
		}
	}
	return ix
}

func recallAt(t *testing.T, ix *Index, queries [][]float32, k, ef int, filter func(uint32) bool) float64 {
	t.Helper()
	hits, total := 0, 0
	for _, q := range queries {
		exact, err := ix.BruteSearch(q, k, filter)
		if err != nil {
			t.Fatal(err)
		}
		approx, err := ix.Search(q, k, SearchOptions{Ef: ef, Filter: filter})
		if err != nil {
			t.Fatal(err)
		}
		want := map[uint32]bool{}
		for _, r := range exact {
			want[r.ID] = true
		}
		for _, r := range approx {
			if want[r.ID] {
				hits++
			}
		}
		total += len(exact)
	}
	if total == 0 {
		t.Fatal("no ground-truth results")
	}
	return float64(hits) / float64(total)
}

func TestRecallUnfiltered(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	vecs := randVecs(rng, 5000, 32)
	ix := buildIndex(t, vecs, Config{Dim: 32, M: 16, EfConstruction: 200, Seed: 42})
	queries := randVecs(rng, 100, 32)
	if r := recallAt(t, ix, queries, 10, 100, nil); r < 0.95 {
		t.Fatalf("recall@10 = %.3f, want >= 0.95", r)
	}
}

func TestRecallCosine(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	vecs := randVecs(rng, 3000, 24)
	ix := buildIndex(t, vecs, Config{Dim: 24, Metric: Cosine, M: 16, EfConstruction: 200, Seed: 42})
	queries := randVecs(rng, 50, 24)
	if r := recallAt(t, ix, queries, 10, 100, nil); r < 0.95 {
		t.Fatalf("cosine recall@10 = %.3f, want >= 0.95", r)
	}
}

func TestSearchResultsSorted(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	vecs := randVecs(rng, 1000, 16)
	ix := buildIndex(t, vecs, Config{Dim: 16, Seed: 42})
	res, err := ix.Search(vecs[0], 20, SearchOptions{Ef: 50})
	if err != nil {
		t.Fatal(err)
	}
	if len(res) != 20 {
		t.Fatalf("got %d results, want 20", len(res))
	}
	for i := 1; i < len(res); i++ {
		if res[i].Dist < res[i-1].Dist {
			t.Fatalf("results not sorted at %d: %v > %v", i, res[i-1].Dist, res[i].Dist)
		}
	}
	if res[0].ID != 0 || res[0].Dist != 0 {
		t.Fatalf("self should be nearest: got id=%d dist=%f", res[0].ID, res[0].Dist)
	}
}

func TestFilteredSearchOnlyMatches(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	vecs := randVecs(rng, 4000, 16)
	ix := buildIndex(t, vecs, Config{Dim: 16, Seed: 42})
	filter := func(id uint32) bool { return id%10 == 3 }
	for qi := 0; qi < 20; qi++ {
		q := randVecs(rng, 1, 16)[0]
		res, err := ix.Search(q, 10, SearchOptions{Ef: 200, Filter: filter})
		if err != nil {
			t.Fatal(err)
		}
		for _, r := range res {
			if !filter(r.ID) {
				t.Fatalf("result %d violates filter", r.ID)
			}
		}
	}
	if r := recallAt(t, ix, randVecs(rng, 50, 16), 10, 200, filter); r < 0.90 {
		t.Fatalf("filtered recall@10 = %.3f, want >= 0.90", r)
	}
}

func TestDeleteExcludesFromResults(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	vecs := randVecs(rng, 2000, 16)
	ix := buildIndex(t, vecs, Config{Dim: 16, Seed: 42})

	res, _ := ix.Search(vecs[7], 1, SearchOptions{Ef: 50})
	if res[0].ID != 7 {
		t.Fatalf("expected id 7 nearest to itself")
	}
	if !ix.Delete(7) {
		t.Fatal("delete returned false")
	}
	if ix.Delete(7) {
		t.Fatal("double delete returned true")
	}
	if ix.DeletedCount() != 1 {
		t.Fatalf("DeletedCount = %d", ix.DeletedCount())
	}
	res, _ = ix.Search(vecs[7], 10, SearchOptions{Ef: 50})
	for _, r := range res {
		if r.ID == 7 {
			t.Fatal("deleted id returned from Search")
		}
	}
	exact, _ := ix.BruteSearch(vecs[7], 10, nil)
	for _, r := range exact {
		if r.ID == 7 {
			t.Fatal("deleted id returned from BruteSearch")
		}
	}
	// Recall should hold after bulk deletions (graph still navigable).
	for i := uint32(0); i < 500; i++ {
		ix.Delete(i * 4)
	}
	if r := recallAt(t, ix, randVecs(rng, 30, 16), 10, 100, nil); r < 0.90 {
		t.Fatalf("post-delete recall@10 = %.3f, want >= 0.90", r)
	}
}

func TestMaxVisitBudget(t *testing.T) {
	rng := rand.New(rand.NewSource(6))
	vecs := randVecs(rng, 2000, 16)
	ix := buildIndex(t, vecs, Config{Dim: 16, Seed: 42})
	// Filter that matches nothing: without a budget this traverses the
	// whole component; with a budget it must return quickly and empty.
	res, err := ix.Search(vecs[0], 10, SearchOptions{
		Ef: 50, Filter: func(uint32) bool { return false }, MaxVisit: 100,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(res) != 0 {
		t.Fatalf("expected no results, got %d", len(res))
	}
}

func TestDimMismatch(t *testing.T) {
	ix, _ := New(Config{Dim: 8})
	if _, err := ix.Add(make([]float32, 4)); err == nil {
		t.Fatal("Add accepted wrong dim")
	}
	if _, err := ix.Search(make([]float32, 4), 1, SearchOptions{}); err == nil {
		t.Fatal("Search accepted wrong dim")
	}
}

func TestEmptyIndex(t *testing.T) {
	ix, _ := New(Config{Dim: 8})
	res, err := ix.Search(make([]float32, 8), 5, SearchOptions{})
	if err != nil || res != nil {
		t.Fatalf("empty index: res=%v err=%v", res, err)
	}
}

// TestConcurrentAddSearch exercises parallel inserts, searches, and
// deletes together; run with -race to check synchronization.
func TestConcurrentAddSearch(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	dim := 16
	vecs := randVecs(rng, 3000, dim)
	ix, err := New(Config{Dim: dim, M: 8, EfConstruction: 100, Seed: 42})
	if err != nil {
		t.Fatal(err)
	}
	// Seed a few nodes so searches have something to traverse.
	for i := 0; i < 100; i++ {
		ix.Add(vecs[i])
	}
	var wg sync.WaitGroup
	for w := 0; w < 4; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := 100 + w; i < len(vecs); i += 4 {
				if _, err := ix.Add(vecs[i]); err != nil {
					t.Error(err)
					return
				}
			}
		}(w)
	}
	for w := 0; w < 4; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			q := make([]float32, dim)
			r := rand.New(rand.NewSource(int64(100 + w)))
			for i := 0; i < 300; i++ {
				for j := range q {
					q[j] = r.Float32()
				}
				if _, err := ix.Search(q, 10, SearchOptions{Ef: 40}); err != nil {
					t.Error(err)
					return
				}
				if i%10 == 0 {
					ix.Delete(uint32(r.Intn(100)))
				}
			}
		}(w)
	}
	wg.Wait()
	if ix.Len() != len(vecs) {
		t.Fatalf("Len = %d, want %d", ix.Len(), len(vecs))
	}
	// Sanity: post-build recall on the fully built index.
	if r := recallAt(t, ix, randVecs(rng, 30, dim), 10, 100, nil); r < 0.90 {
		t.Fatalf("recall after concurrent build = %.3f", r)
	}
}

func TestVectorRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(8))
	vecs := randVecs(rng, 50, 12)
	ix := buildIndex(t, vecs, Config{Dim: 12, Seed: 42})
	for i, v := range vecs {
		got := ix.Vector(uint32(i))
		for j := range v {
			if got[j] != v[j] {
				t.Fatalf("vector %d mismatch at %d", i, j)
			}
		}
	}
	if ix.Vector(9999) != nil {
		t.Fatal("out-of-range Vector should be nil")
	}
}
