package db

import (
	"encoding/json"
	"math/rand"
	"path/filepath"
	"testing"

	"github.com/harsha-moparthy/hnswdb/hnsw"
)

func testCollection(t *testing.T, n, dim int) (*Collection, [][]float32) {
	t.Helper()
	c, err := NewCollection(CollectionConfig{Name: "t", Dim: dim, M: 8, EfConstruction: 100})
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(1))
	vecs := make([][]float32, n)
	pts := make([]Point, n)
	for i := range pts {
		v := make([]float32, dim)
		for j := range v {
			v[j] = rng.Float32()
		}
		vecs[i] = v
		pts[i] = Point{
			ID:     idFor(i),
			Vector: v,
			Metadata: map[string]any{
				"bucket": float64(i % 10),
				"tenant": map[bool]string{true: "acme", false: "globex"}[i%2 == 0],
			},
		}
	}
	if err := c.Upsert(pts); err != nil {
		t.Fatal(err)
	}
	return c, vecs
}

func idFor(i int) string { return "p" + string(rune('a'+i/1000)) + "-" + json.Number(itoa(i)).String() }

func itoa(i int) string {
	b, _ := json.Marshal(i)
	return string(b)
}

func mustFilter(t *testing.T, s string) *Filter {
	t.Helper()
	var f Filter
	if err := json.Unmarshal([]byte(s), &f); err != nil {
		t.Fatal(err)
	}
	return &f
}

func TestUpsertSearchBasic(t *testing.T) {
	c, vecs := testCollection(t, 500, 8)
	resp, err := c.Search(SearchParams{Vector: vecs[42], K: 5})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Hits) != 5 {
		t.Fatalf("got %d hits", len(resp.Hits))
	}
	if resp.Hits[0].ID != idFor(42) || resp.Hits[0].Distance != 0 {
		t.Fatalf("nearest should be self: %+v", resp.Hits[0])
	}
}

func TestFilterEqAndRange(t *testing.T) {
	c, vecs := testCollection(t, 1000, 8)
	f := mustFilter(t, `{"must":[{"field":"tenant","eq":"acme"},{"field":"bucket","gte":2,"lt":5}]}`)
	resp, err := c.Search(SearchParams{Vector: vecs[0], K: 10, Filter: f})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Hits) == 0 {
		t.Fatal("no hits")
	}
	for _, h := range resp.Hits {
		md := h.Metadata
		if md["tenant"] != "acme" {
			t.Fatalf("tenant filter violated: %v", md)
		}
		b := md["bucket"].(float64)
		if b < 2 || b >= 5 {
			t.Fatalf("range filter violated: %v", b)
		}
	}
	// acme = even ids, bucket in {2,4} for even ids -> i%10 in {2,4}.
	want := 0
	for i := 0; i < 1000; i++ {
		if i%2 == 0 && i%10 >= 2 && i%10 < 5 {
			want++
		}
	}
	if resp.MatchCount != want {
		t.Fatalf("MatchCount = %d, want %d", resp.MatchCount, want)
	}
}

func TestFilterIn(t *testing.T) {
	c, vecs := testCollection(t, 300, 8)
	f := mustFilter(t, `{"must":[{"field":"bucket","in":[1,3]}]}`)
	resp, err := c.Search(SearchParams{Vector: vecs[1], K: 10, Filter: f})
	if err != nil {
		t.Fatal(err)
	}
	for _, h := range resp.Hits {
		b := h.Metadata["bucket"].(float64)
		if b != 1 && b != 3 {
			t.Fatalf("in filter violated: %v", b)
		}
	}
}

func TestStrategiesAgree(t *testing.T) {
	c, vecs := testCollection(t, 2000, 8)
	f := mustFilter(t, `{"must":[{"field":"tenant","eq":"acme"}]}`)
	for _, strat := range []Strategy{BruteForce, FilteredTraversal, PostFilter} {
		resp, err := c.Search(SearchParams{Vector: vecs[10], K: 5, Ef: 200, Filter: f, Strategy: strat})
		if err != nil {
			t.Fatalf("%s: %v", strat, err)
		}
		if len(resp.Hits) != 5 {
			t.Fatalf("%s: got %d hits", strat, len(resp.Hits))
		}
		if resp.Hits[0].ID != idFor(10) {
			t.Fatalf("%s: nearest not self (%s)", strat, resp.Hits[0].ID)
		}
		for _, h := range resp.Hits {
			if h.Metadata["tenant"] != "acme" {
				t.Fatalf("%s: filter violated", strat)
			}
		}
	}
}

func TestAutoStrategySwitches(t *testing.T) {
	c, vecs := testCollection(t, 1000, 8)
	// Selective filter (bucket eq -> ~10%) with tiny match count -> brute.
	f := mustFilter(t, `{"must":[{"field":"bucket","eq":7}]}`)
	resp, err := c.Search(SearchParams{Vector: vecs[7], K: 3, Filter: f})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Strategy != BruteForce {
		t.Fatalf("expected brute_force for 100-match filter, got %s", resp.Strategy)
	}
	// No filter -> plain search via post_filter path.
	resp, err = c.Search(SearchParams{Vector: vecs[7], K: 3})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Strategy != PostFilter {
		t.Fatalf("expected post_filter unfiltered, got %s", resp.Strategy)
	}
}

func TestDeleteUpsertCompact(t *testing.T) {
	c, vecs := testCollection(t, 400, 8)
	if !c.Delete(idFor(42)) {
		t.Fatal("delete failed")
	}
	if c.Delete(idFor(42)) {
		t.Fatal("double delete succeeded")
	}
	resp, _ := c.Search(SearchParams{Vector: vecs[42], K: 5})
	for _, h := range resp.Hits {
		if h.ID == idFor(42) {
			t.Fatal("deleted point returned")
		}
	}
	// Re-upsert with new metadata replaces cleanly.
	if err := c.Upsert([]Point{{ID: idFor(7), Vector: vecs[7], Metadata: map[string]any{"tenant": "initech"}}}); err != nil {
		t.Fatal(err)
	}
	st := c.Stats()
	if st.Points != 399 { // 400 - 1 deleted; re-upsert of id 7 is a replace
		t.Fatalf("Points = %d, want 399", st.Points)
	}
	if st.Tombstones != 2 { // deleted 42 + replaced 7
		t.Fatalf("Tombstones = %d, want 2", st.Tombstones)
	}

	if err := c.Compact(); err != nil {
		t.Fatal(err)
	}
	st = c.Stats()
	if st.Tombstones != 0 || st.IndexSize != 399 || st.Points != 399 {
		t.Fatalf("post-compact stats: %+v", st)
	}
	// Search still correct after compact; new metadata visible.
	resp, _ = c.Search(SearchParams{Vector: vecs[7], K: 1})
	if resp.Hits[0].ID != idFor(7) || resp.Hits[0].Metadata["tenant"] != "initech" {
		t.Fatalf("post-compact hit: %+v", resp.Hits[0])
	}
	f := mustFilter(t, `{"must":[{"field":"tenant","eq":"initech"}]}`)
	resp, _ = c.Search(SearchParams{Vector: vecs[7], K: 1, Filter: f})
	if len(resp.Hits) != 1 || resp.Hits[0].ID != idFor(7) {
		t.Fatal("filter index not rebuilt after compact")
	}
}

func TestSnapshotRoundTrip(t *testing.T) {
	c, vecs := testCollection(t, 300, 8)
	c.Delete(idFor(5))
	path := filepath.Join(t.TempDir(), "c.snap")
	if err := c.Save(path); err != nil {
		t.Fatal(err)
	}
	c2, err := LoadCollection(path)
	if err != nil {
		t.Fatal(err)
	}
	if c2.Stats() != c.Stats() {
		t.Fatalf("stats mismatch: %+v vs %+v", c2.Stats(), c.Stats())
	}
	r1, _ := c.Search(SearchParams{Vector: vecs[9], K: 5, Strategy: BruteForce})
	r2, _ := c2.Search(SearchParams{Vector: vecs[9], K: 5, Strategy: BruteForce})
	for i := range r1.Hits {
		if r1.Hits[i].ID != r2.Hits[i].ID {
			t.Fatalf("hit %d mismatch: %s vs %s", i, r1.Hits[i].ID, r2.Hits[i].ID)
		}
	}
	f := mustFilter(t, `{"must":[{"field":"tenant","eq":"acme"}]}`)
	fr, err := c2.Search(SearchParams{Vector: vecs[9], K: 5, Filter: f})
	if err != nil || len(fr.Hits) == 0 {
		t.Fatalf("filtered search after load: %v, %d hits", err, len(fr.Hits))
	}
	if _, ok := c2.Get(idFor(5)); ok {
		t.Fatal("deleted point present after load")
	}
}

func TestFilterValidation(t *testing.T) {
	c, vecs := testCollection(t, 50, 8)
	bad := mustFilter(t, `{"must":[{"field":"x"}]}`)
	if _, err := c.Search(SearchParams{Vector: vecs[0], K: 1, Filter: bad}); err == nil {
		t.Fatal("clause without predicate accepted")
	}
	if err := c.Upsert([]Point{{ID: "bad", Vector: vecs[0], Metadata: map[string]any{"x": []int{1}}}}); err == nil {
		t.Fatal("unindexable metadata accepted")
	}
}

func TestEmptyFilterResult(t *testing.T) {
	c, vecs := testCollection(t, 50, 8)
	f := mustFilter(t, `{"must":[{"field":"tenant","eq":"nonexistent"}]}`)
	resp, err := c.Search(SearchParams{Vector: vecs[0], K: 5, Filter: f})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Hits) != 0 || resp.MatchCount != 0 {
		t.Fatalf("expected empty: %+v", resp)
	}
}

func TestExecuteFilteredDirect(t *testing.T) {
	// Exercise the plan layer against a raw index + bitset, as the
	// benchmark harness does.
	ix, _ := hnsw.New(hnsw.Config{Dim: 4, M: 8, EfConstruction: 50, Seed: 1})
	rng := rand.New(rand.NewSource(2))
	n := 3000
	for i := 0; i < n; i++ {
		v := make([]float32, 4)
		for j := range v {
			v[j] = rng.Float32()
		}
		ix.Add(v)
	}
	match := NewBitset(n)
	for i := 0; i < n; i += 3 {
		match.Set(uint32(i))
	}
	q := []float32{0.5, 0.5, 0.5, 0.5}
	exact, _ := ix.BruteSearch(q, 10, match.Contains)
	for _, strat := range []Strategy{Auto, BruteForce, FilteredTraversal, PostFilter} {
		pr, err := ExecuteFiltered(ix, &SearchPlan{
			Query: q, K: 10, Ef: 150, Strategy: strat,
			Match: match, MatchCount: match.Count(), Live: n,
		})
		if err != nil {
			t.Fatalf("%s: %v", strat, err)
		}
		if len(pr.Results) != 10 {
			t.Fatalf("%s: %d results", strat, len(pr.Results))
		}
		hits := 0
		want := map[uint32]bool{}
		for _, r := range exact {
			want[r.ID] = true
		}
		for _, r := range pr.Results {
			if !match.Contains(r.ID) {
				t.Fatalf("%s: unfiltered id %d", strat, r.ID)
			}
			if want[r.ID] {
				hits++
			}
		}
		if hits < 8 {
			t.Fatalf("%s: recall %d/10 too low", strat, hits)
		}
	}
}
