// Command bench produces the three result sets for hnswdb:
//
//	bench recall  — recall@k vs latency across (M, efConstruction, efSearch)
//	bench filter  — filtered-search strategies across selectivities
//	bench delete  — tombstone deletion impact and rebuild behavior
//
// Datasets: SIFT1M .fvecs/.ivecs files, or synthetic uniform vectors.
package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"log"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/harsha-moparthy/hnswdb/db"
	"github.com/harsha-moparthy/hnswdb/hnsw"
	"github.com/harsha-moparthy/hnswdb/internal/vecio"
)

func main() {
	log.SetFlags(log.Ltime)
	if len(os.Args) < 2 {
		usage()
	}
	switch os.Args[1] {
	case "recall":
		cmdRecall(os.Args[2:])
	case "filter":
		cmdFilter(os.Args[2:])
	case "delete":
		cmdDelete(os.Args[2:])
	default:
		usage()
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: bench <recall|filter|delete> [flags]")
	os.Exit(2)
}

// ---------- shared helpers ----------

type dataset struct {
	name    string
	base    [][]float32
	queries [][]float32
	gt      [][]int32 // may be nil
}

func loadDataset(base, query, gt string, n, nq, synthDim int) dataset {
	if base == "" {
		if synthDim <= 0 {
			log.Fatal("need -base or -synth-dim")
		}
		log.Printf("generating synthetic dataset: n=%d dim=%d", n, synthDim)
		rng := rand.New(rand.NewSource(7))
		mk := func(cnt int) [][]float32 {
			vs := make([][]float32, cnt)
			for i := range vs {
				v := make([]float32, synthDim)
				for j := range v {
					v[j] = rng.Float32()
				}
				vs[i] = v
			}
			return vs
		}
		return dataset{name: fmt.Sprintf("synth%dd", synthDim), base: mk(n), queries: mk(nq)}
	}
	log.Printf("loading base vectors from %s", base)
	bv, err := vecio.ReadFvecs(base, n)
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("loading queries from %s", query)
	qv, err := vecio.ReadFvecs(query, nq)
	if err != nil {
		log.Fatal(err)
	}
	d := dataset{name: strings.TrimSuffix(filepath.Base(base), "_base.fvecs"), base: bv, queries: qv}
	if gt != "" {
		g, err := vecio.ReadIvecs(gt, nq)
		if err != nil {
			log.Fatal(err)
		}
		d.gt = g
	}
	return d
}

// buildOrLoad builds an index in parallel, caching the result (and the
// internal-id -> dataset-index mapping) on disk keyed by
// dataset/size/parameters.
//
// The mapping matters: parallel construction assigns internal ids in
// arrival order, not dataset order, so results must be translated
// before comparison against a dataset's ground-truth file.
func buildOrLoad(cacheDir string, ds dataset, m, efc int) (*hnsw.Index, []uint32, float64) {
	key := fmt.Sprintf("%s-n%d-m%d-efc%d", ds.name, len(ds.base), m, efc)
	idxPath := filepath.Join(cacheDir, key+".idx")
	mapPath := filepath.Join(cacheDir, key+".map")
	if f, err := os.Open(idxPath); err == nil {
		ix, err := hnsw.ReadIndex(f)
		f.Close()
		if err == nil && ix.Len() == len(ds.base) {
			if mapping := readMapping(mapPath, ix.Len()); mapping != nil {
				log.Printf("loaded cached index %s", key)
				return ix, mapping, 0
			}
		}
		log.Printf("cache %s unusable, rebuilding", key)
	}
	ix, mapping, secs := buildIndex(ds.base, m, efc)
	if cacheDir != "" {
		os.MkdirAll(cacheDir, 0o755)
		if f, err := os.CreateTemp(cacheDir, ".idx-*"); err == nil {
			if _, err := ix.WriteTo(f); err == nil && f.Close() == nil {
				os.Rename(f.Name(), idxPath)
				writeMapping(mapPath, mapping)
			} else {
				f.Close()
				os.Remove(f.Name())
			}
		}
	}
	return ix, mapping, secs
}

func readMapping(path string, n int) []uint32 {
	b, err := os.ReadFile(path)
	if err != nil || len(b) != 4*n {
		return nil
	}
	m := make([]uint32, n)
	for i := range m {
		m[i] = uint32(b[i*4]) | uint32(b[i*4+1])<<8 | uint32(b[i*4+2])<<16 | uint32(b[i*4+3])<<24
	}
	return m
}

func writeMapping(path string, m []uint32) {
	b := make([]byte, 4*len(m))
	for i, v := range m {
		b[i*4], b[i*4+1], b[i*4+2], b[i*4+3] = byte(v), byte(v>>8), byte(v>>16), byte(v>>24)
	}
	os.WriteFile(path, b, 0o644)
}

// buildIndex inserts in parallel and returns mapping[internalID] =
// dataset index alongside the index.
func buildIndex(base [][]float32, m, efc int) (*hnsw.Index, []uint32, float64) {
	ix, err := hnsw.New(hnsw.Config{Dim: len(base[0]), M: m, EfConstruction: efc, Seed: 42})
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("building index: n=%d m=%d efc=%d workers=%d", len(base), m, efc, runtime.GOMAXPROCS(0))
	start := time.Now()
	mapping := make([]uint32, len(base))
	var next atomic.Int64
	var wg sync.WaitGroup
	for w := 0; w < runtime.GOMAXPROCS(0); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				i := int(next.Add(1)) - 1
				if i >= len(base) {
					return
				}
				id, err := ix.Add(base[i])
				if err != nil {
					log.Fatal(err)
				}
				mapping[id] = uint32(i)
				if (i+1)%100000 == 0 {
					log.Printf("  inserted %dk", (i+1)/1000)
				}
			}
		}()
	}
	wg.Wait()
	secs := time.Since(start).Seconds()
	log.Printf("build done in %.1fs (%.0f vec/s)", secs, float64(len(base))/secs)
	return ix, mapping, secs
}

// exactGT computes ground truth by parallel brute force (used when the
// dataset ships no GT file, after deletions, or under filters).
func exactGT(ix *hnsw.Index, queries [][]float32, k int, filter func(uint32) bool) [][]uint32 {
	out := make([][]uint32, len(queries))
	var next atomic.Int64
	var wg sync.WaitGroup
	for w := 0; w < runtime.GOMAXPROCS(0); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				i := int(next.Add(1)) - 1
				if i >= len(queries) {
					return
				}
				res, err := ix.BruteSearch(queries[i], k, filter)
				if err != nil {
					log.Fatal(err)
				}
				ids := make([]uint32, len(res))
				for j, r := range res {
					ids[j] = r.ID
				}
				out[i] = ids
			}
		}()
	}
	wg.Wait()
	return out
}

func recallOf(approx []hnsw.Result, exact []uint32) (hit, total int) {
	want := make(map[uint32]bool, len(exact))
	for _, id := range exact {
		want[id] = true
	}
	for _, r := range approx {
		if want[r.ID] {
			hit++
		}
	}
	return hit, len(exact)
}

type latencies []float64 // microseconds

func (l latencies) percentile(p float64) float64 {
	if len(l) == 0 {
		return 0
	}
	s := append(latencies{}, l...)
	sort.Float64s(s)
	i := int(p * float64(len(s)-1))
	return s[i]
}

func writeCSV(path string, header []string, rows [][]string) {
	os.MkdirAll(filepath.Dir(path), 0o755)
	f, err := os.Create(path)
	if err != nil {
		log.Fatal(err)
	}
	w := csv.NewWriter(f)
	w.Write(header)
	w.WriteAll(rows)
	w.Flush()
	if err := w.Error(); err != nil {
		log.Fatal(err)
	}
	f.Close()
	log.Printf("wrote %s (%d rows)", path, len(rows))
}

func f2s(f float64, prec int) string { return strconv.FormatFloat(f, 'f', prec, 64) }

// ---------- bench recall ----------

func cmdRecall(args []string) {
	fs := flag.NewFlagSet("recall", flag.ExitOnError)
	base := fs.String("base", "", "base .fvecs")
	query := fs.String("query", "", "query .fvecs")
	gt := fs.String("gt", "", "groundtruth .ivecs (full-base only)")
	n := fs.Int("n", 0, "max base vectors (0 = all)")
	nq := fs.Int("nq", 1000, "number of queries")
	k := fs.Int("k", 10, "k for recall@k")
	grid := fs.String("grid", "8:200,16:200,32:200,16:100", "comma list of M:efConstruction")
	efs := fs.String("efs", "10,20,40,80,120,200,400", "efSearch sweep")
	synthDim := fs.Int("synth-dim", 0, "generate synthetic vectors of this dim instead of -base")
	cache := fs.String("cache", "bench/cache", "index cache dir")
	out := fs.String("out", "bench/results/recall.csv", "output CSV")
	fs.Parse(args)

	ds := loadDataset(*base, *query, *gt, *n, *nq, *synthDim)
	useFileGT := ds.gt != nil && (*n <= 0 || *n >= len(ds.base))

	var rows [][]string
	for _, cfg := range strings.Split(*grid, ",") {
		parts := strings.Split(cfg, ":")
		if len(parts) != 2 {
			log.Fatalf("bad grid entry %q", cfg)
		}
		m, _ := strconv.Atoi(parts[0])
		efc, _ := strconv.Atoi(parts[1])
		ix, mapping, buildSecs := buildOrLoad(*cache, ds, m, efc)

		var gtIDs [][]uint32
		if useFileGT {
			gtIDs = make([][]uint32, len(ds.queries))
			for i := range gtIDs {
				g := ds.gt[i]
				if len(g) > *k {
					g = g[:*k]
				}
				ids := make([]uint32, len(g))
				for j, x := range g {
					ids[j] = uint32(x)
				}
				gtIDs[i] = ids
			}
		} else {
			log.Printf("computing exact ground truth (brute force)")
			gtIDs = exactGT(ix, ds.queries, *k, nil)
		}

		// Brute-force latency baseline for this index.
		bfStart := time.Now()
		nBF := min(50, len(ds.queries))
		for i := 0; i < nBF; i++ {
			ix.BruteSearch(ds.queries[i], *k, nil)
		}
		bfUS := float64(time.Since(bfStart).Microseconds()) / float64(nBF)

		for _, efStr := range strings.Split(*efs, ",") {
			ef, _ := strconv.Atoi(efStr)
			if ef < *k {
				continue
			}
			// Warmup.
			for i := 0; i < min(20, len(ds.queries)); i++ {
				ix.Search(ds.queries[i], *k, hnsw.SearchOptions{Ef: ef})
			}
			lats := make(latencies, 0, len(ds.queries))
			hits, total := 0, 0
			for i, q := range ds.queries {
				t0 := time.Now()
				res, err := ix.Search(q, *k, hnsw.SearchOptions{Ef: ef})
				lats = append(lats, float64(time.Since(t0).Nanoseconds())/1000)
				if err != nil {
					log.Fatal(err)
				}
				if useFileGT {
					// File GT is in dataset order; internal ids are
					// arrival order under the parallel build.
					for j := range res {
						res[j].ID = mapping[res[j].ID]
					}
				}
				h, tt := recallOf(res, gtIDs[i])
				hits += h
				total += tt
			}
			recall := float64(hits) / float64(total)
			var sum float64
			for _, l := range lats {
				sum += l
			}
			mean := sum / float64(len(lats))
			rows = append(rows, []string{
				strconv.Itoa(m), strconv.Itoa(efc), strconv.Itoa(ef), strconv.Itoa(*k),
				f2s(recall, 4), f2s(mean, 1),
				f2s(lats.percentile(0.50), 1), f2s(lats.percentile(0.95), 1), f2s(lats.percentile(0.99), 1),
				f2s(1e6/mean, 0), f2s(buildSecs, 1), f2s(bfUS, 1),
			})
			log.Printf("m=%d efc=%d ef=%d recall@%d=%.4f p50=%.0fus qps=%.0f",
				m, efc, ef, *k, recall, lats.percentile(0.50), 1e6/mean)
		}
	}
	writeCSV(*out, []string{
		"m", "ef_construction", "ef_search", "k", "recall", "mean_us",
		"p50_us", "p95_us", "p99_us", "qps", "build_secs", "brute_force_us",
	}, rows)
}

// ---------- bench filter ----------

func cmdFilter(args []string) {
	fs := flag.NewFlagSet("filter", flag.ExitOnError)
	base := fs.String("base", "", "base .fvecs")
	query := fs.String("query", "", "query .fvecs")
	n := fs.Int("n", 0, "max base vectors")
	nq := fs.Int("nq", 200, "number of queries")
	k := fs.Int("k", 10, "k")
	ef := fs.Int("ef", 100, "base efSearch")
	m := fs.Int("m", 16, "M")
	efc := fs.Int("efc", 200, "efConstruction")
	sels := fs.String("selectivities", "0.001,0.01,0.05,0.1,0.25,0.5,0.9", "filter selectivities")
	synthDim := fs.Int("synth-dim", 0, "synthetic dim")
	cache := fs.String("cache", "bench/cache", "index cache dir")
	out := fs.String("out", "bench/results/filter.csv", "output CSV")
	fs.Parse(args)

	ds := loadDataset(*base, *query, "", *n, *nq, *synthDim)
	ix, _, _ := buildOrLoad(*cache, ds, *m, *efc)
	nBase := ix.Len()

	// Synthetic metadata: vector i gets bucket i%1000; the filter
	// "bucket < t" then matches t/1000 of the base uniformly.
	const buckets = 1000
	var rows [][]string
	for _, selStr := range strings.Split(*sels, ",") {
		sel, err := strconv.ParseFloat(selStr, 64)
		if err != nil || sel <= 0 || sel > 1 {
			log.Fatalf("bad selectivity %q", selStr)
		}
		t := int(sel * buckets)
		if t == 0 {
			t = 1
		}
		match := db.NewBitset(nBase)
		for i := 0; i < nBase; i++ {
			if i%buckets < t {
				match.Set(uint32(i))
			}
		}
		matchCount := match.Count()
		log.Printf("selectivity %.3f: %d matching", sel, matchCount)

		gtIDs := exactGT(ix, ds.queries, *k, match.Contains)

		for _, strat := range []db.Strategy{db.BruteForce, db.FilteredTraversal, db.PostFilter, db.Auto} {
			lats := make(latencies, 0, len(ds.queries))
			hits, total := 0, 0
			usedCount := map[db.Strategy]int{}
			for i, q := range ds.queries {
				plan := db.SearchPlan{
					Query: q, K: *k, Ef: *ef, Strategy: strat,
					Match: match, MatchCount: matchCount, Live: nBase - ix.DeletedCount(),
				}
				t0 := time.Now()
				pr, err := db.ExecuteFiltered(ix, &plan)
				lats = append(lats, float64(time.Since(t0).Nanoseconds())/1000)
				if err != nil {
					log.Fatal(err)
				}
				usedCount[pr.Used]++
				h, tt := recallOf(pr.Results, gtIDs[i])
				hits += h
				total += tt
			}
			// Dominant concrete strategy actually executed.
			used, best := db.Strategy(""), -1
			for s, c := range usedCount {
				if c > best {
					used, best = s, c
				}
			}
			recall := float64(hits) / float64(total)
			var sum float64
			for _, l := range lats {
				sum += l
			}
			mean := sum / float64(len(lats))
			rows = append(rows, []string{
				f2s(sel, 3), strconv.Itoa(matchCount), string(strat), string(used),
				f2s(recall, 4), f2s(mean, 1),
				f2s(lats.percentile(0.50), 1), f2s(lats.percentile(0.95), 1), f2s(lats.percentile(0.99), 1),
				f2s(1e6/mean, 0),
			})
			log.Printf("sel=%.3f strat=%-18s used=%-18s recall=%.4f p50=%.0fus qps=%.0f",
				sel, strat, used, recall, lats.percentile(0.50), 1e6/mean)
		}
	}
	writeCSV(*out, []string{
		"selectivity", "match_count", "strategy", "executed_as",
		"recall", "mean_us", "p50_us", "p95_us", "p99_us", "qps",
	}, rows)
}

// ---------- bench delete ----------

func cmdDelete(args []string) {
	fs := flag.NewFlagSet("delete", flag.ExitOnError)
	base := fs.String("base", "", "base .fvecs")
	query := fs.String("query", "", "query .fvecs")
	n := fs.Int("n", 0, "max base vectors")
	nq := fs.Int("nq", 500, "number of queries")
	k := fs.Int("k", 10, "k")
	ef := fs.Int("ef", 100, "efSearch")
	m := fs.Int("m", 16, "M")
	efc := fs.Int("efc", 200, "efConstruction")
	fracs := fs.String("fracs", "0.1,0.3,0.5", "cumulative delete fractions")
	synthDim := fs.Int("synth-dim", 0, "synthetic dim")
	cache := fs.String("cache", "bench/cache", "index cache dir")
	out := fs.String("out", "bench/results/delete.csv", "output CSV")
	fs.Parse(args)

	ds := loadDataset(*base, *query, "", *n, *nq, *synthDim)
	ix, _, _ := buildOrLoad(*cache, ds, *m, *efc)
	nBase := ix.Len()

	perm := rand.New(rand.NewSource(9)).Perm(nBase)
	deletedSoFar := 0
	var rows [][]string

	measure := func(ix *hnsw.Index, phase string, frac float64, rebuildSecs float64) {
		gtIDs := exactGT(ix, ds.queries, *k, nil)
		for i := 0; i < min(20, len(ds.queries)); i++ {
			ix.Search(ds.queries[i], *k, hnsw.SearchOptions{Ef: *ef})
		}
		lats := make(latencies, 0, len(ds.queries))
		hits, total := 0, 0
		for i, q := range ds.queries {
			t0 := time.Now()
			res, err := ix.Search(q, *k, hnsw.SearchOptions{Ef: *ef})
			lats = append(lats, float64(time.Since(t0).Nanoseconds())/1000)
			if err != nil {
				log.Fatal(err)
			}
			h, tt := recallOf(res, gtIDs[i])
			hits += h
			total += tt
		}
		recall := float64(hits) / float64(total)
		var sum float64
		for _, l := range lats {
			sum += l
		}
		mean := sum / float64(len(lats))
		rows = append(rows, []string{
			phase, f2s(frac, 2), strconv.Itoa(ix.Len() - ix.DeletedCount()),
			strconv.Itoa(ix.DeletedCount()),
			f2s(recall, 4), f2s(mean, 1),
			f2s(lats.percentile(0.50), 1), f2s(lats.percentile(0.95), 1), f2s(lats.percentile(0.99), 1),
			f2s(1e6/mean, 0), f2s(rebuildSecs, 1),
		})
		log.Printf("%s frac=%.2f live=%d recall=%.4f p50=%.0fus qps=%.0f",
			phase, frac, ix.Len()-ix.DeletedCount(), recall, lats.percentile(0.50), 1e6/mean)
	}

	measure(ix, "baseline", 0, 0)
	var lastFrac float64
	for _, fstr := range strings.Split(*fracs, ",") {
		frac, err := strconv.ParseFloat(fstr, 64)
		if err != nil || frac <= 0 || frac >= 1 {
			log.Fatalf("bad fraction %q", fstr)
		}
		target := int(frac * float64(nBase))
		for deletedSoFar < target {
			ix.Delete(uint32(perm[deletedSoFar]))
			deletedSoFar++
		}
		measure(ix, "after_delete", frac, 0)
		lastFrac = frac
	}

	// Rebuild (compaction) at the final fraction: build a fresh graph
	// from the live vectors only.
	live := make([][]float32, 0, nBase-deletedSoFar)
	liveIDs := make([]uint32, 0, nBase-deletedSoFar)
	for i := 0; i < nBase; i++ {
		if !ix.IsDeleted(uint32(i)) {
			live = append(live, ds.base[i])
			liveIDs = append(liveIDs, uint32(i))
		}
	}
	fresh, _, rebuildSecs := buildIndex(live, *m, *efc)
	_ = liveIDs
	measure(fresh, "after_rebuild", lastFrac, rebuildSecs)

	writeCSV(*out, []string{
		"phase", "delete_frac", "live", "tombstones",
		"recall", "mean_us", "p50_us", "p95_us", "p99_us", "qps", "rebuild_secs",
	}, rows)
}
