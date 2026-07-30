package db

import (
	"fmt"

	"github.com/harsha-moparthy/hnswdb/hnsw"
)

// Strategy names a filtered-search execution plan.
type Strategy string

const (
	// Auto picks a strategy from filter selectivity (the default).
	Auto Strategy = "auto"
	// BruteForce scans exactly the matching ids. Optimal when few ids
	// match: cost is matchCount distance computations, recall is 1.0.
	BruteForce Strategy = "brute_force"
	// FilteredTraversal runs HNSW beam search that traverses the full
	// graph but only admits matching ids into the result set. Robust
	// at mid selectivities; degrades as matches get rare because the
	// beam must wade through non-matching regions.
	FilteredTraversal Strategy = "filtered_traversal"
	// PostFilter searches without the filter using an expanded beam,
	// then drops non-matching hits, retrying with a wider beam if too
	// few survive. Cheapest when most vectors match.
	PostFilter Strategy = "post_filter"
)

// SearchPlan is the input to ExecuteFiltered.
type SearchPlan struct {
	Query    []float32
	K        int
	Ef       int      // base beam width (defaults to max(64, 2k))
	Strategy Strategy // Auto if empty
	// Match is the precomputed filter bitmap; nil means unfiltered.
	Match *Bitset
	// MatchCount must equal Match.Count() when Match is non-nil (the
	// caller usually has it already; avoids a recount).
	MatchCount int
	// Live is the number of non-deleted vectors, for selectivity.
	Live int
}

// PlanResult reports what was executed alongside the hits.
type PlanResult struct {
	Results  []hnsw.Result
	Used     Strategy // concrete strategy that produced the results
	Attempts int      // post-filter beam retries (1 = no retry)
}

// Selectivity thresholds for Auto, chosen from the SIFT1M sweep in
// bench/results/filter_sift1m.csv: at 1M vectors brute force wins up
// to ~5% selectivity (2.8ms vs 4.9ms at 5%; 60x faster at 0.1%),
// filtered traversal wins in the 10-50%% band, and post-filter wins
// above ~50%% where it is both fast and slightly higher-recall than
// traversal (0.996 vs 0.987 at 90%).
const (
	autoBruteMaxCount   = 20000 // brute-force when this few ids match
	autoBruteMaxFrac    = 0.05  // ... or below this selectivity
	autoPostFilterFrac  = 0.50  // post-filter above this selectivity
	postFilterMaxRetry  = 3
	postFilterInitBoost = 2
)

// choose implements the cost-based switch. Brute force costs exactly
// matchCount distance computations. Graph traversal costs roughly
// ef*M/selectivity, so as selectivity falls the graph loses to the
// scan; as it approaches 1 the filter stops mattering and plain
// search plus post-filtering is cheapest.
func choose(p *SearchPlan) Strategy {
	if p.Match == nil {
		return PostFilter // degenerates to a plain search
	}
	if p.Live == 0 {
		return BruteForce
	}
	sel := float64(p.MatchCount) / float64(p.Live)
	if p.MatchCount <= autoBruteMaxCount || sel <= autoBruteMaxFrac {
		return BruteForce
	}
	if sel >= autoPostFilterFrac {
		return PostFilter
	}
	return FilteredTraversal
}

// ExecuteFiltered runs a (possibly filtered) k-NN query using the
// requested or auto-chosen strategy against the given index.
func ExecuteFiltered(ix *hnsw.Index, p *SearchPlan) (*PlanResult, error) {
	if p.K <= 0 {
		return nil, fmt.Errorf("k must be positive")
	}
	if p.Ef <= 0 {
		p.Ef = max(64, 2*p.K)
	}
	strat := p.Strategy
	if strat == "" || strat == Auto {
		strat = choose(p)
	}
	if p.Match != nil && p.MatchCount == 0 {
		return &PlanResult{Used: strat}, nil
	}

	switch strat {
	case BruteForce:
		if p.Match == nil {
			res, err := ix.BruteSearch(p.Query, p.K, nil)
			if err != nil {
				return nil, err
			}
			return &PlanResult{Results: res, Used: BruteForce, Attempts: 1}, nil
		}
		ids := p.Match.IDs(make([]uint32, 0, p.MatchCount))
		res := ix.BruteSearchIDs(p.Query, p.K, ids)
		return &PlanResult{Results: res, Used: BruteForce, Attempts: 1}, nil

	case FilteredTraversal:
		var filter func(uint32) bool
		if p.Match != nil {
			m := p.Match
			filter = m.Contains
		}
		res, err := ix.Search(p.Query, p.K, hnsw.SearchOptions{Ef: p.Ef, Filter: filter})
		if err != nil {
			return nil, err
		}
		return &PlanResult{Results: res, Used: FilteredTraversal, Attempts: 1}, nil

	case PostFilter:
		if p.Match == nil {
			res, err := ix.Search(p.Query, p.K, hnsw.SearchOptions{Ef: p.Ef})
			if err != nil {
				return nil, err
			}
			return &PlanResult{Results: res, Used: PostFilter, Attempts: 1}, nil
		}
		// Expand the beam by the inverse selectivity estimate so that
		// ~k matching hits survive, then retry with doubling on a miss.
		sel := 1.0
		if p.Live > 0 {
			sel = float64(p.MatchCount) / float64(p.Live)
		}
		boost := postFilterInitBoost
		if sel > 0 && 1/sel > float64(boost) {
			boost = int(1 / sel)
		}
		// Cap the expansion: beyond this the fallback scan is cheaper.
		if boost > 64 {
			boost = 64
		}
		ef := p.Ef * boost
		for attempt := 1; attempt <= postFilterMaxRetry; attempt++ {
			res, err := ix.Search(p.Query, ef, hnsw.SearchOptions{Ef: ef})
			if err != nil {
				return nil, err
			}
			kept := res[:0]
			for _, r := range res {
				if p.Match.Contains(r.ID) {
					kept = append(kept, r)
					if len(kept) == p.K {
						break
					}
				}
			}
			if len(kept) >= p.K || len(res) >= p.Live || attempt == postFilterMaxRetry {
				if len(kept) < p.K && attempt == postFilterMaxRetry {
					// Final fallback: guaranteed-correct scan.
					ids := p.Match.IDs(make([]uint32, 0, p.MatchCount))
					return &PlanResult{
						Results:  ix.BruteSearchIDs(p.Query, p.K, ids),
						Used:     BruteForce,
						Attempts: attempt,
					}, nil
				}
				return &PlanResult{Results: kept, Used: PostFilter, Attempts: attempt}, nil
			}
			ef *= 2
		}
		panic("unreachable")

	default:
		return nil, fmt.Errorf("unknown strategy %q", p.Strategy)
	}
}
