package hnsw

import "math"

// Metric identifies the distance function used by an index.
type Metric string

const (
	// L2 is squared Euclidean distance. Squared form preserves ordering
	// and avoids a sqrt per comparison.
	L2 Metric = "l2"
	// Cosine is cosine distance (1 - cosine similarity). Vectors are
	// normalized on insert so it reduces to 1 - dot.
	Cosine Metric = "cosine"
	// Dot is negative inner product (smaller = more similar), for
	// maximum-inner-product search on already-scaled embeddings.
	Dot Metric = "dot"
)

// DistFunc computes distance between two equal-length vectors.
// Smaller means closer for every metric in this package.
type DistFunc func(a, b []float32) float32

// distFor returns the distance function for a metric.
// Cosine uses negDot because vectors are pre-normalized; the constant
// offset (1 - dot vs -dot) does not change neighbor ordering.
func distFor(m Metric) DistFunc {
	switch m {
	case Cosine, Dot:
		return negDot
	default:
		return l2sq
	}
}

// l2sq returns squared Euclidean distance. The 4-way unrolled loop lets
// the compiler keep four independent accumulator chains in registers,
// which roughly doubles throughput on arm64 vs a naive loop.
func l2sq(a, b []float32) float32 {
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= len(a); i += 4 {
		d0 := a[i] - b[i]
		d1 := a[i+1] - b[i+1]
		d2 := a[i+2] - b[i+2]
		d3 := a[i+3] - b[i+3]
		s0 += d0 * d0
		s1 += d1 * d1
		s2 += d2 * d2
		s3 += d3 * d3
	}
	for ; i < len(a); i++ {
		d := a[i] - b[i]
		s0 += d * d
	}
	return s0 + s1 + s2 + s3
}

// negDot returns the negated inner product.
func negDot(a, b []float32) float32 {
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= len(a); i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	for ; i < len(a); i++ {
		s0 += a[i] * b[i]
	}
	return -(s0 + s1 + s2 + s3)
}

// Normalize scales v to unit length in place. Zero vectors are left as-is.
func Normalize(v []float32) {
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	if s == 0 {
		return
	}
	inv := float32(1 / math.Sqrt(s))
	for i := range v {
		v[i] *= inv
	}
}
