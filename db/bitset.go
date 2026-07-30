package db

import "math/bits"

// Bitset is a fixed-capacity bitmap over internal vector ids. Not
// thread-safe; the owning collection synchronizes access.
type Bitset struct {
	words []uint64
	n     int // capacity in bits
}

// NewBitset creates a bitset able to hold n bits.
func NewBitset(n int) *Bitset {
	return &Bitset{words: make([]uint64, (n+63)/64), n: n}
}

func (b *Bitset) grow(n int) {
	if n <= b.n {
		return
	}
	w := (n + 63) / 64
	if w > len(b.words) {
		nw := make([]uint64, w)
		copy(nw, b.words)
		b.words = nw
	}
	b.n = n
}

// Set sets bit i, growing if needed.
func (b *Bitset) Set(i uint32) {
	if int(i) >= b.n {
		b.grow(int(i) + 1)
	}
	b.words[i>>6] |= 1 << (i & 63)
}

// Clear clears bit i.
func (b *Bitset) Clear(i uint32) {
	if int(i) < b.n {
		b.words[i>>6] &^= 1 << (i & 63)
	}
}

// Contains reports whether bit i is set.
func (b *Bitset) Contains(i uint32) bool {
	return int(i) < b.n && b.words[i>>6]&(1<<(i&63)) != 0
}

// Count returns the number of set bits.
func (b *Bitset) Count() int {
	c := 0
	for _, w := range b.words {
		c += bits.OnesCount64(w)
	}
	return c
}

// Clone returns a copy.
func (b *Bitset) Clone() *Bitset {
	w := make([]uint64, len(b.words))
	copy(w, b.words)
	return &Bitset{words: w, n: b.n}
}

// And intersects in place with o (bits beyond o's capacity clear).
func (b *Bitset) And(o *Bitset) {
	for i := range b.words {
		if i < len(o.words) {
			b.words[i] &= o.words[i]
		} else {
			b.words[i] = 0
		}
	}
}

// Or unions in place with o (o must not exceed b's capacity).
func (b *Bitset) Or(o *Bitset) {
	if o.n > b.n {
		b.grow(o.n)
	}
	for i, w := range o.words {
		b.words[i] |= w
	}
}

// AndNot removes o's bits from b.
func (b *Bitset) AndNot(o *Bitset) {
	for i := range b.words {
		if i < len(o.words) {
			b.words[i] &^= o.words[i]
		}
	}
}

// IDs appends all set bit positions to dst and returns it.
func (b *Bitset) IDs(dst []uint32) []uint32 {
	for wi, w := range b.words {
		base := uint32(wi << 6)
		for w != 0 {
			dst = append(dst, base+uint32(bits.TrailingZeros64(w)))
			w &= w - 1
		}
	}
	return dst
}
