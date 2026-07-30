package hnsw

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"sync/atomic"
)

// Binary snapshot format (little-endian):
//
//	magic "HNSWSNAP" | version u32
//	dim u32 | metricLen u32 | metric | m u32 | efc u32
//	count u64 | entry u32 | maxLevel u32 | delCount u64
//	vectors: count*dim float32
//	deleted bitmap: ceil(count/64) u64
//	per node: level u16, then per layer 0..level: n u16 + n*u32 ids
const (
	snapMagic   = "HNSWSNAP"
	snapVersion = 1
)

var le = binary.LittleEndian

// WriteTo serializes the index. The caller must ensure no concurrent
// writes to the index during serialization (concurrent reads are fine).
func (ix *Index) WriteTo(w io.Writer) (int64, error) {
	bw := &countWriter{w: bufio.NewWriterSize(w, 1<<20)}
	snap := ix.snap.Load()

	bw.write([]byte(snapMagic))
	bw.u32(snapVersion)
	bw.u32(uint32(ix.cfg.Dim))
	m := []byte(ix.cfg.Metric)
	bw.u32(uint32(len(m)))
	bw.write(m)
	bw.u32(uint32(ix.cfg.M))
	bw.u32(uint32(ix.cfg.EfConstruction))
	bw.u64(uint64(snap.count))
	bw.u32(snap.entry)
	bw.u32(uint32(snap.maxLevel))
	bw.u64(uint64(ix.delCount.Load()))

	d := ix.cfg.Dim
	buf := make([]byte, 4*d)
	for id := 0; id < snap.count; id++ {
		vec := snap.vecChunks[id>>chunkBits][(id&chunkMask)*d : (id&chunkMask+1)*d]
		for i, f := range vec {
			le.PutUint32(buf[i*4:], floatBits(f))
		}
		bw.write(buf)
	}

	words := (snap.count + 63) / 64
	w8 := make([]byte, 8)
	for i := 0; i < words; i++ {
		le.PutUint64(w8, atomic.LoadUint64(&ix.deleted[i]))
		bw.write(w8)
	}

	for id := 0; id < snap.count; id++ {
		n := &snap.nodChunks[id>>chunkBits][id&chunkMask]
		bw.u16(uint16(n.level))
		for l := 0; l <= n.level; l++ {
			nb := n.neighbors[l]
			bw.u16(uint16(len(nb)))
			for _, x := range nb {
				bw.u32(x)
			}
		}
	}
	if bw.err != nil {
		return bw.n, bw.err
	}
	return bw.n, bw.w.(*bufio.Writer).Flush()
}

// ReadIndex deserializes an index written by WriteTo.
func ReadIndex(r io.Reader) (*Index, error) {
	br := &reader{r: bufio.NewReaderSize(r, 1<<20)}
	magic := make([]byte, len(snapMagic))
	br.read(magic)
	if br.err == nil && string(magic) != snapMagic {
		return nil, fmt.Errorf("hnsw: bad snapshot magic")
	}
	if v := br.u32(); br.err == nil && v != snapVersion {
		return nil, fmt.Errorf("hnsw: unsupported snapshot version %d", v)
	}
	dim := int(br.u32())
	metric := make([]byte, br.u32())
	br.read(metric)
	m := int(br.u32())
	efc := int(br.u32())
	count := int(br.u64())
	entry := br.u32()
	maxLevel := int(br.u32())
	delCount := int64(br.u64())
	if br.err != nil {
		return nil, br.err
	}
	if dim <= 0 || count < 0 || m <= 1 {
		return nil, fmt.Errorf("hnsw: corrupt snapshot header")
	}

	ix, err := New(Config{Dim: dim, Metric: Metric(metric), M: m, EfConstruction: efc})
	if err != nil {
		return nil, err
	}

	nChunks := (count + chunkSize - 1) / chunkSize
	snap := &snapshot{
		count:     count,
		vecChunks: make([][]float32, nChunks),
		nodChunks: make([]*nodeChunk, nChunks),
		entry:     entry,
		maxLevel:  maxLevel,
	}
	for i := range snap.vecChunks {
		snap.vecChunks[i] = make([]float32, chunkSize*dim)
		snap.nodChunks[i] = new(nodeChunk)
	}

	buf := make([]byte, 4*dim)
	for id := 0; id < count; id++ {
		br.read(buf)
		vec := snap.vecChunks[id>>chunkBits][(id&chunkMask)*dim : (id&chunkMask+1)*dim]
		for i := range vec {
			vec[i] = floatFrom(le.Uint32(buf[i*4:]))
		}
	}

	words := (count + 63) / 64
	ix.deleted = make([]uint64, nChunks*chunkSize/64)
	w8 := make([]byte, 8)
	for i := 0; i < words; i++ {
		br.read(w8)
		ix.deleted[i] = le.Uint64(w8)
	}
	ix.delCount.Store(delCount)

	for id := 0; id < count; id++ {
		n := &snap.nodChunks[id>>chunkBits][id&chunkMask]
		n.level = int(br.u16())
		if br.err != nil {
			return nil, br.err
		}
		n.neighbors = make([][]uint32, n.level+1)
		for l := 0; l <= n.level; l++ {
			cnt := int(br.u16())
			nb := make([]uint32, cnt)
			for i := range nb {
				nb[i] = br.u32()
			}
			n.neighbors[l] = nb
		}
	}
	if br.err != nil {
		return nil, br.err
	}
	ix.snap.Store(snap)
	return ix, nil
}

type countWriter struct {
	w   io.Writer
	n   int64
	err error
}

func (c *countWriter) write(p []byte) {
	if c.err != nil {
		return
	}
	n, err := c.w.Write(p)
	c.n += int64(n)
	c.err = err
}
func (c *countWriter) u16(v uint16) { var b [2]byte; le.PutUint16(b[:], v); c.write(b[:]) }
func (c *countWriter) u32(v uint32) { var b [4]byte; le.PutUint32(b[:], v); c.write(b[:]) }
func (c *countWriter) u64(v uint64) { var b [8]byte; le.PutUint64(b[:], v); c.write(b[:]) }

type reader struct {
	r   io.Reader
	err error
}

func (r *reader) read(p []byte) {
	if r.err != nil {
		return
	}
	_, r.err = io.ReadFull(r.r, p)
}
func (r *reader) u16() uint16 { var b [2]byte; r.read(b[:]); return le.Uint16(b[:]) }
func (r *reader) u32() uint32 { var b [4]byte; r.read(b[:]); return le.Uint32(b[:]) }
func (r *reader) u64() uint64 { var b [8]byte; r.read(b[:]); return le.Uint64(b[:]) }
