// Package vecio reads the TEXMEX .fvecs/.ivecs formats used by the
// SIFT1M benchmark corpus: each record is a little-endian int32 count
// d followed by d values (float32 or int32).
package vecio

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
)

// ReadFvecs loads at most maxN vectors (maxN <= 0 means all).
func ReadFvecs(path string, maxN int) ([][]float32, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	r := bufio.NewReaderSize(f, 1<<20)

	var out [][]float32
	var buf []byte
	for maxN <= 0 || len(out) < maxN {
		var d int32
		if err := binary.Read(r, binary.LittleEndian, &d); err != nil {
			if err == io.EOF {
				break
			}
			return nil, err
		}
		if d <= 0 || d > 1<<16 {
			return nil, fmt.Errorf("%s: bad dim %d at record %d", path, d, len(out))
		}
		need := int(d) * 4
		if cap(buf) < need {
			buf = make([]byte, need)
		}
		buf = buf[:need]
		if _, err := io.ReadFull(r, buf); err != nil {
			return nil, err
		}
		v := make([]float32, d)
		for i := range v {
			v[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[i*4:]))
		}
		out = append(out, v)
	}
	return out, nil
}

// ReadIvecs loads at most maxN integer vectors (ground-truth ids).
func ReadIvecs(path string, maxN int) ([][]int32, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	r := bufio.NewReaderSize(f, 1<<20)

	var out [][]int32
	var buf []byte
	for maxN <= 0 || len(out) < maxN {
		var d int32
		if err := binary.Read(r, binary.LittleEndian, &d); err != nil {
			if err == io.EOF {
				break
			}
			return nil, err
		}
		if d <= 0 || d > 1<<16 {
			return nil, fmt.Errorf("%s: bad dim %d at record %d", path, d, len(out))
		}
		need := int(d) * 4
		if cap(buf) < need {
			buf = make([]byte, need)
		}
		buf = buf[:need]
		if _, err := io.ReadFull(r, buf); err != nil {
			return nil, err
		}
		v := make([]int32, d)
		for i := range v {
			v[i] = int32(binary.LittleEndian.Uint32(buf[i*4:]))
		}
		out = append(out, v)
	}
	return out, nil
}
