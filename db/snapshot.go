package db

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/harsha-moparthy/hnswdb/hnsw"
)

// snapshot file layout: u32 header length, JSON header (config +
// per-internal-id external ids and metadata), then the hnsw binary.
type snapHeader struct {
	Config   CollectionConfig `json:"config"`
	IntToExt []string         `json:"int_to_ext"`
	Meta     []map[string]any `json:"meta"`
}

// Save writes the collection to path atomically (tmp file + rename).
func (c *Collection) Save(path string) error {
	c.writeMu.Lock()
	defer c.writeMu.Unlock()
	c.mu.RLock()
	defer c.mu.RUnlock()

	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".snap-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())

	hdr, err := json.Marshal(snapHeader{Config: c.cfg, IntToExt: c.intToExt, Meta: c.meta})
	if err != nil {
		tmp.Close()
		return err
	}
	var lenBuf [4]byte
	binary.LittleEndian.PutUint32(lenBuf[:], uint32(len(hdr)))
	if _, err := tmp.Write(lenBuf[:]); err != nil {
		tmp.Close()
		return err
	}
	if _, err := tmp.Write(hdr); err != nil {
		tmp.Close()
		return err
	}
	if _, err := c.ix.WriteTo(tmp); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

// LoadCollection reads a snapshot written by Save and rebuilds the
// in-memory metadata indexes.
func LoadCollection(path string) (*Collection, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var lenBuf [4]byte
	if _, err := io.ReadFull(f, lenBuf[:]); err != nil {
		return nil, err
	}
	hdrLen := binary.LittleEndian.Uint32(lenBuf[:])
	if hdrLen > 1<<30 {
		return nil, fmt.Errorf("snapshot header too large")
	}
	hdrBytes := make([]byte, hdrLen)
	if _, err := io.ReadFull(f, hdrBytes); err != nil {
		return nil, err
	}
	var hdr snapHeader
	if err := json.Unmarshal(hdrBytes, &hdr); err != nil {
		return nil, err
	}

	ix, err := hnsw.ReadIndex(f)
	if err != nil {
		return nil, err
	}
	if len(hdr.IntToExt) > ix.Len() || len(hdr.Meta) != len(hdr.IntToExt) {
		return nil, fmt.Errorf("snapshot header inconsistent with index")
	}

	c := &Collection{
		cfg:      hdr.Config,
		ix:       ix,
		extToInt: map[string]uint32{},
		intToExt: hdr.IntToExt,
		meta:     hdr.Meta,
		eqIndex:  map[string]map[string]*Bitset{},
		numIndex: map[string]*numColumn{},
	}
	for id, ext := range hdr.IntToExt {
		u := uint32(id)
		if ext == "" || ix.IsDeleted(u) {
			continue
		}
		c.extToInt[ext] = u
		c.indexMetaLocked(u, hdr.Meta[id])
	}
	return c, nil
}
