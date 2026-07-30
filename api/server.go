// Package api exposes collections over a small JSON HTTP API.
package api

import (
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"sort"
	"sync"
	"time"

	"github.com/harsha-moparthy/hnswdb/db"
)

// Server holds the collection registry and implements http.Handler.
type Server struct {
	mu          sync.RWMutex
	collections map[string]*db.Collection
	log         *slog.Logger
	mux         *http.ServeMux
}

// NewServer creates an empty server.
func NewServer(log *slog.Logger) *Server {
	if log == nil {
		log = slog.Default()
	}
	s := &Server{collections: map[string]*db.Collection{}, log: log}
	m := http.NewServeMux()
	m.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
	})
	m.HandleFunc("GET /collections", s.listCollections)
	m.HandleFunc("PUT /collections/{name}", s.createCollection)
	m.HandleFunc("GET /collections/{name}", s.getCollection)
	m.HandleFunc("DELETE /collections/{name}", s.dropCollection)
	m.HandleFunc("POST /collections/{name}/points", s.upsertPoints)
	m.HandleFunc("GET /collections/{name}/points/{id}", s.getPoint)
	m.HandleFunc("DELETE /collections/{name}/points/{id}", s.deletePoint)
	m.HandleFunc("POST /collections/{name}/search", s.search)
	m.HandleFunc("POST /collections/{name}/compact", s.compact)
	m.HandleFunc("POST /collections/{name}/snapshot", s.snapshot)
	s.mux = m
	return s
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	s.mux.ServeHTTP(w, r)
	s.log.Debug("http", "method", r.Method, "path", r.URL.Path, "dur", time.Since(start))
}

// AddCollection registers a pre-built collection (snapshot restore).
func (s *Server) AddCollection(c *db.Collection) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	name := c.Config().Name
	if _, ok := s.collections[name]; ok {
		return fmt.Errorf("collection %q already exists", name)
	}
	s.collections[name] = c
	return nil
}

func (s *Server) coll(name string) (*db.Collection, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	c, ok := s.collections[name]
	if !ok {
		return nil, errNotFound(fmt.Sprintf("collection %q not found", name))
	}
	return c, nil
}

type apiError struct {
	code int
	msg  string
}

func (e apiError) Error() string { return e.msg }

func errNotFound(msg string) error { return apiError{http.StatusNotFound, msg} }
func errBad(msg string) error      { return apiError{http.StatusBadRequest, msg} }

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(v)
}

func writeErr(w http.ResponseWriter, err error) {
	var ae apiError
	if errors.As(err, &ae) {
		writeJSON(w, ae.code, map[string]string{"error": ae.msg})
		return
	}
	writeJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
}

func decode[T any](r *http.Request, dst *T) error {
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return errBad("invalid JSON body: " + err.Error())
	}
	return nil
}

func (s *Server) listCollections(w http.ResponseWriter, _ *http.Request) {
	s.mu.RLock()
	names := make([]string, 0, len(s.collections))
	for n := range s.collections {
		names = append(names, n)
	}
	s.mu.RUnlock()
	sort.Strings(names)
	writeJSON(w, http.StatusOK, map[string]any{"collections": names})
}

func (s *Server) createCollection(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("name")
	var cfg db.CollectionConfig
	if err := decode(r, &cfg); err != nil {
		writeErr(w, err)
		return
	}
	cfg.Name = name
	c, err := db.NewCollection(cfg)
	if err != nil {
		writeErr(w, err)
		return
	}
	s.mu.Lock()
	if _, ok := s.collections[name]; ok {
		s.mu.Unlock()
		writeErr(w, apiError{http.StatusConflict, fmt.Sprintf("collection %q already exists", name)})
		return
	}
	s.collections[name] = c
	s.mu.Unlock()
	writeJSON(w, http.StatusCreated, c.Config())
}

func (s *Server) getCollection(w http.ResponseWriter, r *http.Request) {
	c, err := s.coll(r.PathValue("name"))
	if err != nil {
		writeErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"config": c.Config(), "stats": c.Stats()})
}

func (s *Server) dropCollection(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("name")
	s.mu.Lock()
	_, ok := s.collections[name]
	delete(s.collections, name)
	s.mu.Unlock()
	if !ok {
		writeErr(w, errNotFound(fmt.Sprintf("collection %q not found", name)))
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"dropped": name})
}

func (s *Server) upsertPoints(w http.ResponseWriter, r *http.Request) {
	c, err := s.coll(r.PathValue("name"))
	if err != nil {
		writeErr(w, err)
		return
	}
	var body struct {
		Points []db.Point `json:"points"`
	}
	if err := decode(r, &body); err != nil {
		writeErr(w, err)
		return
	}
	if len(body.Points) == 0 {
		writeErr(w, errBad("points array is empty"))
		return
	}
	if err := c.Upsert(body.Points); err != nil {
		writeErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"upserted": len(body.Points)})
}

func (s *Server) getPoint(w http.ResponseWriter, r *http.Request) {
	c, err := s.coll(r.PathValue("name"))
	if err != nil {
		writeErr(w, err)
		return
	}
	p, ok := c.Get(r.PathValue("id"))
	if !ok {
		writeErr(w, errNotFound("point not found"))
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func (s *Server) deletePoint(w http.ResponseWriter, r *http.Request) {
	c, err := s.coll(r.PathValue("name"))
	if err != nil {
		writeErr(w, err)
		return
	}
	if !c.Delete(r.PathValue("id")) {
		writeErr(w, errNotFound("point not found"))
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"deleted": r.PathValue("id")})
}

func (s *Server) search(w http.ResponseWriter, r *http.Request) {
	c, err := s.coll(r.PathValue("name"))
	if err != nil {
		writeErr(w, err)
		return
	}
	var params db.SearchParams
	if err := decode(r, &params); err != nil {
		writeErr(w, err)
		return
	}
	resp, err := c.Search(params)
	if err != nil {
		writeErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) compact(w http.ResponseWriter, r *http.Request) {
	c, err := s.coll(r.PathValue("name"))
	if err != nil {
		writeErr(w, err)
		return
	}
	start := time.Now()
	if err := c.Compact(); err != nil {
		writeErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"compacted": true,
		"duration":  time.Since(start).String(),
		"stats":     c.Stats(),
	})
}

func (s *Server) snapshot(w http.ResponseWriter, r *http.Request) {
	c, err := s.coll(r.PathValue("name"))
	if err != nil {
		writeErr(w, err)
		return
	}
	var body struct {
		Path string `json:"path"`
	}
	if err := decode(r, &body); err != nil {
		writeErr(w, err)
		return
	}
	if body.Path == "" {
		writeErr(w, errBad("path required"))
		return
	}
	if err := c.Save(body.Path); err != nil {
		writeErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"saved": body.Path})
}
