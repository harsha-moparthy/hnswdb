package api

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"testing"
)

func doReq(t *testing.T, h http.Handler, method, path string, body any) (int, map[string]any) {
	t.Helper()
	var buf bytes.Buffer
	if body != nil {
		if err := json.NewEncoder(&buf).Encode(body); err != nil {
			t.Fatal(err)
		}
	}
	req := httptest.NewRequest(method, path, &buf)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	var out map[string]any
	if rec.Body.Len() > 0 {
		if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
			t.Fatalf("bad JSON response: %s", rec.Body.String())
		}
	}
	return rec.Code, out
}

func TestAPILifecycle(t *testing.T) {
	s := NewServer(nil)

	code, _ := doReq(t, s, "PUT", "/collections/docs", map[string]any{"dim": 4, "m": 8})
	if code != http.StatusCreated {
		t.Fatalf("create: %d", code)
	}
	code, _ = doReq(t, s, "PUT", "/collections/docs", map[string]any{"dim": 4})
	if code != http.StatusConflict {
		t.Fatalf("duplicate create: %d", code)
	}

	rng := rand.New(rand.NewSource(1))
	pts := make([]map[string]any, 200)
	for i := range pts {
		v := make([]float32, 4)
		for j := range v {
			v[j] = rng.Float32()
		}
		pts[i] = map[string]any{
			"id":       fmt.Sprintf("doc-%d", i),
			"vector":   v,
			"metadata": map[string]any{"lang": []string{"en", "de"}[i%2], "n": i},
		}
	}
	code, out := doReq(t, s, "POST", "/collections/docs/points", map[string]any{"points": pts})
	if code != http.StatusOK || out["upserted"].(float64) != 200 {
		t.Fatalf("upsert: %d %v", code, out)
	}

	code, out = doReq(t, s, "POST", "/collections/docs/search", map[string]any{
		"vector": pts[5]["vector"], "k": 3,
		"filter": map[string]any{"must": []map[string]any{{"field": "lang", "eq": "de"}}},
	})
	if code != http.StatusOK {
		t.Fatalf("search: %d %v", code, out)
	}
	hits := out["hits"].([]any)
	if len(hits) != 3 {
		t.Fatalf("hits: %v", out)
	}
	top := hits[0].(map[string]any)
	if top["id"] != "doc-5" {
		t.Fatalf("expected doc-5 first, got %v", top["id"])
	}
	for _, h := range hits {
		if h.(map[string]any)["metadata"].(map[string]any)["lang"] != "de" {
			t.Fatal("filter violated over HTTP")
		}
	}

	code, _ = doReq(t, s, "DELETE", "/collections/docs/points/doc-5", nil)
	if code != http.StatusOK {
		t.Fatalf("delete point: %d", code)
	}
	code, _ = doReq(t, s, "DELETE", "/collections/docs/points/doc-5", nil)
	if code != http.StatusNotFound {
		t.Fatalf("double delete: %d", code)
	}

	code, out = doReq(t, s, "POST", "/collections/docs/compact", nil)
	if code != http.StatusOK {
		t.Fatalf("compact: %d %v", code, out)
	}
	stats := out["stats"].(map[string]any)
	if stats["tombstones"].(float64) != 0 || stats["points"].(float64) != 199 {
		t.Fatalf("post-compact stats: %v", stats)
	}

	code, out = doReq(t, s, "GET", "/collections/docs", nil)
	if code != http.StatusOK {
		t.Fatalf("get collection: %d", code)
	}

	code, _ = doReq(t, s, "POST", "/collections/nope/search", map[string]any{"vector": []float32{0, 0, 0, 0}, "k": 1})
	if code != http.StatusNotFound {
		t.Fatalf("missing collection: %d", code)
	}
	code, _ = doReq(t, s, "POST", "/collections/docs/search", map[string]any{"vector": []float32{0}, "k": 1})
	if code != http.StatusBadRequest {
		t.Fatalf("dim mismatch: %d", code)
	}
	code, _ = doReq(t, s, "DELETE", "/collections/docs", nil)
	if code != http.StatusOK {
		t.Fatalf("drop: %d", code)
	}
}
