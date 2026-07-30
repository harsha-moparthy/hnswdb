#!/usr/bin/env bash
# End-to-end demo against a running hnswdb server (default :6333).
# Usage: go run ./cmd/hnswdb &  then  ./scripts/demo.sh
set -euo pipefail
H=${HNSWDB:-http://localhost:6333}

echo "# create collection"
curl -sf -X PUT "$H/collections/docs" -d '{"dim":4,"metric":"cosine","m":16}' | tee /dev/stderr > /dev/null

echo "# upsert points"
curl -sf -X POST "$H/collections/docs/points" -d '{
  "points": [
    {"id":"a","vector":[0.9,0.1,0.0,0.0],"metadata":{"tenant":"acme","year":2024}},
    {"id":"b","vector":[0.8,0.2,0.1,0.0],"metadata":{"tenant":"acme","year":2026}},
    {"id":"c","vector":[0.0,0.1,0.9,0.3],"metadata":{"tenant":"globex","year":2026}},
    {"id":"d","vector":[0.1,0.0,0.8,0.4],"metadata":{"tenant":"globex","year":2023}}
  ]}' | tee /dev/stderr > /dev/null

echo "# filtered search: nearest to [1,0,0,0] where tenant=acme AND year>=2025"
curl -sf -X POST "$H/collections/docs/search" -d '{
  "vector":[1,0,0,0], "k":2,
  "filter":{"must":[{"field":"tenant","eq":"acme"},{"field":"year","gte":2025}]}
}'

echo "# delete + compact"
curl -sf -X DELETE "$H/collections/docs/points/a" > /dev/null
curl -sf -X POST "$H/collections/docs/compact" -d '{}'
curl -sf "$H/collections/docs"
