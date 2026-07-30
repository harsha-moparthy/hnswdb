package db

import (
	"encoding/json"
	"fmt"
	"strconv"
)

// Filter is a conjunction of clauses, expressed in JSON as:
//
//	{"must": [
//	  {"field": "tenant", "eq": "acme"},
//	  {"field": "tag", "in": ["a", "b"]},
//	  {"field": "ts", "gte": 100, "lt": 200}
//	]}
type Filter struct {
	Must []Clause `json:"must"`
}

// Clause matches a single metadata field. Exactly one of Eq/In or a
// range (Gt/Gte/Lt/Lte combination) must be present.
type Clause struct {
	Field string            `json:"field"`
	Eq    json.RawMessage   `json:"eq,omitempty"`
	In    []json.RawMessage `json:"in,omitempty"`
	Gt    *float64          `json:"gt,omitempty"`
	Gte   *float64          `json:"gte,omitempty"`
	Lt    *float64          `json:"lt,omitempty"`
	Lte   *float64          `json:"lte,omitempty"`
}

func (c *Clause) isRange() bool {
	return c.Gt != nil || c.Gte != nil || c.Lt != nil || c.Lte != nil
}

func (c *Clause) validate() error {
	if c.Field == "" {
		return fmt.Errorf("filter clause missing field")
	}
	kinds := 0
	if c.Eq != nil {
		kinds++
	}
	if c.In != nil {
		kinds++
	}
	if c.isRange() {
		kinds++
	}
	if kinds != 1 {
		return fmt.Errorf("clause on %q must have exactly one of eq, in, or a range", c.Field)
	}
	return nil
}

// indexKey normalizes a JSON scalar to the string key used by the
// inverted index, so 5, 5.0 and "5" behave consistently per type.
func indexKey(raw json.RawMessage) (string, error) {
	var v any
	if err := json.Unmarshal(raw, &v); err != nil {
		return "", err
	}
	return valueKey(v)
}

// valueKey maps a decoded metadata scalar to its index key.
func valueKey(v any) (string, error) {
	switch x := v.(type) {
	case string:
		return "s:" + x, nil
	case float64:
		return "n:" + strconv.FormatFloat(x, 'g', -1, 64), nil
	case bool:
		return "b:" + strconv.FormatBool(x), nil
	case json.Number:
		f, err := x.Float64()
		if err != nil {
			return "", err
		}
		return "n:" + strconv.FormatFloat(f, 'g', -1, 64), nil
	case nil:
		return "", fmt.Errorf("null metadata values are not indexable")
	default:
		return "", fmt.Errorf("unsupported metadata value type %T", v)
	}
}

// numValue extracts a float64 from a decoded metadata value, for range
// clauses. Returns false for non-numeric values.
func numValue(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case json.Number:
		f, err := x.Float64()
		return f, err == nil
	case int:
		return float64(x), true
	default:
		return 0, false
	}
}

// matchRange checks a numeric value against the clause bounds.
func (c *Clause) matchRange(f float64) bool {
	if c.Gt != nil && !(f > *c.Gt) {
		return false
	}
	if c.Gte != nil && !(f >= *c.Gte) {
		return false
	}
	if c.Lt != nil && !(f < *c.Lt) {
		return false
	}
	if c.Lte != nil && !(f <= *c.Lte) {
		return false
	}
	return true
}
