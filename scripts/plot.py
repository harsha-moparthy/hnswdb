#!/usr/bin/env python3
"""Render benchmark CSVs from bench/results into docs/ PNGs.

Usage: python3 scripts/plot.py [results_dir] [docs_dir]
Requires: matplotlib (pip install matplotlib, or `uv run --with matplotlib`).
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(sys.argv[1] if len(sys.argv) > 1 else "bench/results")
DOCS = Path(sys.argv[2] if len(sys.argv) > 2 else "docs")
DOCS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 140, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.facecolor": "white"})


def load(name):
    path = RESULTS / name
    if not path.exists():
        print(f"skip {name}: not found")
        return None
    with open(path) as f:
        return list(csv.DictReader(f))


def plot_recall(rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    groups = defaultdict(list)
    for r in rows:
        groups[(int(r["m"]), int(r["ef_construction"]))].append(r)
    for (m, efc), rs in sorted(groups.items()):
        rs.sort(key=lambda r: int(r["ef_search"]))
        rec = [float(r["recall"]) for r in rs]
        lat = [float(r["p50_us"]) / 1000 for r in rs]
        qps = [float(r["qps"]) for r in rs]
        label = f"M={m}, efC={efc}"
        ax1.plot(lat, rec, "o-", ms=4, label=label)
        ax2.plot(rec, qps, "o-", ms=4, label=label)
    bf_ms = float(rows[0]["brute_force_us"]) / 1000
    ax1.axvline(bf_ms, color="gray", ls="--", lw=1)
    ax1.annotate(f"brute force ({bf_ms:.1f} ms)", xy=(bf_ms, 0.55),
                 rotation=90, va="center", ha="right", color="gray", fontsize=8)
    ax1.set_xscale("log")
    ax1.set_xlabel("p50 latency (ms, single thread)")
    ax1.set_ylabel("recall@10")
    ax1.set_title("SIFT1M: recall@10 vs latency (efSearch sweep)")
    ax1.legend(loc="lower right", fontsize=8)
    ax2.set_yscale("log")
    ax2.set_xlabel("recall@10")
    ax2.set_ylabel("queries/sec (single thread)")
    ax2.set_title("SIFT1M: throughput vs recall@10")
    ax2.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(DOCS / "recall_latency.png")
    print("wrote docs/recall_latency.png")


def plot_filter(rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    strategies = ["brute_force", "filtered_traversal", "post_filter", "auto"]
    colors = {"brute_force": "#1f77b4", "filtered_traversal": "#ff7f0e",
              "post_filter": "#2ca02c", "auto": "#d62728"}
    for strat in strategies:
        rs = sorted((r for r in rows if r["strategy"] == strat),
                    key=lambda r: float(r["selectivity"]))
        sel = [float(r["selectivity"]) for r in rs]
        lat = [float(r["p50_us"]) / 1000 for r in rs]
        rec = [float(r["recall"]) for r in rs]
        style = dict(color=colors[strat], ms=4)
        if strat == "auto":
            style.update(lw=2.5, marker="s")
        else:
            style.update(lw=1.2, marker="o", alpha=0.8)
        ax1.plot(sel, lat, label=strat, **style)
        ax2.plot(sel, rec, label=strat, **style)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("filter selectivity (fraction of vectors matching)")
    ax1.set_ylabel("p50 latency (ms)")
    ax1.set_title("SIFT1M: filtered search latency by strategy")
    ax1.legend(fontsize=8)
    ax2.set_xscale("log")
    ax2.set_xlabel("filter selectivity")
    ax2.set_ylabel("recall@10 (vs exact filtered)")
    ax2.set_ylim(0.5, 1.02)
    ax2.set_title("SIFT1M: filtered search recall by strategy")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DOCS / "filter_strategies.png")
    print("wrote docs/filter_strategies.png")


def plot_delete(rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    phases = [(r["phase"], float(r["delete_frac"])) for r in rows]
    labels = []
    for p, f in phases:
        if p == "baseline":
            labels.append("baseline")
        elif p == "after_delete":
            labels.append(f"deleted {int(f*100)}%")
        else:
            labels.append(f"rebuilt @{int(f*100)}%")
    rec = [float(r["recall"]) for r in rows]
    lat = [float(r["p50_us"]) / 1000 for r in rows]
    x = range(len(rows))
    colors = ["#1f77b4" if r["phase"] != "after_rebuild" else "#2ca02c" for r in rows]
    ax1.bar(x, rec, color=colors)
    ax1.set_xticks(list(x), labels, rotation=20)
    ax1.set_ylim(min(rec) - 0.02, 1.0)
    ax1.set_ylabel("recall@10 (vs exact over live set)")
    ax1.set_title("SIFT1M: recall under tombstone deletion")
    ax2.bar(x, lat, color=colors)
    ax2.set_xticks(list(x), labels, rotation=20)
    ax2.set_ylabel("p50 latency (ms)")
    ax2.set_title("SIFT1M: latency under tombstone deletion")
    fig.tight_layout()
    fig.savefig(DOCS / "deletion.png")
    print("wrote docs/deletion.png")


for fname, fn in [("recall_sift1m.csv", plot_recall),
                  ("filter_sift1m.csv", plot_filter),
                  ("delete_sift1m.csv", plot_delete)]:
    rows = load(fname)
    if rows:
        fn(rows)
