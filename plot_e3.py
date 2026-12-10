#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E3: max-num-seqs sweep comparison — throughput & TTFT vs concurrency."""
import csv, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TAGS = [("E3_seqs8", "max_num_seqs=8"), ("E3_seqs16", "max_num_seqs=16"), ("E3_seqs32", "max_num_seqs=32")]
COLORS = ["#e74c3c", "#f39c12", "#2980b9"]

def load(tag):
    path = os.path.join(RESULTS, tag, "summary.csv")
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "level": int(r["level"]),
                "thr": float(r["throughput_tok_s"]),
                "ttft_p50": float(r["ttft_p50_s"]) * 1000,
                "tpot": float(r["tpot_mean_ms"]),
            })
    rows.sort(key=lambda x: x["level"])
    return rows

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

for i, (tag, label) in enumerate(TAGS):
    data = load(tag)
    x = [d["level"] for d in data]
    for ax, key, ylab in [(axes[0], "thr", "Throughput (tok/s)"),
                          (axes[1], "ttft_p50", "TTFT p50 (ms)"),
                          (axes[2], "tpot", "TPOT mean (ms)")]:
        ax.plot(x, [d[key] for d in data], marker="o", linewidth=2,
                color=COLORS[i], label=label)

titles = ["Throughput vs Concurrency", "TTFT p50 vs Concurrency", "TPOT vs Concurrency"]
for ax, t in zip(axes, titles):
    ax.set_title(t, fontsize=12)
    ax.set_xlabel("Concurrency")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
axes[0].set_ylabel("tok/s")
axes[1].set_ylabel("ms")
axes[2].set_ylabel("ms")

fig.suptitle("E3: max-num-seqs sweep (Qwen3-8B-AWQ, gpu-mem 0.70, 16 req/level, 256 out tokens)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.93])
out = os.path.join(RESULTS, "E3_seqs_sweep.png")
fig.savefig(out, dpi=150)
print("saved:", out)

# also print a merged markdown-friendly table
print("\n| seqs | level | thr tok/s | TTFT p50 ms | TPOT ms |")
print("|---|---|---|---|---|")
for tag, label in TAGS:
    for d in load(tag):
        print(f"| {label.split('=')[1]} | {d['level']} | {d['thr']:.1f} | {d['ttft_p50']:.0f} | {d['tpot']:.1f} |")
