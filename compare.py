#!/usr/bin/env python3
"""Overlay two benchmark tags (e.g., AWQ vs FP16) on the same axes."""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(tag):
    p = Path(__file__).parent / "results" / tag / "summary.csv"
    with open(p) as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["level"]))
    return rows


def main(tag_a, tag_b, label_a="A", label_b="B", out_name="compare.png"):
    ra, rb = load(tag_a), load(tag_b)
    la = [int(r["level"]) for r in ra]
    lb = [int(r["level"]) for r in rb]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    fig.suptitle(f"{label_a} vs {label_b} — Qwen3-8B on RTX 2080 Ti 22G", fontsize=13)

    specs = [
        ("throughput_tok_s", "Throughput (tok/s)", "Throughput", False),
        ("ttft_p50_s", "TTFT p50 (ms)", "TTFT p50", True),
        ("tpot_mean_ms", "TPOT mean (ms)", "TPOT", False),
    ]
    colors = {"a": "#c0392b", "b": "#2c7fb8"}
    for ax, (key, ylabel, title, scale_ms) in zip(axes, specs):
        va = [float(r[key]) * (1000 if scale_ms else 1) for r in ra]
        vb = [float(r[key]) * (1000 if scale_ms else 1) for r in rb]
        ax.plot(la, va, "o-", label=label_a, color=colors["a"], linewidth=2)
        ax.plot(lb, vb, "s-", label=label_b, color=colors["b"], linewidth=2)
        ax.set_xlabel("Concurrency")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = Path(__file__).parent / "results" / out_name
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    a, b = sys.argv[1], sys.argv[2]
    la, lb = (sys.argv[3:5] + ["A", "B"][: 2 - len(sys.argv[3:5])])[:2]
    out = sys.argv[5] if len(sys.argv) > 5 else f"compare_{a}_vs_{b}.png"
    main(a, b, la, lb, out)
