#!/usr/bin/env python3
"""Plot throughput / TTFT / TPOT curves from benchmark summary.csv."""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_summary(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def numeric(rows, key):
    return [float(r[key]) for r in rows]


def main(tag="E0_awq_baseline"):
    base = Path(__file__).parent / "results" / tag
    rows = load_summary(base / "summary.csv")
    rows.sort(key=lambda r: int(r["level"]))
    levels = [int(r["level"]) for r in rows]
    thr = numeric(rows, "throughput_tok_s")
    ttft50 = [x * 1000 for x in numeric(rows, "ttft_p50_s")]
    ttft99 = [x * 1000 for x in numeric(rows, "ttft_p99_s")]
    tpot = numeric(rows, "tpot_mean_ms")
    vram = rows[0].get("vram_peak_mib", "")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    fig.suptitle(f"E0 Baseline — Qwen3-8B-AWQ on RTX 2080 Ti 22G (VRAM peak {vram} MiB)", fontsize=13)

    ax = axes[0]
    ax.plot(levels, thr, "o-", color="#c0392b", linewidth=2)
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("Throughput (tok/s)")
    ax.set_title("Throughput vs Concurrency")
    ax.grid(True, alpha=0.3)
    peak_i = thr.index(max(thr))
    ax.annotate(f"peak {max(thr):.0f} tok/s @ {levels[peak_i]}",
                xy=(levels[peak_i], max(thr)),
                xytext=(levels[peak_i] * 0.45, max(thr) * 0.85),
                arrowprops=dict(arrowstyle="->", color="#555"))

    ax = axes[1]
    ax.plot(levels, ttft50, "o-", label="TTFT p50", color="#2c7fb8", linewidth=2)
    ax.plot(levels, ttft99, "s--", label="TTFT p99", color="#7fcdbb", linewidth=1.5)
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("TTFT (ms)")
    ax.set_title("Time To First Token")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(levels, tpot, "o-", color="#e6550d", linewidth=2)
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("TPOT mean (ms)")
    ax.set_title("Time Per Output Token")
    ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = base / "curves.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "E0_awq_baseline")
