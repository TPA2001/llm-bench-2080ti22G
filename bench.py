#!/usr/bin/env python3
"""
LLM serving benchmark for vLLM (E0 baseline).

Measures per-request TTFT / TPOT / latency and aggregate throughput
across concurrency levels, with GPU memory peak sampling.

Usage (inside WSL venv):
    python bench.py --levels 1,2,4,8,16,32 --requests 24 --max-tokens 256 \
        --tag E0_awq_baseline
"""

import argparse
import asyncio
import csv
import json
import statistics
import subprocess
import threading
import time
from pathlib import Path

import httpx

BASE_URL = "http://localhost:8000"
MODEL = "Qwen/Qwen3-8B-AWQ"

# ---------------------------------------------------------------------------
# Dataset: realistic mixed-length Chinese prompts
# ---------------------------------------------------------------------------

SHORT_QUESTIONS = [
    "什么是KV Cache？",
    "简单解释一下TCP三次握手。",
    "Python的GIL是什么？",
    "冒泡排序的时间复杂度是多少？",
    "什么是傅里叶变换？",
    "HTTP和HTTPS的区别是什么？",
    "解释一下什么是数据库索引。",
    "什么是操作系统的虚拟内存？",
    "简单介绍RESTful API设计原则。",
    "什么是机器学习中的过拟合？",
    "Git rebase和merge的区别？",
    "解释一下线程和进程的区别。",
    "什么是Docker容器？",
    "简单解释反向传播算法。",
    "什么是哈希表？碰撞怎么处理？",
    "TCP和UDP的区别是什么？",
    "什么是编译原理中的词法分析？",
    "解释CSS盒模型。",
    "什么是GraphQL？",
    "解释一下Raft共识算法的核心思想。",
]

FILLER = (
    "大语言模型的推理过程分为预填充和解码两个阶段。预填充阶段一次性处理整段输入，"
    "计算密集，决定首token延迟；解码阶段逐token生成，访存密集，决定吐字速度。"
    "KV缓存把注意力机制中的历史键值对保存下来，避免每生成一个token就重算整段上下文，"
    "将解码复杂度从序列长度的平方降为线性，但代价是显存占用随上下文长度线性增长。"
    "连续批处理允许请求随时加入和退出批次，而不必等待整批请求完成，"
    "显著提高了GPU利用率。分页注意力把KV缓存切分成固定大小的块，"
    "通过逻辑块到物理块的映射消除内部碎片和外部碎片。"
)

TEMPLATE_LONG = (
    "请阅读以下背景材料，然后回答问题。\n\n背景材料：{filler}\n\n"
    "问题：{question}\n请基于材料简要回答。"
)


def build_prompts(n: int, seed: int = 42):
    """Mixed distribution: ~60% short, ~25% medium, ~15% long."""
    import random

    rng = random.Random(seed)
    prompts = []
    for i in range(n):
        r = rng.random()
        q = SHORT_QUESTIONS[(i * 7 + 3) % len(SHORT_QUESTIONS)]
        if r < 0.60:
            prompts.append(q)
        elif r < 0.85:
            prompts.append(TEMPLATE_LONG.format(filler=FILLER * rng.randint(3, 6), question=q))
        else:
            prompts.append(TEMPLATE_LONG.format(filler=FILLER * rng.randint(8, 11), question=q))
    return prompts


# ---------------------------------------------------------------------------
# GPU memory sampler
# ---------------------------------------------------------------------------


class VramSampler:
    def __init__(self, interval=0.5):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                ).stdout.strip().splitlines()[0]
                self.samples.append((time.time(), int(out)))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=3)
        if self.samples:
            peak = max(m for _, m in self.samples)
            return {"vram_peak_mib": peak, "vram_samples": len(self.samples)}
        return {"vram_peak_mib": None, "vram_samples": 0}


# ---------------------------------------------------------------------------
# Benchmark core
# ---------------------------------------------------------------------------


async def one_request(client, prompt, max_tokens, out_rows, level, idx):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "ignore_eos": True,
        "stream": True,
    }
    t_send = time.perf_counter()
    ttft = None
    n_chunks = 0
    try:
        async with client.stream("POST", "/v1/chat/completions", json=body) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                n_chunks += 1
                if ttft is None:
                    ttft = time.perf_counter() - t_send
        t_end = time.perf_counter()
        latency = t_end - t_send
        # non-streaming call for usage is wasteful; estimate output tokens from
        # chunks (each chunk = 1 token for vLLM streaming) — but be exact instead:
        out_rows.append({
            "level": level, "idx": idx, "ttft_s": round(ttft, 4),
            "latency_s": round(latency, 4),
            "output_tokens": n_chunks,
            "tpot_ms": round((latency - ttft) / max(n_chunks - 1, 1) * 1000, 2),
            "error": "",
        })
    except Exception as e:
        out_rows.append({
            "level": level, "idx": idx, "ttft_s": None, "latency_s": None,
            "output_tokens": 0, "tpot_ms": None, "error": str(e)[:200],
        })


async def run_level(client, prompts, level, max_tokens, out_rows):
    sem = asyncio.Semaphore(level)

    async def bounded(i, p):
        async with sem:
            await one_request(client, p, max_tokens, out_rows, level, i)

    t0 = time.perf_counter()
    await asyncio.gather(*(bounded(i, p) for i, p in enumerate(prompts)))
    wall = time.perf_counter() - t0
    return wall


def summarize(rows, level, wall):
    lv = [r for r in rows if r["level"] == level and not r["error"]]
    errs = [r for r in rows if r["level"] == level and r["error"]]
    if not lv:
        return {"level": level, "errors": len(errs)}
    ttfts = sorted(r["ttft_s"] for r in lv)
    lats = sorted(r["latency_s"] for r in lv)
    total_out = sum(r["output_tokens"] for r in lv)

    def pct(sorted_list, p):
        k = max(0, min(len(sorted_list) - 1, int(round(p / 100 * (len(sorted_list) - 1)))))
        return sorted_list[k]

    return {
        "level": level,
        "n_req": len(lv),
        "errors": len(errs),
        "wall_s": round(wall, 2),
        "throughput_tok_s": round(total_out / wall, 1),
        "req_per_s": round(len(lv) / wall, 3),
        "ttft_p50_s": round(pct(ttfts, 50), 4),
        "ttft_p99_s": round(pct(ttfts, 99), 4),
        "lat_p50_s": round(pct(lats, 50), 4),
        "lat_p99_s": round(pct(lats, 99), 4),
        "tpot_mean_ms": round(statistics.mean(r["tpot_ms"] for r in lv), 2),
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="1,2,4,8,16,32")
    ap.add_argument("--requests", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--tag", default="E0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    levels = [int(x) for x in args.levels.split(",")]

    out_dir = Path(__file__).parent / "results" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts_all = build_prompts(args.requests, seed=args.seed)

    vram = VramSampler()
    vram.start()

    rows = []
    summaries = []
    async with httpx.AsyncClient(
        base_url=BASE_URL, timeout=httpx.Timeout(connect=10, read=600, write=60, pool=600)
    ) as client:
        # warmup
        for p in prompts_all[:2]:
            await one_request(client, p, 32, rows, 0, -1)
        rows = [r for r in rows if r["level"] != 0]
        print(f"warmup done, starting levels: {levels}", flush=True)

        for lv in levels:
            wall = await run_level(client, prompts_all, lv, args.max_tokens, rows)
            s = summarize(rows, lv, wall)
            summaries.append(s)
            print(json.dumps(s, ensure_ascii=False), flush=True)

    vram_info = vram.stop()

    # write per-request csv
    with open(out_dir / "requests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["level", "idx", "ttft_s", "latency_s",
                                          "output_tokens", "tpot_ms", "error"])
        w.writeheader()
        w.writerows(rows)

    # write summary
    for s in summaries:
        s.update(vram_info)
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        w.writeheader()
        w.writerows(summaries)
    with open(out_dir / "config.json", "w") as f:
        json.dump({
            "model": MODEL, "levels": levels, "requests_per_level": args.requests,
            "max_tokens": args.max_tokens, "ignore_eos": True,
            "distribution": "60% short / 25% medium / 15% long",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, f, ensure_ascii=False, indent=2)

    print(f"\nresults saved to {out_dir}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
