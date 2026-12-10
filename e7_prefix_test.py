#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E7: Prefix caching 收益实验
16 个并发请求共享同一段长前缀（多轮对话/系统提示词场景的模拟），
对比 prefix caching 开/关时的 TTFT 与吞吐。
用法: python e7_prefix_test.py --tag E7_prefix_on
"""
import argparse, asyncio, json, time
import httpx

API = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "Qwen/Qwen3-8B-AWQ"

FILLER = ("这是一段用于填充的背景资料，描述某个虚构项目的需求与约束。" * 60)  # ~1500 tokens
QUESTIONS = [f"根据上面的资料，用不超过30字总结第{i}个关键要点。" for i in range(1, 17)]

async def one_request(client, q, results, idx):
    t0 = time.perf_counter()
    ttft = None
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": FILLER + "\n\n" + q}],
        "max_tokens": 64,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    ntok = 0
    async with client.stream("POST", API, json=body) as r:
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            delta = json.loads(line[6:])
            if not ttft and delta["choices"][0]["delta"].get("content"):
                ttft = time.perf_counter() - t0
            ntok += 1
    lat = time.perf_counter() - t0
    results[idx] = {"ttft": ttft, "lat": lat, "ntok": ntok}

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    async with httpx.AsyncClient(timeout=180) as client:
        # 先发 1 个相同前缀的预热请求，让 prefix caching 建立缓存（关缓存时无影响）
        await one_request(client, QUESTIONS[0], {}, 0)
        results = [None] * len(QUESTIONS)
        t0 = time.perf_counter()
        await asyncio.gather(*[one_request(client, q, results, i) for i, q in enumerate(QUESTIONS)])
        wall = time.perf_counter() - t0

    ttfts = sorted(r["ttft"] for r in results)
    toks = sum(r["ntok"] for r in results)
    print(json.dumps({
        "tag": args.tag,
        "n_req": len(QUESTIONS),
        "shared_prefix_chars": len(FILLER),
        "ttft_p50_ms": round(ttfts[len(ttfts)//2] * 1000, 1),
        "ttft_p99_ms": round(ttfts[-1] * 1000, 1),
        "wall_s": round(wall, 2),
        "throughput_tok_s": round(toks / wall, 1),
        "errors": sum(1 for r in results if r["ntok"] == 0),
    }, ensure_ascii=False))

if __name__ == "__main__":
    asyncio.run(main())
