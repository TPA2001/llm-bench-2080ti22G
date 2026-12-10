#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E5: KV cache 显存理论对齐
用 Qwen3-8B 的模型配置手算 KV cache 显存/容量，与 vLLM 引擎实测日志对齐。
公式: KV_bytes_per_token = 2(K+V) * num_layers * num_kv_heads * head_dim * dtype_bytes
"""
import json, glob, os, argparse
from pathlib import Path

# ---- vLLM 实测值（从 /home/gudga/vllm_awq.log 提取）----
MEASURED = {
    "kv_mem_gib": 9.35,          # "Available KV cache memory: 9.35 GiB"
    "kv_tokens": 68080,          # "GPU KV cache size: 68,080 tokens"
    "max_concurrency": 33.24,    # "Maximum concurrency ... 33.24x"
    "max_model_len": 2048,
    "gpu_mem_util": 0.70,
    "gpu_total_mib": 22528,
}

def load_config(path=None):
    if path:
        cfgs = [path]
    else:
        cache = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
        cfgs = sorted(glob.glob(str(cache / "hub" / "models--Qwen--Qwen3-8B-AWQ" / "snapshots" / "*" / "config.json")))
    if not cfgs:
        raise FileNotFoundError("未找到 Qwen3-8B-AWQ 的 config.json，请用 --config 指定路径")
    with open(cfgs[0], encoding="utf-8") as f:
        return json.load(f)

def main():
    ap = argparse.ArgumentParser(description="KV cache 显存理论对齐（Qwen3-8B-AWQ）")
    ap.add_argument("--config", help="模型 config.json 路径（默认在 HF_HOME 缓存中查找）")
    args = ap.parse_args()
    cfg = load_config(args.config)
    layers = cfg["num_hidden_layers"]
    kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    dtype_bytes = 2  # fp16 KV cache

    per_layer = 2 * kv_heads * head_dim * dtype_bytes
    per_token = per_layer * layers

    kv_bytes = MEASURED["kv_mem_gib"] * 1024**3
    theoretical_tokens = kv_bytes / per_token
    theoretical_conc = MEASURED["kv_tokens"] / MEASURED["max_model_len"]

    # 服务总显存预算分解
    budget = MEASURED["gpu_mem_util"] * MEASURED["gpu_total_mib"]
    weight_gib = 6.0  # AWQ 4bit 权重约 6 GiB

    print("=" * 62)
    print("E5: KV cache 理论 vs 引擎实测 对齐")
    print("=" * 62)
    print(f"模型: Qwen3-8B-AWQ  layers={layers}  kv_heads={kv_heads}  head_dim={head_dim}  dtype=fp16")
    print()
    print(f"每层 KV 字节  = 2(K+V) x {kv_heads} heads x {head_dim} dim x {dtype_bytes}B = {per_layer} B")
    print(f"每 token KV   = {per_layer} x {layers} layers = {per_token} B = {per_token/1024:.0f} KiB")
    print()
    print(f"{'指标':<28}{'理论值':>14}{'vLLM 实测':>14}{'误差':>9}")
    print("-" * 62)
    print(f"{'KV cache tokens':<28}{theoretical_tokens:>14,.0f}{MEASURED['kv_tokens']:>14,}"
          f"{(theoretical_tokens-MEASURED['kv_tokens'])/MEASURED['kv_tokens']*100:>8.2f}%")
    print(f"{'最大并发 (2048/req)':<26}{theoretical_conc:>14.2f}{MEASURED['max_concurrency']:>14.2f}"
          f"{(theoretical_conc-MEASURED['max_concurrency'])/MEASURED['max_concurrency']*100:>8.2f}%")
    print()
    print("显存预算分解 (0.70 x 22528 MiB = %.0f MiB):" % budget)
    print(f"  权重 (AWQ 4bit)   ~{weight_gib:.1f} GiB")
    print(f"  KV cache           {MEASURED['kv_mem_gib']:.2f} GiB")
    print(f"  其余 (激活/CUDA图/缓冲) ~{budget/1024 - weight_gib - MEASURED['kv_mem_gib']:.2f} GiB")
    print()
    print("推论:")
    print(f"  - 每 token KV 成本 {per_token/1024:.0f} KiB => 1 GiB KV ≈ {1024**3//per_token:,} tokens")
    print(f"  - GQA (32->8 KV heads) 相对 MHA 省 {100-100*kv_heads/cfg['num_attention_heads']:.0f}% KV 显存")
    print(f"  - 若开 fp8 KV cache (1B), 同显存容量翻倍: ~{MEASURED['kv_tokens']*2:,} tokens / 并发 ~{MEASURED['max_concurrency']*2:.1f}x")

if __name__ == "__main__":
    main()
