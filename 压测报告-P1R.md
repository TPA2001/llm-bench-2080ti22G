# P1-R 压测报告：Qwen3-8B 在 RTX 2080 Ti 22G (WSL2) 上的推理服务性能

> 实验周期：2026-11-09 ~ 2026-11-11
> 栈：vLLM 0.33.0 / torch 2.14.0+cu130 / triton 3.8.0 / WSL2 (Ubuntu, 内核 6.18.54)
> 硬件：RTX 2080 Ti 22G 魔改版 (Turing, sm_75) / 主机 32G RAM / 20 核
> 复现入口：`llm-bench/bench.py`（压测）、`plot.py` / `plot_e3.py`（画图）、`e5_kv_analysis.py`（KV 对齐）

---

## 1. 实验方法

自研压测框架 `bench.py`，关键设计：

- **流式请求**精确测 TTFT（首 token 延迟）；逐 token 时间戳推 TPOT
- **`ignore_eos` 固定输出 256 token**：各并发档输出长度一致，吞吐可比
- **真实长度分布**：60% 短问句 / 25% 中文长文 / 15% 超长文（长文控制在 2048 上下文内）
- 独立线程每 0.5s 采样显存峰值；每档先 warmup
- 产物：逐请求 `requests.csv` + 汇总 `summary.csv` + `config.json`

## 2. E0 Baseline：并发-性能曲线（AWQ，0.85 配比，24 req/档）

| 并发 | 吞吐 tok/s | TTFT p50 | TPOT 均值 | 延迟 p50 |
|---|---|---|---|---|
| 1 | 79.7 | 55ms | 12.3ms | 3.1s |
| 2 | 138.9 | 74ms | 14.2ms | 3.7s |
| 4 | 253.1 | 82ms | 15.5ms | 4.1s |
| 8 | 410.1 | 120ms | 19.1ms | 5.1s |
| **16** | **498.8（峰值）** | 176ms | 24.2ms | 6.7s |
| 32 | 452.4 ↓ | 311ms | 52.0ms | 13.6s |

**结论**：
1. **甜点并发 8-16**：16 并发吞吐 ×6.3，TPOT 仅 24ms（单请求体感流畅）
2. **32 并发 GPU 饱和**：吞吐回落 9%，TPOT 翻倍到 52ms——Turing 算力/带宽瓶颈清晰可见
3. TTFT 随并发单调恶化（55→311ms），prefill 排队效应
4. 显存全程稳定 19.5 GiB，温度无异常

产物：`results/E0_awq_baseline/`（含 curves.png 三联图）

## 3. E2 量化对比：fp16 的硬边界（负结果，但有价值）

**结论：fp16 Qwen3-8B 在本环境不可用，AWQ 量化是可行性前提而非单纯优化。**

- 理论：fp16 权重 ≈16.4 GiB；0.70×22.5G≈15.7G——加载期必 OOM（11-07 首次崩溃根因）
- 实测：0.85/0.90/eager 三种配置**三次复现**，均在权重加载 ~40%（显存流入 ~6.5G）时**整个 WSL VM 崩溃重启**，无任何 Python 报错 → 驱动级硬边界
- 附带发现：AWQ/fp16 共用 Inductor 编译缓存会损坏（`has no attribute 'triton_red_fused_...'`），需 `TORCHINDUCTOR_CACHE_DIR` 隔离

## 4. E3 扫参：max-num-seqs 决定吞吐天花板（0.70 配比，16 req/档）

| seqs | @8并发 | @16并发 | @32并发 |
|---|---|---|---|
| 吞吐 8 | 412 | 427 | 414 |
| 吞吐 16 | 355* | 582 | 575 |
| 吞吐 32 | 402 | 605 | 593 |
| TTFT p50 (ms) 8 | 197 | **4959** | **5220** |
| TTFT p50 (ms) 16 | 1430* | 234 | 251 |
| TTFT p50 (ms) 32 | 268 | 211 | 194 |

**结论**：
1. **吞吐天花板 = 准入上限**：seqs=8 锁死 ~420 tok/s；16→580、32→600，边际递减（GPU 饱和）
2. **过载转化为排队而非拖慢**：seqs=8 @32 并发 TTFT 5.2s，但 TPOT 恒定 18.6ms——准入控制把压力全给了排队请求，已准入请求体验不受影响（continuous batching 调度的直接证据）
3. **seqs=16 是本卡甜点**：TTFT 230-250ms，吞吐 575-605；32 只多换 3% 吞吐
4. *异常点：seqs16@8 那组偏低（355/1.43s），疑似冷启动+长 prompt 方差，单次采样未复验

产物：`results/E3_seqs{8,16,32}/` + `E3_seqs_sweep.png`

## 5. E5 KV Cache 理论对齐（误差 0.01%）

公式：`KV_bytes/token = 2(K+V) × layers × kv_heads × head_dim × dtype_bytes`

- Qwen3-8B (36 层/8 KV 头/128 维/fp16)：**144 KiB/token**
- 理论 68,085 tokens vs vLLM 实测 68,080 tokens（0.01% 误差，来源 9.35 GiB 显示值四舍五入）
- 最大并发 33.24x = 68,080 / 2048，精确吻合
- GQA（32→8 KV 头）省 75% KV 显存；fp8 KV cache 可使容量翻倍（并发 ~66x）

产物：`results/E5_kv_alignment.txt`

## 6. E6/E7 补充实验（11-11 晚）

### E6: fp8 KV cache —— Turing 硬边界（负结果）

`--kv-cache-dtype fp8` 启动即失败：`FP8 KV cache is not supported by the Triton attention backend on RTX 2080 Ti (compute capability 7.5); native FP8 (fp8e4nv) requires sm_89+`。

E5 的推论（fp8 KV 使并发翻倍）在本卡**无法实测验证**——Turing 缺 native fp8 算术，这是继 FA2、fp16 权重之后第三条 sm_75 硬边界。若迁移到 sm_89+（4090/40系）或 sm_80（A100, 走软件缩放路径）可复验。

### E7: Prefix caching 收益（16 并发 × 共享 ~1500 token 前缀）

| 配置 | TTFT p50 | TTFT p99 | 16 请求总耗时 | 吞吐 |
|---|---|---|---|---|
| **开启**（默认） | **404ms** | 405ms | **0.88s** | **217 tok/s** |
| 关闭 | 4910ms | 7430ms | 7.81s | 23.9 tok/s |

**结论**：共享前缀场景下 prefix caching 把 TTFT 降低 **12 倍**、总耗时降低 **8.9 倍**——16 个请求的长系统提示词只 prefill 一次，其余全部命中 KV 缓存。多轮对话/固定系统提示词/少样本提示场景必开（vLLM 默认已开，关闭场景反而少见）。

产物：`e7_prefix_test.py`（模拟多轮对话共享前缀负载）

## 7. 故障排查案例：显存碎片化完整故障链（附录素材）

时间线（11-10）：三次 VM 崩溃 → 驱动账本"幽灵占用"（实际用 1.4G 但 CUDA 只见 14.97G）→ 隔夜部分自愈（20.8G 可见）→ **物理页碎片化残留** → 12.65G 大块 KV 分配失败 → 降到 9.35G (0.70) 成功。

排查手段：`nvidia-smi` 账实对比、`dmesg` 无 OOM 记录（排除内核杀进程）、`uptime -s` 发现 VM 静默重启、CUDA `mem_get_info` 交叉验证。消费卡（GeForce）不支持 `--gpu-reset`，重启 Windows 是唯一彻底修复手段。

## 8. 工程踩坑清单

| 坑 | 解法 |
|---|---|
| fp16 大权重加载期显存不足 → OOM | 量化（AWQ）或 gpu-mem-util ≥ 权重占比 |
| WSL 直通 + 显存配比 >0.9 | 危险，触发宿主 VM 驱动级崩溃 |
| `/tmp` 被 WSL 空闲回收清空 | 日志/缓存放 `/home` |
| Inductor 缓存跨模型配置冲突 | `TORCHINDUCTOR_CACHE_DIR` 按配置隔离 |
| `pkill -f 'vllm serve'` 自匹配自杀 | `pkill -f '[v]llm serve'` |
| 重启漏设 HF_ENDPOINT 直连被墙卡死 | 模型已缓存时用 `HF_HUB_OFFLINE=1` |
| cmd.exe curl 单引号/续行符不兼容 | `\"` 转义写单行 |

## 9. 待做 / 后续优化方向

- ~~fp8 KV cache 实验~~ → E6 已验证 Turing 不支持（sm_75 硬边界），需 sm_89+ 硬件复验
- ~~Prefix caching 收益量化~~ → E7 已完成：共享前缀场景 TTFT ×12 提升
- 0.85 配比复跑 E0——需要先重启 Windows 清显存碎片
- 碎片清理后把默认配比回 0.85，KV 空间 +35%（并发余量 33→42x）
