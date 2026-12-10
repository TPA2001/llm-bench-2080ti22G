# llm-bench-2080ti22G

一颗**魔改 22G RTX 2080 Ti（Turing, sm_75）**上的 LLM 推理压测实录。

用可复现的实验回答四个问题：**能跑多快、瓶颈在哪、调度器怎么工作、硬件边界是什么**。模型为 Qwen3-8B-AWQ，推理引擎为 vLLM，环境为 WSL2。

> 实验周期：2026-11-09 ~ 2026-11-11
> 完整分析：[压测报告-P1R.md](压测报告-P1R.md) · 可发布文章：[文章草稿-知乎.md](文章草稿-知乎.md)

## 核心结论

| 实验 | 结论 | 关键数据 |
|---|---|---|
| E0 并发基线 | 甜点并发 8–16，32 并发 GPU 饱和 | 峰值 **498.8 tok/s @ 16**（×6.3 vs 并发 1）；TTFT 55→311 ms |
| E2 量化 | fp16 加载期 VM 崩溃 ×3，**AWQ 是可行性前提** | 16.4 GiB 权重 > 可用显存；0.85/0.90/eager 均复现 |
| E3 调度扫参 | **吞吐天花板 = 准入上限**；过载转排队而非拖慢已准入请求 | seqs=8 锁死 ~420 tok/s；seqs=8@32 并发 TTFT 5.2 s 但 TPOT 恒定 18.6 ms |
| E5 KV 显存 | 手推公式与引擎实测对齐 | **144 KiB/token**，68,085 vs 68,080 tokens（误差 **0.01%**），GQA 省 75% |
| E6 fp8 KV | Turing 硬边界，负结果 | sm_75 报 `FP8 KV cache is not supported`；native fp8e4nv 需 sm_89+ |
| E7 prefix caching | 共享前缀场景收益巨大 | TTFT **404 ms → 4910 ms（×12）**，总耗时 0.88 s → 7.81 s（×8.9） |

三张图直接看：[E0 并发曲线](results/E0_awq_baseline/curves.png) · [E3 扫参对比](results/E3_seqs_sweep.png)

## 环境

| 项 | 版本 / 配置 |
|---|---|
| GPU | RTX 2080 Ti 22G 魔改版（Turing, sm_75，22,528 MiB） |
| 主机 | 32 GB RAM / 20 核 / WSL2 Ubuntu（内核 6.18.54） |
| 推理引擎 | vLLM 0.33.0 |
| 深度学习栈 | torch 2.14.0+cu130 / triton 3.8.0 |
| 模型 | `Qwen/Qwen3-8B-AWQ`（AWQ 4bit，权重 ~6 GiB，`max_model_len=2048`） |
| 客户端依赖 | 见 `requirements.txt`（httpx、matplotlib） |

服务栈（vLLM / torch / triton）需在 WSL2 内按上表版本单独安装，本仓库脚本只负责发请求、采样与分析。

## 目录结构

```
.
├── README.md                    # 本文件
├── 压测报告-P1R.md               # 完整实验报告（数据、结论、故障排查）
├── 文章草稿-知乎.md              # 基于报告改写的发布稿
├── requirements.txt             # 压测客户端依赖
├── bench.py                     # E0/E3 通用压测：流式 TTFT/TPOT + 显存采样
├── plot.py                      # E0 三联图画图
├── plot_e3.py                   # E3 max-num-seqs 扫参对比图
├── compare.py                   # 任意两组 results 叠加对比
├── e5_kv_analysis.py            # E5 KV cache 显存理论对齐
├── e7_prefix_test.py            # E7 共享前缀 prefix caching 实验
└── results/
    ├── E0_awq_baseline/         # config.json / summary.csv / requests.csv / curves.png
    ├── E3_seqs{8,16,32}/        # 各配置逐请求数据与汇总
    ├── E3_seqs_sweep.png
    ├── E5_kv_alignment.txt      # 理论对齐输出
    └── E7_prefix_caching/       # E7 汇总（从实验输出整理）
```

## 复现步骤

### 1. 安装客户端依赖（WSL2 内）

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 启动 vLLM 服务

E0 基线（`gpu-memory-utilization 0.85`）：

```bash
export HF_ENDPOINT=https://hf-mirror.com
vllm serve Qwen/Qwen3-8B-AWQ \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.85 \
  --port 8000
```

E3/E5 使用 `0.70`；扫参时额外切换 `--max-num-seqs 8|16|32`。E7 关闭缓存时加 `--no-enable-prefix-caching`。

> 模型已缓存后可设 `HF_HUB_OFFLINE=1` 避免网络卡死。日志和缓存不要放 `/tmp`（WSL 空闲时会回收）。

### 3. 跑压测与画图

```bash
# E0：并发 1/2/4/8/16/32，每档 24 请求，固定输出 256 token
python bench.py --levels 1,2,4,8,16,32 --requests 24 --max-tokens 256 --tag E0_awq_baseline
python plot.py E0_awq_baseline

# E3：分别以 max-num-seqs=8/16/32 重启服务后执行
python bench.py --levels 8,16,32 --requests 16 --tag E3_seqs8   # 换成 seqs16 / seqs32
python plot_e3.py

# E5：KV 显存理论对齐（需本地 HF 缓存，或用 --config 指定 config.json）
python e5_kv_analysis.py

# E7：共享约 1500 token 前缀，16 并发
python e7_prefix_test.py --tag E7_prefix_on    # 关缓存对比时加 --no-enable-prefix-caching 重启服务
python e7_prefix_test.py --tag E7_prefix_off
```

产物统一写入 `results/<tag>/`：`requests.csv`（逐请求）、`summary.csv`（每并发档汇总）、`config.json`（实验配置）。

## 方法说明

- **流式请求**精确测量 TTFT；逐 token 时间戳推算 TPOT
- `ignore_eos=True` + 固定输出 256 token，保证各并发档吞吐可比
- 真实长度分布：60% 短问句 / 25% 中文长文 / 15% 超长文（≤2048 上下文）
- 独立线程每 0.5 s 采样 `nvidia-smi` 显存峰值；每档先 warmup

## 工程踩坑速查

| 坑 | 解法 |
|---|---|
| fp16 大权重加载期 OOM / VM 崩溃 | 用 AWQ 量化，或提高 gpu-mem-util 至权重占比以上（本卡 WSL2 下 >0.9 危险） |
| Inductor 编译缓存跨配置冲突 | `TORCHINDUCTOR_CACHE_DIR` 按配置隔离 |
| `pkill -f 'vllm serve'` 自匹配自杀 | `pkill -f '[v]llm serve'` |
| 大块 KV 分配失败（物理页碎片化） | 消费卡无 `--gpu-reset`，重启 Windows 清显存碎片 |
| curl 在 cmd.exe 下单引号/续行符不兼容 | 写单行 + `\"` 转义，或用 WSL bash |

完整故障链与三条 Turing 硬边界见[报告第 7–8 节](压测报告-P1R.md)。

## 数据说明

`results/` 中的 CSV/JSON/PNG 为 2026-11-09 ~ 11-11 在真实硬件上采集并整理的结果；E7 汇总取自实验输出。报告内的 E2/E6 为负结果，仅保留文字结论与复现命令说明。本仓库不含模型权重。
