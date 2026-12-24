# 实验记录（按次总结）

本文件按 7 次记录（6 次 QDC 真机实验 + 1 次离线复盘，2026-12-22 ~ 2026-12-24）逐次整理：每次做了什么、关键数据、结论，以及对应的数据与脚本链接。所有原始数据都在本仓库的 `results/` 下（相对路径以 `reports/` 为基准）。

| 会话 | 时间 | QDC 会话 | 主题 |
|---|---|---|---|
| [第 1 次](#s1) | 2026-12-22 12:00–17:00 | sa1142216（第 1 次会话） | 基线、首字延迟、逐算子拆解与改进方向评估 |
| [第 2 次](#s2) | 2026-12-22 22:00 – 12-23 00:30 | sa1143615（第 2 次会话） | 稀疏 FA 落地——图级按行拆分与 HTP 内核逐行回退 |
| [第 3 次](#s3) | 2026-12-23 12:20–14:25 | sa1145106（第 3 次会话） | 稀疏 FA 严格 A/B、草稿宽度扫描、DDTree 与宽度自适应 |
| [第 4 次](#s4) | 2026-12-23 15:40–19:00 | sa1145106（第 3 次会话续） | MoE 槽位读盘深挖、decode-split 与 lookahead 自适应的发现 |
| [第 5 次](#s5) | 2026-12-23 19:42–21:00 | sa1146107（第 4 次会话，新设备） | 修复 lookahead 判据并完成最终真机 A/B（PR 改动） |
| [第 6 次](#s6) | 2026-12-23 22:36–23:30 | sa1146107（第 4 次会话续） | 六档细粒度性能监控——把随上下文变长的操作找全 |
| [第 7 次](#s7) | 2026-12-24 00:40–02:00 | 无（离线分析，未连真机） | 离线复盘——FA 稀疏回退、块级 top-k 失效与降温暂停 |
| [第 8 次](#s8) | 2026-12-24 16:27–17:50 | sa1148128（第 5 次会话，SM8850 / HTP v81） | SM8850 真机验证——FA 对半重试小幅有效，块级 top-k 否决 |

<a id="s1"></a>

## 第 1 次：基线、首字延迟、逐算子拆解与改进方向评估

- **时间**：2026-12-22 12:00–17:00
- **会话**：sa1142216（第 1 次会话）
- **目标**：建立 1K–32K 的 Qwen4-35B-A3B Q2_K 真机基线，定位长上下文 Decode 掉速的来源，并筛出值得深入的方向。

### 做了什么
1. 在 x86_64 上用 v0.8 工具链镜像（Hexagon SDK 6.7）交叉编译 MobiInfer v0.5.7（只编 v79/v81/v85、关 OpenCL）；遇到 v0.7/SDK 6.6 编不过 v85 HVX intrinsic、v85 HAP 探针与 NDK r29 不兼容两个坑，均绕过后得到可用 `llama-server`。
2. 把 24 GB 模型（主模型 13.2 GB + 40 层外置专家 10.57 GB + DFlash2 草稿 328 MB + mmproj）传到手机，44 个文件 SHA256 与官方清单逐一校验一致。
3. 固定运行配置（HTP0、-ngl 99、-fa on、greedy、DFlash2 `n_max=5`、MoE 窗口/预读/线程参数按 App 默认固化），构造 6 档提示（945 / 1991 / 4090 / 7937 / 15983 / 33727 tokens）。
4. 测基线：每档 1 次预热 + 多次重复；另用流式请求测 1K/2K/4K 首字延迟。
5. 用引擎自带 `GGML_HEXAGON_PROFILE=1` 在每个 HTP 算子前后读硬件计时器，抓 1K/2K/4K/16K/32K 五档逐算子 trace；按算子名归类为 MoE / Dense / GDN / Full-Attn / QSA / Hadamard。
6. 分析 `FLASH_ATTN_EXT` 的张量维度，确认 QSA top-k 只写 `-inf` mask、KV 扫描长度没有缩短。
7. 撰写完整报告、实验方法、简版报告，并搭建本成果仓库与 GitHub Pages。

### 关键数据

**六档基线（v2 中位数）**

| 输入 | 实测 tokens | 首字延迟 | Prefill | Decode | 每 verify 步 |
|---|---|---|---|---|---|
| ~1K | 945 | 2.10 s | 783 tok/s | 30.6 tok/s | 74.7 ms |
| ~2K | 1991 | 3.34 s | 831 tok/s | 32.0 tok/s | 77.0 ms |
| ~4K | 4090 | 5.97 s | 846 tok/s | 27.5 tok/s | 80.3 ms |
| ~8K | 7937 | — | 804 tok/s | 29.6 tok/s | 79.0 ms |
| ~16K | 15983 | — | 714 tok/s | 24.6 tok/s | 88.2 ms |
| ~32K | 33727 | — | 521 tok/s | 24.4 tok/s | 109.5 ms（稳态约 89） |


**每 decode 步的 HTP 算子耗时（ms/步）**

| 环节 | 约 1K | 约 32K | 变化 |
|---|---|---|---|
| MoE 专家计算 | 13.60 | 13.73 | +0.13 |
| Dense / HC / Norm | 29.17 | 28.71 | −0.46 |
| GDN 线性注意力 | 4.66 | 4.49 | −0.17 |
| Full-Attention（KV 扫描） | 1.51 | 15.45 | +13.94 |
| QSA indexer / top-k / mask | 0.55 | 4.42 | +3.87 |
| Q8 KV Hadamard | 0 | 0.27 | +0.27 |
| DSP 合计 | 49.49 | 67.07 | +17.58 |

### 结论
- Decode 随上下文的增量几乎全部来自全注意力 KV 扫描和 QSA indexer；MoE、GDN、Dense 基本不随长度变化。
- 根因：QSA 每步只选 2048 个位置，但 `FLASH_ATTN_EXT` 仍扫描完整的 33792 个 KV（32K 时约 350.6 MiB/步），已到带宽级瓶颈；KV 总量仅 394.5 MiB，不是容量问题。
- 提出 QSA 块稀疏 KV 访问方向（当时测算是 32K 约 +16%）；下一轮用实验验证。

### 数据
- [六档基线原始记录](../results/baseline_v2.jsonl)
- [首字延迟流式记录](../results/ttft_v2.jsonl)
- [汇总表](../results/summary_baseline_v2.csv)
- [每步耗时拆解表](../results/profile_breakdown.csv)
- [注意力随长度变化](../results/attention_scaling.csv)
- [逐算子 trace（5 档压缩）](../results/traces/)
- [服务端日志（12 份）](../results/logs/)
- [44 个模型文件校验](../results/integrity/)

### 脚本
- [make_prompts_v2.py](../experiments/make_prompts_v2.py)
- [bench_v2.py](../experiments/bench_v2.py)
- [measure_ttft_v2.py](../experiments/measure_ttft_v2.py)
- [analyze_v2.py](../experiments/analyze_v2.py)
- [project_qsa.py](../experiments/project_qsa.py)
- [run_qwen4_server.sh](../experiments/run_qwen4_server.sh)
- [构建补丁 v057_build_cmake.patch](../experiments/v057_build_cmake.patch)

### 图
- [fig1_baseline.png](../results/figures/fig1_baseline.png) — 基线速度随上下文长度变化
- [fig2_step_breakdown.png](../results/figures/fig2_step_breakdown.png) — 每步 HPA 算子拆解
- [fig3_attention_scaling.png](../results/figures/fig3_attention_scaling.png) — 注意力 KV 扫描与 QSA 开销
- [fig4_acceptance_vs_step.png](../results/figures/fig4_acceptance_vs_step.png) — 接受率与步耗

### 相关报告
- [完整实验报告](report.html)
- [简版报告](plain-report.html)
- [实验方法与原理](experiment-method.html)

<a id="s2"></a>

## 第 2 次：稀疏 FA 落地——图级按行拆分与 HTP 内核逐行回退

- **时间**：2026-12-22 22:00 – 12-23 00:30
- **会话**：sa1143615（第 2 次会话）
- **目标**：按第 1 次的方向做 QSA 稀疏注意力：让 FA 只算被选中的 KV，看端到端能快多少。

### 做了什么
1. 图级尝试：在 `src/models/qwen4exp.cpp` 里把 verify 的 6 行 query 拆成 6 次单行 FA（新开关 `LLAMA_Q4_QSA_ROW_FA=1`，默认关）；行数 >8 的 prefill 会崩，故限制 `top_k->ne[1] <= 8`。
2. 内核尝试：在 `ggml/src/ggml-hexagon/htp/flash-attn-ops.c` 中，当 HMX FA 的多行 mask 稀疏压缩不满足（超过 VTCM mask 缓冲）时在内核里逐行重试（≤8 行）。
3. 构建带新内核的 v85 skel 与实验版运行包，在 32K 下用 profile 模式对比 FA 算子耗时。
4. 发现新内核让 FA 从 15.5 ms/步降到 8.6 ms/步（−44%），但端到端是否受益要看整步耗时；这一轮设备负载已经在 48 左右，整步波动大。

### 关键数据

**32K 稀疏 FA 算子级与端到端（第 2 次会话 初测）**

| 配置 | FA ms/步 | DSP 合计 ms/步 | 端到端 ms/步（两次） |
|---|---|---|---|
| 基线（稀疏关） | 15.47 | 68.3 | 95.3 / 112.5 |
| 图级按行拆分 | 10.52 | 63.3 | 98.4 / 106.8 |
| 内核逐行回退 | 8.63 | 61.4 | 91.3 / 90.8（噪声大，待复核） |

### 结论
- 机制成立：稀疏路径确实能把 FA 算子的时间降下来。
- 图级拆分虽然 FA −32%，但多出约 50 次 HTP 调用，端到端基本持平；内核版初测看似 +4~5% 但设备负载高、输出 md5 不稳定，必须固定草稿宽度再做严格 A/B。

### 数据
- [图级拆分 off trace](../results/traces/prof_sparse_off.txt.gz)
- [图级拆分 on trace](../results/traces/prof_sparse_on.txt.gz)
- [内核逐行回退 trace](../results/traces/prof_sparse_kernel.txt.gz)
- [源码改动（未提交上游）](../results/followup_2026-12-23/code_changes.patch)
- [源码改动说明](../results/followup_2026-12-23/PROGRESS.md)
- [过程记录](../results/followup_2026-12-23/PROGRESS.md)

<a id="s3"></a>

## 第 3 次：稀疏 FA 严格 A/B、草稿宽度扫描、DDTree 与宽度自适应

- **时间**：2026-12-23 12:20–14:25
- **会话**：sa1145106（第 3 次会话）
- **目标**：给稀疏 FA 一个干净的裁定；同时扫描投机解码的草稿宽度并测试树状验证（DDTree），寻找真正能提高每步产出的策略。

### 做了什么
1. 严格 A/B：固定 `n_max=5`（每步 6 行验证）、关闭宽度自适应（`LLAMA_SPEC_ADAPTIVE=0`、`LLAMA_SPEC_IO_ADAPTIVE=0`），旧/新 v85 内核交错各 2 次；发现新内核输出有 1 个 token 不同，补做 2K 对照（不触发稀疏路径，新旧完全一致），定位为稀疏路径浮点归约顺序，不是内存写坏。
2. 4K 下扫描 `n_max=3,4,5,6,8`（链式）；发现 `n_max≥6` 后步耗翻倍、产出不增，6 行是快路径上限。
3. 测试 `--spec-ddtree` 树状验证（每步仍限 6–8 行），在 4K/16K/32K 做交错 A/B；32K 三轮均显著。
4. 补测 `LLAMA_SPEC_ADAPTIVE=1`（按接受率自适应缩放松草稿宽度，默认关）：4K +13.7%、32K +3.4%，与 DDTree 正交但弱得多。
5. 把结果写回报告 §7，并提交到本仓库。

### 关键数据

**稀疏 FA 严格 A/B（32K，固定 n_max=5，旧/新内核各 2 次）**

| 内核 | 每步 ms（2 次） | 输出 md5 / 长度 | draft_n / accepted |
|---|---|---|---|
| 旧 v85 | 94.3 / 95.4 | 004f… / 521 | 228 / 80 |
| 新 v85 | 101.5 / 88.9 | b56f… / 526 | 231 / 80 |


**4K 链式 n_max 扫描（自适应关）**

| n_max（验证行数） | 每步 tokens | 接受率 | 每步 ms | Decode tok/s |
|---|---|---|---|---|
| 3 | 2.29 | 44.4% | 74.9 | 30.8 |
| 4 | 2.29 | 33.0% | 86.5 | 26.8 |
| 5 | 2.25 | 25.4% | 83.4 | 26.9 |
| 6 | 2.17 | 20.5% | 154.2 | 14.1 |
| 8 | 2.29 | 18.8% | 197.0 | 11.6 |


**DDTree vs 链式（交错 A/B，自适应关）**

| 上下文 | 配置 | 每步 tokens | 接受率 | 每步 ms | Decode tok/s |
|---|---|---|---|---|---|
| 4K | 链式 n5 | 2.25–2.29 | 25% | 83.8 | 26.9 |
| 4K | DDTree n8 | 2.78 | 37.3% | 85.7–99.3 | 28.0–32.5 |
| 16K | 链式 n5 | 2.03 | 21.2% | 90.9 | 22.4 |
| 16K | DDTree n8 | 2.00 | 21.2% | 87.9 | 22.8 |
| 32K | 链式 n5 | 2.67 | 34.6% | 89.7 | 29.7 |
| 32K | DDTree n8 | 4.00 | 62.3% | 97.6 | 41.0 |
| 32K（App 默认自适应） | 链式 n5 | 2.67 | 34.6% | 93.0 | 28.7 |
| 32K（App 默认自适应） | DDTree n8 | 4.00 | 62.3% | 98.1 | 40.8 |


**宽度自适应 `LLAMA_SPEC_ADAPTIVE=1`（各 2 轮中位）**

| 上下文 | 配置 | 每步 tokens | 接受率 | 每步 ms | Decode tok/s |
|---|---|---|---|---|---|
| 32K | 仅 io-adaptive（默认） | 2.72 | 36.0% | 95.4 | 28.6 |
| 32K | 宽度自适应开 | 2.42 | 45.5% | 81.6 | 29.6 |
| 32K | DDTree n8 + 宽度自适应 | 4.00 | 62.3% | 100.3 | 39.9 |
| 4K | 仅 io-adaptive（默认） | 2.27 | 26.4% | 84.3 | 26.9 |
| 4K | 宽度自适应开 | 2.25 | 38.6% | 73.6 | 30.6 |
| 4K | DDTree n8 + 宽度自适应 | 2.33 | 37.8% | 78.5 | 29.7 |

### 结论
- 稀疏 FA：算子上确实快（15.5→8.6 ms/步），但端到端收益不显著，且 greedily 翻转 1 个 token。不作为主路线，代码与数据留档。
- n_max 不能靠加宽：>6 行步耗翻倍，产出不增。
- DDTree 是这一轮唯一两位数收益：32K 每步产出 2.67→4.00 token，Decode +38%（App 默认 +42%）；代价是输出序列与链式不同（解码策略变化，非逐 token 等价）以及 16K 持平。

### 数据
- [稀疏 FA A/B jsonl](../results/followup_2026-12-23/ab_kernel_results.jsonl)
- [4K n_max 扫描](../results/followup_2026-12-23/sweep_4k_nmax.jsonl)
- [4K DDTree](../results/followup_2026-12-23/sweep_4k_ddtree.jsonl)
- [16K DDTree](../results/followup_2026-12-23/ab_ddtree_16k.jsonl)
- [32K DDTree](../results/followup_2026-12-23/ab_ddtree_32k.jsonl)
- [32K 自适应 DDTree](../results/followup_2026-12-23/ab_adapt_32k.jsonl)
- [宽度自适应 4K](../results/followup_2026-12-23/ab_adaptwidth_4k.jsonl)
- [宽度自适应 32K](../results/followup_2026-12-23/ab_adaptwidth_32k.jsonl)
- [DDTree 汇总表](../results/followup_2026-12-23/ddtree_summary.csv)
- [宽度自适应汇总表](../results/followup_2026-12-23/adaptwidth_summary.csv)

### 脚本
- [ab_kernel.py](../experiments/ab_kernel.py)
- [spec_sweep.py](../experiments/spec_sweep.py)
- [ab_ddtree.py](../experiments/ab_ddtree.py)
- [ab_adapt.py](../experiments/ab_adapt.py)
- [ab_adaptwidth.py](../experiments/ab_adaptwidth.py)
- [check_text.py](../experiments/check_text.py)

### 图
- [fig5_ddtree.png](../results/figures/fig5_ddtree.png) — DDTree vs 链式：32K/16K/4K 的 Decode 速度与每步产出

### 相关报告
- [§7.1–7.4 详细表格](report.html)

<a id="s4"></a>

## 第 4 次：MoE 槽位读盘深挖、decode-split 与 lookahead 自适应的发现

- **时间**：2026-12-23 15:40–19:00
- **会话**：sa1145106（第 3 次会话续）
- **目标**：DDTree 之后重新逐行解析 MoE 日志，找下一个瓶颈：32K 下每步还有 10–20 ms 不在 DSP 上。

### 做了什么
1. 解析 4K/16K/32K 的逐步 MoE 日志（`LLAMA_MOE_LOG_EVERY_STEP=1`）：32K 每步约 41 次专家 miss，`pmgmt`（槽位安装总时间）约 21–23 ms，其中 `install ≈ pmgmt ≈ pread_wall`，且 `pread_sum` 是它们的 4–5 倍（8 线程读取的实际并发度只有约 4–5）。
2. 尝试 `LLAMA_MOE_DECODE_WINDOW=252`（窗口 236→252，chunk slots 60→64）：miss 45.8→39.5，但 `pmgmt` 不降、端到端持平（110.8 vs 110.0 ms）。
3. 尝试强制 `LLAMA_MOE_DECODE_SPLIT_OVERLAP=1`：W=236 下 92% 常驻，auto 不启用；强制后略慢且输出变化，放弃。
4. A/B 调参 `LLAMA_MOE_IO_THREADS`、`LLAMA_MOE_IO_ZEROCOPY_DIRECT=0`、`LLAMA_MOE_O_DIRECT=0`、`LLAMA_MOE_IO_CHUNK_STEAL=2`：均无稳定收益。
5. 发现自适应 lookahead 控制器在 `pf_hit=35–59%` 时仍会把预取深度 4→0，且之后基本不再回升；日志里降档点的 `pf_hit` 为 45.9–59.3%。关闭自适应（`LLAMA_MOE_LOOKAHEAD_ADAPTIVE=0`，相当于深度 4 常开）做 4K/16K/32K 交错 A/B：32K +4.4%、4K 最高 +17%、16K 持平；再试 `PREFETCH_DEPTH=8` + W=232 无增益。
6. 定位到代码：`src/llama-moe-adaptive-prefetch.h` 用 `pf_used / unique_experts < 1.5%` 判断预取可省，而深度 K=4 的预取器每层只能覆盖 4/29 个专家，这个比例结构上只有 ~1%。
7. 会话在 19:00 左右被远端断开，这一轮只做到根因定位与对照实验，补丁还没写。

### 关键数据

**逐上下文 lookahead 对照（同一提示词，交错 2–3 轮；自适应关 = 预取深度恒为 4）**

| 上下文 | 配置 | ms/步 | Decode tok/s | 相对默认 |
|---|---|---|---|---|
| 32K | 默认（自适应开） | 92.2 | 28.92 | — |
| 32K | `LLAMA_MOE_LOOKAHEAD_ADAPTIVE=0` | 88.4 | 30.19 | +4.4% |
| 16K | 默认 | 90.0 | 22.7 | — |
| 16K | `ADAPTIVE=0` | 88.7 | 22.9 | 在噪声内 |
| 4K | 默认 | 91.9 | — | — |
| 4K | `ADAPTIVE=0` | 78.5 | — | 最高 +17% |


**每步 MoE 日志（末尾窗口均值；`pmgmt` 与 `install`、`pread_wall` 同时记录）**

| 日志（32K 稳态） | 专家 miss / 步 | pmgmt ms/步 | install ms/步 | pread_wall ms/步 | pfread / 步 |
|---|---|---|---|---|---|
| 默认自适应（深度 4→0） | 约 41 | 约 22.8 | 约 21.5 | 约 22.2 | 约 6.7 |
| 预取恒开（ADAPTIVE=0） | 约 31 | 约 16.9 | 约 15.6 | 约 16.3 | 约 18.5 |

### 结论
- `pmgmt` 的数值基本等于读盘墙钟 `pread_wall`（22.8 vs 22.2 ms/步），说明安装等待主要就是等读盘；直接调 IO 参数（窗口、线程数、zero-copy、O_DIRECT、chunk-steal、decode-split）都没有稳定收益，真正的问题在控制策略。
- 真正可落地的漏洞是 lookahead 自适应判据：它用 `pf_used/unique` 做「预取可省」判据，分母错了（深度 K 的预取器结构上不可能覆盖高比例）；保留预取深度 4 实测 32K +4.4%、4K 最高 +17%。下一轮据此写补丁。

### 数据
- [逐步 MoE 日志 32K](../results/followup_2026-12-23/io_probe/sw_io_32k_base.log)
- [逐步 MoE 日志 4K](../results/followup_2026-12-23/io_probe/sw_io_4k_base.log)
- [窗口 252 实验](../results/followup_2026-12-23/io_probe/sw_io_32k_w252c.log)
- [IO 参数 A/B 日志（目录）](../results/followup_2026-12-23/io_probe/)
- [lookahead 自适应 A/B（4K/16K/32K）](../results/followup_2026-12-23/lookahead_ab/ab_la.jsonl)
- [lookahead 自适应 A/B 第二轮](../results/followup_2026-12-23/lookahead_ab/ab_la_round1.jsonl)
- [lookahead 深度 8 对照](../results/followup_2026-12-23/lookahead_ab/ab_k8.jsonl)
- [对应逐步日志（目录）](../results/followup_2026-12-23/lookahead_ab/)

### 脚本
- [io_probe.py](../results/followup_2026-12-23/io_probe/io_probe.py)
- [parse_steps.py](../results/followup_2026-12-23/io_probe/parse_steps.py)
- [ab_io.py](../results/followup_2026-12-23/io_probe/ab_io.py)
- [ab_split.py](../results/followup_2026-12-23/io_probe/ab_split.py)
- [ab_lookahead.py（本轮对照）](../experiments/ab_lookahead.py)

### 相关报告
- [过程与交叉验证详见第 4 次数据目录](../results/followup_2026-12-23/io_probe/)

<a id="s5"></a>

## 第 5 次：修复 lookahead 判据并完成最终真机 A/B（PR 改动）

- **时间**：2026-12-23 19:42–21:00
- **会话**：sa1146107（第 4 次会话，新设备）
- **目标**：把第 4 次发现的判据漏洞写成可提交的补丁：用「预取实际省掉的 miss 占比」替代「占 unique 专家的比例」，并给出严格 A/B 与主机单测。

### 做了什么
1. 新会话对应一台全新设备，重传运行包并从 ModelScope 并行下载 24 GB 模型（40 个专家层大小逐一核对，manifest 一致）；开始前核对补丁库与基线的 md5。
2. 先按 10% 阈值实现 `pf_saved_pct = pf_used / (pf_used + demand_misses)`（`src/llama-moe-adaptive-prefetch.h`），4K 实测发现仍会降档（触发点 `pf_saved≈9.3–9.7%`），说明 10% 过高。
3. 把 `zero_pf_saved_cap_pct` 调为 3%，并在 `adaptive-lookahead: depth` 日志里加 `pf_saved=%.1f%%` 便于核对；测试夹具改为真正空闲的预取器（0 命中）后再断言降档，新增设备形态回归测试。
4. 重新交叉编译 `libllama.so` / `libllama-common.so` 并推设备；stdout 与 backup 库（lib_orig/lib_pr）md5 锁死，避免设备重启后库不一致。
5. 32K/4K 各 3 组、16K 2 组交错 A/B（stock 对补丁库）：32K −3.3%、4K −2.5%，3 组配对全部更快，接受率、每步 token 数、输出 md5 完全一致；补丁版深度转换次数全程 0。
6. 主机单测（`g++ … test-moe-adaptive-prefetch.cpp`）全部通过；补丁在干净 v0.5.7 树上 `git apply` 后再跑单测通过；生成 PR 说明、patch 与带补丁的 `.so`。

### 关键数据

**最终真机 A/B（stock v0.5.7 vs 补丁库，`n_max=5`，交错）**

| 上下文 | 版本 | ms/步（各轮） | Decode tok/s | 步数 | 输出 md5 |
|---|---|---|---|---|---|
| 32K | stock | 81.94（81.47/82.01/82.34） | 32.55 | 48 | 004f6ce8… |
| 32K | 补丁 | **79.32**（79.12/79.21/79.62） | **33.62（+3.3%）** | 48 | 004f6ce8… |
| 4K | stock | 71.89（70.77/72.24/72.67） | 32.38 | 55 | 72901548… |
| 4K | 补丁 | **70.16**（70.35/70.05/70.09） | **33.17（+2.4%）** | 55 | 72901548… |
| 16K | stock | 78.77（78.69/78.84） | — | 54–62 | 两次不同（接受率不同） |
| 16K | 补丁 | 74.61（74.15/75.06） | — | 57 | 8f813fb4… |


**每步 MoE 日志（末尾 48 步均值）**

| 上下文 | 指标 | stock | 补丁 |
|---|---|---|---|
| 32K | 专家 miss / 步 | 27.3 | 17.4 |
| 32K | pmgmt ms / 步 | 11.1 | 7.3 |
| 32K | pfread / 步 | 0.4 | 13.3 |
| 4K | 专家 miss / 步 | 25.0 | 20.9 |
| 4K | pmgmt ms / 步 | 10.2 | 9.0 |

### 结论
- 改动只有 2 个源文件 + 1 个测试文件，源码净增约 40 行（绝大多数是注释）；行为改变只是把「预取可省」的判据从单条件 `OR` 改为 `pf_saved < 3% AND (...)`。
- 效果：32K 步耗 −3.3%、4K −2.5%，输出与接受率和 stock 完全一致（策略层面无副作用）；MD5 与日志双向验证。
- 相比第 4 次「关整个自适应」在 4K 得到的最高 +17%，此处只修判据、保留了其他自适应行为，所以 4K 收益只有 −2.5%；但它是可提交的最小修复，且不会影响低驻留（W<192）等其它形状的原有保守策略。

### 数据
- [32K/4K/16K A/B jsonl](../results/lookahead_pr_2026-12-23/)
- [补丁 patch](../results/lookahead_pr_2026-12-23/adaptive-lookahead-saved-share.patch)
- [PR 说明](../results/lookahead_pr_2026-12-23/PR_DESCRIPTION.md)
- [逐步 MoE 日志（stock）](../results/lookahead_pr_2026-12-23/sw_fin_32k_base_0.log)
- [逐步 MoE 日志（补丁）](../results/lookahead_pr_2026-12-23/sw_fin_32k_pr_0.log)
- [中间版本（10% 阈值）](../results/lookahead_pr_2026-12-23/ab_final_v1_10pct.jsonl)
- [中间版本（3% 阈值）](../results/lookahead_pr_2026-12-23/ab_final_v2_3pct.jsonl)

### 脚本
- [ab_lookahead_pr.py（本轮 A/B）](../experiments/ab_lookahead_pr.py)

### 图
- [fig6_lookahead.png](../results/figures/fig6_lookahead.png) — 修复前后的步耗配对、每步 miss 与安装等待

### 相关报告
- [完整成果页（含两张图）](outcomes.html)

<a id="s6"></a>

## 第 6 次：六档细粒度性能监控——把随上下文变长的操作找全

- **时间**：2026-12-23 22:36–23:30
- **会话**：sa1146107（第 4 次会话续）
- **目标**：用同一构建、同一族提示重抓 1K/2K/4K/8K/16K/32K 的 decode-verify 逐算子 trace，把随上下文增长的操作全部列出来，并核对主机侧是否有随上下文变长的部分。

### 做了什么
1. 恢复 stock v0.5.7 库（md5 ab877b11…），对六档用 v2 提示重抓 `GGML_HEXAGON_PROFILE=1` 逐算子 trace（1 次预热 + 1 次 profile 请求），同时开 `LLAMA_MOE_LOG_EVERY_STEP=1` 记逐步 MoE 日志。
2. 另抓不带 profile 的六档基线（每档 2 次）作对照，并交替复测 1K/32K 各 2 轮。
3. 写 `analyze_scaling.py` 把算子按功能分桶：每段 decode 去掉前 2 张图后全部取均值，DFlash2 草稿模型的算子（含 5 层 128 维 FA）单独成桶，目标模型 10 个全注意力层（head 维 256）的每次调用再分成稀疏路径与稠密回退两类；输出每档 ms/步与（算子, 维度）明细。
4. 在 32K decode 期间用 simpleperf 对 llama-server 采样 40 s（32,746 samples），看主机线程时间分布。

### 关键数据

**DSP 侧每 verify 步耗时（六档同构建、n_max=5；全部 decode 图均值，ms/步）**

| 分桶 | 1K | 2K | 4K | 8K | 16K | 32K | 32K−1K |
|---|---|---|---|---|---|---|---|
| 目标 FA（10 层，QSA mask + 块稀疏） | 1.28 | 1.88 | 2.63 | 3.96 | 5.67 | **13.60** | **+12.32** |
| QSA TOP_K+CONT | 0 | 0.53 | 1.50 | 1.63 | 1.98 | **2.57** | **+2.57** |
| QSA mask 构造 ADD+GET_ROWS… | 0 | 0.10 | 0.17 | 0.22 | 0.35 | 0.46 | +0.46 |
| QSA indexer 打分 | 0 | 0.07 | 0.13 | 0.20 | 0.26 | 0.42 | +0.42 |
| QSA TOP_K_MASK + indexer K 写入/归一 | 0.10 | 0.37 | 0.47 | 0.47 | 0.50 | 0.54 | +0.44 |
| KV 写入 SET_ROWS | 0.17 | 0.17 | 0.18 | 0.18 | 0.19 | 0.19 | +0.01 |
| MoE 专家计算 | 15.77 | 15.11 | 15.64 | 15.71 | 15.55 | 15.50 | −0.27 |
| GDN 线性注意力 | 5.04 | 4.95 | 4.92 | 4.92 | 4.95 | 4.96 | −0.09 |
| Dense / HC / Norm / 输出头 | 24.77 | 24.48 | 24.76 | 24.69 | 24.40 | 24.54 | −0.24 |
| DFlash2 草稿模型（含 5 层 128 维 FA，滑窗 2304） | 4.25 | 4.55 | 4.52 | 4.50 | 4.54 | 4.52 | +0.27 |
| **DSP 合计** | **51.37** | **52.21** | **54.91** | **56.48** | **58.38** | **67.27** | **+15.90** |


**不带 profile 的实测步耗（ms/步，同会话、同配置，与旧 baseline_v2 对照）**

| 上下文 | 本次 2 次实测 | 1K/32K 交替复测 | 旧 baseline_v2 中位数 |
|---|---|---|---|
| 1K | 98.7 / 70.9 | 95.8 / 82.6 | 74.7 |
| 2K | 72.4 / 71.5 | — | 77.0 |
| 4K | 92.1 / 71.0 | — | 80.3 |
| 8K | 73.2 / 92.5 | — | 79.0 |
| 16K | 82.6 / 83.8 | — | 88.2 |
| 32K | 82.3 / 79.5 | 82.0 / 82.3 | 109.5 |

### 结论
- 增长全在 DSP 上：DSP 合计 51.37 → 67.27 ms/步（+15.90 ms），其中目标 FA +12.32 ms（77%），QSA 各项合计约 +3.9 ms。MoE、GDN、Dense、KV 写入、草稿模型都不随上下文变长。
- 本次 32K 稳态步耗约 80 ms/步，低于旧 baseline_v2 的 109.5 ms 中位数（同设备同配置），旧记录应是在设备负载或温度更差时采集的；以本次为准，主机侧空隙（实测 − DSP）为 12–24 ms，**没有随上下文增长**。
- 目标模型 10 个全注意力层都走 QSA mask + HTP 块稀疏路径，但单层耗时呈双峰：32K 时稀疏路径 0.49 ms/次、稠密回退 2.16 ms/次，回退比例 32K 52%、16K 21%、8K 7%，这是 FA 增长的主要来源；根因分析见第 7 次。
- simpleperf（32K decode 40 s，32,746 samples）：llama-srv-infer 主线程 81.6% 在等 HTP（dspqueue_read_noblock 17.2% + pthread_mutex 33.5% + fastrpc_get_sched_enforce 8.9% + flush_pending 5.2%）；8 个 moe-io 线程合计 17.8%，其中 __memcpy_aarch64_nt 占 11.8%（bounce buffer 拷贝），pread/f2fs 读盘占 6.7%。

### 数据
- [全部数据目录（README + 原始 trace/日志/CSV）](../results/context_scaling_2026-12-23/)
- [功能桶汇总表](../results/context_scaling_2026-12-23/scaling_buckets.csv)
- [按（算子, 维度）明细](../results/context_scaling_2026-12-23/scaling_by_op.csv)
- [每档汇总表](../results/context_scaling_2026-12-23/scaling_summary.csv)
- [分析脚本 analyze_scaling.py](../results/context_scaling_2026-12-23/analyze_scaling.py)
- [抓取脚本 capture.py](../results/context_scaling_2026-12-23/capture.py)

### 图
- [fig7_context_scaling.png](../results/figures/fig7_context_scaling.png) — 随上下文的 DSP 增长（左）与目标 FA 稀疏/稠密双峰（右）

### 相关报告
- [该轮说明（README）](../results/context_scaling_2026-12-23/README.md)

<a id="s7"></a>

## 第 7 次：离线复盘——FA 稀疏回退、块级 top-k 失效与降温暂停

- **时间**：2026-12-24 00:40–02:00
- **会话**：无（离线分析，未连真机）
- **目标**：不新增实验，重新分析第 6 次的六档 trace 与服务端日志，找出可以落地的下一步改进方向，并核对相关代码。

### 做了什么
1. 把第 6 次统计出的 FA 双峰（32K 稀疏 0.49 ms / 稠密回退 2.16 ms，回退率 52%）按层、按 decode 步展开：32K 时 l27/l31/l35 回退率 79–84%，l11 只有 9%；同一请求前段回退多、末段少。
2. 从 1/4/6 行验证图的对比与 `flash-attn-ops.c` 代码定位根因：decode 的 Br=4 把 6 行拆成 4+2；压缩 mask 缓冲按 `4 × Br / sub_rows` 分 chunk，4 行块只有 4 个 chunk（≤320 run），并集分散时就放不下而回退。
3. 发现 trace 中 QSA 一直是 token 级 top-k（34048 → 2051），据此查到 `qwen4exp.cpp` 已有的块级 top-k 被 `ubatch.is_pos_2d()` 挡住；Qwen4 为 IMROPE，每个 ubatch 的 n_pos=4，因此这条路径从未运行。
4. 在服务端日志中发现 `[thermal-guard]` 主动暂停：32K 预填充每次被暂停 0–28 s，扣除后纯计算速度为 673–705 tok/s；旧 baseline_v2 的 32K 日志也累计有 26 s 暂停。
5. 新增 `make_fig8.py` 与 `prefill_thermal_guard.csv`，撰写改进方向文档。

### 关键数据

**目标 FA 层调用：稀疏 vs 稠密回退**

| 档位 | 稀疏 ms/次 | 稠密回退 ms/次 | 回退比例 | FA ms/步 | 若不回退 | 可省 |
|---|---|---|---|---|---|---|
| 8K | 0.389 | 0.474 | 7.4% | 3.96 | 3.89 | 0.06 |
| 16K | 0.448 | 1.024 | 20.7% | 5.67 | 4.48 | 1.19 |
| **32K** | 0.490 | 2.159 | **52.1%** | 13.60 | 4.90 | **8.70** |


**32K 预填充：降温暂停 vs 纯计算**

| 请求 | 预填充总时长 | 降温暂停 | 纯计算 | 纯计算速度 |
|---|---|---|---|---|
| profile #0 | 49.7 s | 0 | 49.7 s | 679 tok/s |
| profile #1 | 68.9 s | 20.0 s | 48.9 s | 690 tok/s |
| 无 profile #0 | 69.2 s | 19.0 s | 50.1 s | 673 tok/s |
| 无 profile #1 | 73.9 s | 26.0 s | 47.9 s | 704 tok/s |
| 无 profile #2 | 75.9 s | 28.1 s | 47.9 s | 705 tok/s |

### 结论
- 第一优先：修复 FA 稀疏路径的容量回退（失败时对半重试，或为小 Br 放大压缩缓冲）。32K decode 每步最多省 8.7 ms（79.5 → 70.8 ms，约 +12% tok/s），16K 省 1.2 ms，只改变浮点累加顺序。
- 第二优先：把块级 top-k 的入口判断改成“确实是图像位置”，约 10 行改动；估计 decode 每步省 1–2 ms，32K 预填充省 1.5–2.5 s，设计上无损，需真机核对 md5。
- 测量口径：32K 首字延迟中有 28–37% 是 thermal-guard 主动暂停；之后应同时报告 `LLAMA_THERMAL_GUARD=0` 的结果。暂停策略本身属于安全和速度之间的取舍，需要真机温度实验。
- 这三项都还没有真机验证；下一轮的验证计划（约 60–90 分钟）见方向文档第八节。

### 数据
- [FA 稀疏/回退统计](../results/context_scaling_2026-12-23/fa_sparse_fallback.csv)
- [按层回退率](../results/context_scaling_2026-12-23/fa_fallback_by_layer.csv)
- [预填充降温暂停](../results/context_scaling_2026-12-23/prefill_thermal_guard.csv)
- [作图脚本 make_fig8.py](../results/context_scaling_2026-12-23/make_fig8.py)

### 图
- [fig8_directions.png](../results/figures/fig8_directions.png) — FA 回退逐步分布、32K 每步预算与 32K 首字延迟中的降温暂停

### 相关报告
- [数据复盘与改进方向](directions-2026-12-24.html)

<a id="s8"></a>

## 第 8 次：SM8850 真机验证——FA 对半重试小幅有效，块级 top-k 否决

- **时间**：2026-12-24 16:27–17:50
- **会话**：sa1148128（第 5 次会话，SM8850 / HTP v81）
- **目标**：把离线复盘的两个方向做成补丁，在新会话的 SM8850 设备（HTP v81）上验证机制与端到端收益。

### 做了什么
1. 按 `fa-sparse-halve-retry.patch` 编出 v81 skel（`01fae3ee…`）；同一流水线编的干净 v81 md5 与设备 stock 一致（`72faebe5…`），确认差异只来自补丁。
2. 32K 逐算子 profile：stock 下 10 个 256 维 FA 层有 81.8% 的调用走稠密回退（0.59 vs 1.36 ms/次，8.18 层/步）；补丁后回退 0%，目标 FA 12.22 → 8.90 ms/步（−3.32）。16K 两边均 0 回退（5.43 vs 5.42 ms/步）。
3. 32K 交错 A/B 5 轮：每步 103.43 → 101.67 ms（−1.76 ms，−1.70%，4/5 轮更快），输出 md5 全部一致；`predicted_ms` 3309.7 → 3151.8（含多接受 1 个草稿 token）。
4. 16K/4K：补丁在对半重试时改变浮点求和顺序，贪心输出分叉（16K stock `a7527f…` 564 字 vs fa `aeffdc…` 617 字）；16K 新文本的专家 IO 吞吐下降（2.2 → 0.45 GB/s），步耗 92.0 → 111.0 ms；4K 在噪声内。
5. 块级 top-k：先修两个上游缺陷（`is_pos_2d()` 对 M-RoPE 文本恒真；`run_block_topk` 在 s_len>1 时 `ggml_get_rows` 形状断言失败），跑通后 4K 82.9 → 116.1 ms/步、32K 103.3 → 150.4 ms/步，且单 token decode 输出也与 stock 不同 → 否决。

### 关键数据

**32K FA 对半重试交错 A/B（5 轮，同库同提示；每轮 1 次 warmup + 1 次测量）**

| 模式 | ms/步（5 轮） | 均值 | predicted_ms | 每步 token | 输出 md5 |
|---|---|---|---|---|---|
| stock | 103.4 / 103.0 / 103.4 / 104.0 / 103.3 | 103.43 | 3309.7 | 4.00 | `c59a5a0c…`（5/5） |
| fa 补丁 | 101.8 / 103.1 / 99.6 / 100.9 / 102.9 | **101.67** | **3151.8** | 4.13 | `c59a5a0c…`（5/5） |


**32K profile：256 维 FA 层调用分布**

| 指标 | stock | fa 补丁 |
|---|---|---|
| 快簇 ms/次 | 0.587 | 全部 ≤1.14（0% 回退） |
| 慢簇（稠密回退）ms/次 | 1.363（81.8%） | — |
| 每步回退层数（/10） | 8.18 | 0 |
| 目标 FA 合计 ms/步 | 12.22 | **8.90** |


**16K/4K 对照（ms/步均值）**

| 上下文 | stock | fa 补丁 | 输出 |
|---|---|---|---|
| 16K（3 轮） | 92.02 | 111.03 | stock `a7527f…` 564 字 / fa `aeffdc…` 617 字 |
| 4K（2 轮） | 93.26 | 91.61 | stock `f6fc06…` 608 字 / fa 599/638 字 |

### 结论
- FA 对半重试机制成立：32K 把 81.8% 的稠密回退降到 0，FA −3.32 ms/步，端到端 −1.76 ms/步（−1.70%），输出一致。
- 副作用：补丁改变浮点求和顺序，16K/4K 出现贪心输出分叉；16K 新文本专家 IO 变差导致每步反而 +19 ms。上线需质量评估或只在该形状下启用。
- 块级 top-k：修通后更慢且非无损，否决。

### 数据
- [本轮全部数据（README、A/B jsonl、逐步日志、profile、补丁与库）](../results/fa_retry_2026-12-24/)
- [交错 A/B 记录 ab_fa.jsonl](../results/fa_retry_2026-12-24/ab_fa.jsonl)
- [32K stock profile](../results/fa_retry_2026-12-24/prof_prof_32k_stock_stock.txt.gz)
- [32K fa profile](../results/fa_retry_2026-12-24/prof_prof_32k_stock_fa.txt.gz)
- [FA 对半重试补丁](../results/fa_retry_2026-12-24/fa-sparse-halve-retry.patch)
- [块级 top-k 补丁（否决）](../results/fa_retry_2026-12-24/qsa-block-topk-1d-pos.patch)

### 脚本
- [ab_fa.py（本轮 A/B）](../results/fa_retry_2026-12-24/ab_fa.py)
- [prof.py / ana_fa.py（profile 采集与分析）](../results/fa_retry_2026-12-24/prof.py)

### 相关报告
- [本轮说明（README）](../results/fa_retry_2026-12-24/README.md)
