# 随上下文增长的操作定位（2026-12-23 晚，第 6 次采集）

目标：用同一套构建、同一族提示，重抓 1K/2K/4K/8K/16K/32K 六档的 decode-verify 逐算子 trace，
列出所有随上下文显著变长的操作（包括以前报告里没有单列的小算子），并核对主机侧是否也有随上下文增长的部分。

> 基于本数据的改进方向分析与真机验证结果见 [`directions-2026-12-24.html`](directions-2026-12-24.html)。本页所有数据都是**未改源码、stock 库**在 SM8975 上采集的（`libllama.so` md5 `ab877b11…`）。

## 环境与协议

- 设备：SM8975（Snapdragon 8 Elite Extreme，16 GB，Hexagon v85），load 约 46–50
- 服务：MobiInfer v0.5.7 stock `libllama.so`（md5 `ab877b11…`），HTP0，`-ngl 99`，`-fa on`，temp=0
- 投机解码：`--spec-type draft-dflash`，`n_max=5`，不开 DDTree，不开宽度自适应（保留 App 默认的 io-adaptive）
- 提示：`results/prompts/req2_<tag>_128.json`（v2 提示族，945/1991/4090/7937/15983/33727 tokens）
- 计时：`GGML_HEXAGON_PROFILE=1` + `LLAMA_Q4_DSP_PROFILE_PATH`（每个 HTP 算子前后读 QTimer），同时开
  `LLAMA_MOE_LOG_EVERY_STEP=1` 记录逐步 MoE 日志
- 统计口径：每段 decode 去掉前 2 张图后全部取均值；DFlash2 草稿模型的算子（从每步第一个 `inp_noise_embd` 开始，含 5 层
  head 维 128、2304 格滑窗的 FA）单独成桶；目标模型 10 个全注意力层（l3/l7/…/l39，head 维 256）的每次调用按耗时分为
  稀疏路径与稠密回退两类
- 每档 1 次预热 + 1 次 profile 请求（`capture.jsonl`）；同一档另跑 2 次不带 profile 的请求作对照（`fresh_baseline.jsonl`）；
  1K/32K 再交替复测各 2 次（`spot_check.jsonl`）

## 结论 1：DSP 侧每 verify 步涨了 15.9 ms，FA 占 77%

所有 decode-verify 图（6 行 query）取均值，单位 ms/步（`scaling_buckets.csv`）：

| 分桶 | 1K | 2K | 4K | 8K | 16K | 32K | 32K−1K |
|---|---:|---:|---:|---:|---:|---:|---:|
| 目标 FA（10 层：l3/l7/…/l39，head 维 256） | 1.28 | 1.88 | 2.63 | 3.96 | 5.67 | **13.60** | **+12.32** |
| QSA `TOP_K+CONT` | 0 | 0.53 | 1.50 | 1.63 | 1.98 | **2.57** | **+2.57** |
| QSA mask 构造 `ADD+GET_ROWS+CONT+CPY+ADD` | 0 | 0.10 | 0.17 | 0.22 | 0.35 | 0.46 | +0.46 |
| QSA indexer 打分（q·k → RELU） | 0 | 0.07 | 0.13 | 0.20 | 0.26 | 0.42 | +0.42 |
| QSA `TOP_K_MASK` | 0 | 0.07 | 0.11 | 0.12 | 0.14 | 0.18 | +0.18 |
| indexer K 写入 / 归一 / cache | 0.10 | 0.30 | 0.36 | 0.35 | 0.36 | 0.36 | +0.27 |
| KV cache 写入 `SET_ROWS` | 0.17 | 0.17 | 0.18 | 0.18 | 0.19 | 0.19 | +0.01 |
| MoE 专家计算 | 15.77 | 15.11 | 15.64 | 15.71 | 15.55 | 15.50 | −0.27 |
| GDN 线性注意力 | 5.04 | 4.95 | 4.92 | 4.92 | 4.95 | 4.96 | −0.09 |
| Dense / HC / Norm / 输出头 | 24.77 | 24.48 | 24.76 | 24.69 | 24.40 | 24.54 | −0.24 |
| DFlash2 草稿模型（含 5 层 128 维 FA，滑窗 2304） | 4.25 | 4.55 | 4.52 | 4.50 | 4.54 | 4.52 | +0.27 |
| **DSP 合计** | **51.37** | **52.21** | **54.91** | **56.48** | **58.38** | **67.27** | **+15.90** |

![随上下文的 DSP 增长分解与目标 FA 双峰](../results/figures/fig7_context_scaling.png)

> **图注（fig7）**：左图是相对 1K 的每步 DSP 增量堆叠（柱顶为总增量 +0.0/+0.8/+3.5/+5.1/+7.0/+15.9 ms）：深蓝是目标 FA 稀疏路径份额，浅蓝斜纹是稠密回退额外开销（32K 约 8.7 ms），橙是 QSA `TOP_K+CONT`，绿是 QSA 其余打分/mask。右图是目标 FA 每次层调用（6 行）的耗时曲线：蓝圆稀疏路径、红方稠密回退、紫三角实测均值，红字标回退率（8K 7% → 16K 21% → 32K 52%）。分类基于耗时双峰划分，非内核插桩标志位。

## 结论 2：目标 FA 是双峰的，32K 时一半调用回退为稠密

`fa_sparse_fallback.csv`：

| 档位 | 稀疏 ms/次 | 稠密回退 ms/次 | 回退比例 | FA ms/步 | 若不回退 |
|---|---:|---:|---:|---:|---:|
| 8K | 0.389 | 0.474 | 7.4% | 3.96 | 3.89 |
| 16K | 0.448 | 1.024 | 20.7% | 5.67 | 4.48 |
| 32K | 0.490 | 2.159 | 52.1% | 13.60 | 4.90 |

32K 时回退集中在 l27/l31/l35（79–84%），l11 只有 9%（`fa_fallback_by_layer.csv`）。根因是 HTP 块稀疏路径的压缩 mask 缓冲按 `Br` 分配：decode 的 6 行被拆成 4+2，4 行块只有 4 个 chunk（≤320 个 run），所以经常放不下。代码分析与改法见方向文档第三节。

## 结论 3：主机侧没有随上下文变长；32K 首字延迟混入了降温暂停

- 不带 profile 的实测步耗（`fresh_baseline.jsonl`，每档 2 次）：1K 70.9/98.7、2K 72.4/71.5、4K 71.0/92.1、
  8K 73.2/92.5、16K 82.6/83.8、32K 79.5/82.3 ms/步。取较快一次减去 DSP 合计，主机空隙约 12–24 ms，不随上下文增长。
  本次 32K 稳态约 80 ms/步，低于旧 baseline_v2 记录的 109.5 ms 中位数（同设备、同配置），旧记录应是在负载或温度更差时采集的。
- simpleperf 在 32K decode 期间对 llama-server 采样 40 s（32,746 samples）：
  - `llama-srv-infer` 主线程占 81.6%，其中 `dspqueue_read_noblock` 17.2%、`pthread_mutex_*` 33.5%、`fastrpc_get_sched_enforce` 8.9%、
    `flush_pending` 5.2%，绝大部分时间在等 HTP；
  - 8 个 `moe-io` 线程合计 17.8%，其中 `__memcpy_aarch64_nt` 占 11.8%（bounce buffer 拷贝），`pread`/f2fs 读盘占 6.7%。
- 32K 预填充日志中有 `[thermal-guard] … paused=…ms`：每个 32K 请求被主动暂停 0–28 s。扣除暂停后，纯计算速度为 673–705 tok/s
  （`prefill_thermal_guard.csv`）。

## 本页涉及的开关与计时口径速查（对照老师提问用）

| 项 | 本次设置 | 说明 |
|---|---|---|
| 源码与库 | stock v0.5.7（`9e44f47`），`libllama.so` md5 `ab877b11…` | **没有改代码、没有换补丁库** |
| KV 精度 | 六档统一 `CTK=q8_0 CTV=q8_0` | 与第 1 次基线 1K–8K 用 F16 KV 不同；因此本表 1K DSP/FA 与 s1 `profile_breakdown.csv` 数值不同属正常（提示也从 v1 换成 v2，且分桶剔除了草稿 FA） |
| `CTX_SIZE` | 1K=`2048`、2K=`4096`、4K=`8192`、8K=`8704`、16K=`16896`、32K=`34048` | `run_qwen4_server.sh` 里 `CTX_SIZE>4096` 才自动设 `LLAMA_KV_PAGED=1`，故 1K/2K 分页关、4K 以上开（KV 写入桶各档均 0.17–0.19 ms，不影响结论） |
| 投机开关 | `n_max=5`（链式，不传 `--spec-ddtree`）；`LLAMA_Q4_QSA_ROW_FA=0`；`LLAMA_SPEC_ADAPTIVE` 未设（CLI 默认 false）；`LLAMA_SPEC_IO_ADAPTIVE=1`（默认开） | 保证六档每步 verify 固定 6 行 query |
| 计时开关 | profile 组：`GGML_HEXAGON_PROFILE=1` + `LLAMA_Q4_DSP_PROFILE_PATH` + `LLAMA_MOE_LOG_EVERY_STEP=1`；fresh 对照组不开 profile | profile 有观测开销，故端到端步耗看 `fresh_baseline.jsonl` 和 `spot_check.jsonl`，算子占比看 trace |

## 文件（点击文件名可查看 / 下载原始数据）

所有文件位于 `results/context_scaling_2026-12-23/`（点击目录名打开目录索引）：

| 文件 | 内容 |
|---|---|
| [`prof_p2_1k.txt.gz`](../results/context_scaling_2026-12-23/prof_p2_1k.txt.gz)、[`2k`](../results/context_scaling_2026-12-23/prof_p2_2k.txt.gz)、[`4k`](../results/context_scaling_2026-12-23/prof_p2_4k.txt.gz)、[`8k`](../results/context_scaling_2026-12-23/prof_p2_8k.txt.gz)、[`16k`](../results/context_scaling_2026-12-23/prof_p2_16k.txt.gz)、[`32k`](../results/context_scaling_2026-12-23/prof_p2_32k.txt.gz) | 六档逐算子 trace（gzip 压缩） |
| [`sw_p2_32k.log.gz`](../results/context_scaling_2026-12-23/sw_p2_32k.log.gz)（其余档同目录 `sw_p2_<tag>.log.gz`） | profile 请求的服务端日志（含逐步 MoE 行、thermal-guard 行） |
| [`sw_fb_32k.log.gz`](../results/context_scaling_2026-12-23/sw_fb_32k.log.gz)（其余档 `sw_fb_<tag>.log.gz`） | 不带 profile 的六档 fresh 日志 |
| [`sw_spot_1k_r0.log.gz`](../results/context_scaling_2026-12-23/sw_spot_1k_r0.log.gz)、[`sw_spot_32k_r0.log.gz`](../results/context_scaling_2026-12-23/sw_spot_32k_r0.log.gz) | 1K/32K 交替复测日志（r0/r1 共 4 份） |
| [`capture.jsonl`](../results/context_scaling_2026-12-23/capture.jsonl) / [`fresh_baseline.jsonl`](../results/context_scaling_2026-12-23/fresh_baseline.jsonl) / [`spot_check.jsonl`](../results/context_scaling_2026-12-23/spot_check.jsonl) | profile 请求 / fresh 六档请求 / 1K·32K 复测请求的 timings JSON |
| [`scaling_buckets.csv`](../results/context_scaling_2026-12-23/scaling_buckets.csv) | 14 个功能桶 × 6 档的 ms/步（目标 10 层与草稿模型分开） |
| [`scaling_by_op.csv`](../results/context_scaling_2026-12-23/scaling_by_op.csv) | 按（算子, 维度）的明细 |
| [`scaling_summary.csv`](../results/context_scaling_2026-12-23/scaling_summary.csv) | 每档 DSP 合计、各分项、实测步耗与主机空隙估计 |
| [`fa_sparse_fallback.csv`](../results/context_scaling_2026-12-23/fa_sparse_fallback.csv) / [`fa_fallback_by_layer.csv`](../results/context_scaling_2026-12-23/fa_fallback_by_layer.csv) | 目标 FA 稀疏/回退分类统计（按档 / 按层） |
| [`prefill_thermal_guard.csv`](../results/context_scaling_2026-12-23/prefill_thermal_guard.csv) | 16K/32K 每次预填充的暂停时长与扣除后的纯计算速度 |
| [`analyze_scaling.py`](../results/context_scaling_2026-12-23/analyze_scaling.py)、[`make_fig7.py`](../results/context_scaling_2026-12-23/make_fig7.py)、[`make_fig8.py`](../results/context_scaling_2026-12-23/make_fig8.py) | 分析与作图脚本（生成 `fig7`、`fig8`） |
| [`capture.py`](../results/context_scaling_2026-12-23/capture.py)、[`fresh_baseline.py`](../results/context_scaling_2026-12-23/fresh_baseline.py)、[`spot_check.py`](../results/context_scaling_2026-12-23/spot_check.py)、[`prof_host.py`](../results/context_scaling_2026-12-23/prof_host.py) | 真机采集脚本（capture 对应 `CTX_SIZE` 参数从命令行传入） |
| [`README.md`](../results/context_scaling_2026-12-23/README.md) | 目录内原始 README（与本文同源） |

复现（手机端需已有 `req2_<tag>_128.json` 与 stock lib，把 `CTX` 设为该档上下文）：

```bash
python3 capture.py 4k 8192            # 抓一档 profile trace 与逐步日志
python3 analyze_scaling.py && python3 make_fig7.py && python3 make_fig8.py
```
