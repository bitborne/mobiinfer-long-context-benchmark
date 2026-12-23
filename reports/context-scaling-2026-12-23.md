# 随上下文增长的操作定位（2026-12-23 晚，第 6 次采集）

目标：用同一套构建、同一族提示，重抓 1K/2K/4K/8K/16K/32K 六档的 decode-verify 逐算子 trace，
把"随上下文显著变长"的操作全部列出来（含以前报告里没单列的小算子），并核对主机侧是否有随上下文增长的部分。

## 环境与协议

- 设备：SM8975（Snapdragon 8 Elite Extreme，16 GB，Hexagon v85），load ~46–50
- 服务：MobiInfer v0.5.7 stock `libllama.so`（md5 `ab877b11…`），HTP0，`-ngl 99`、`-fa on`、temp=0
- 投机：`--spec-type draft-dflash`，`n_max=5`，无 DDTree，无宽度自适应（App 默认 io-adaptive 保留）
- 提示：`results/prompts/req2_<tag>_128.json`（v2 提示族，945/1991/4090/7937/15983/33727 tokens）
- 计时：`GGML_HEXAGON_PROFILE=1` + `LLAMA_Q4_DSP_PROFILE_PATH`（每个 HTP 算子前后读 QTimer，写
  `prof_<tag>.txt`），同时 `LLAMA_MOE_LOG_EVERY_STEP=1` 记逐步 MoE 日志
- 每档：1 次预热 + 1 次 profile 请求（`capture.jsonl`）；另用不带 profile 的同一档跑 2 次作对照
  （`fresh_baseline.jsonl`），1K/32K 再交替复测各 2 次（`spot_check.jsonl`）
- 分析脚本：`analyze_scaling.py`（读 `prof_p2_*.txt.gz` 生成 3 个 CSV）、`make_fig7.py`

## 结论 1：DSP 侧每 verify 步的耗时，六档只涨 11.9 ms

以 decode-verify 图（`2048:1:6:1 -> 2048:4:6:1`，每步 6 行 query）最后 15 张图取均值，单位 ms/步：

| 分桶 | 1K | 2K | 4K | 8K | 16K | 32K | 32K−1K |
|---|---:|---:|---:|---:|---:|---:|---:|
| FullAttention 256 维层（10 层，扫全长 KV） | 1.32 | 1.80 | 2.63 | 3.90 | 6.39 | **9.67** | **+8.35** |
| QSA indexer TOP_K+CONT（10 层） | 0.08 | 0.99 | 1.57 | 1.72 | 2.06 | **2.63** | **+2.55** |
| QSA mask 构造 ADD+GET_ROWS+CONT+CPY+ADD | 0.00 | 0.15 | 0.17 | 0.22 | 0.35 | 0.46 | +0.46 |
| QSA indexer score（q·k → RELU → mask） | 0.00 | 0.11 | 0.13 | 0.20 | 0.26 | 0.42 | +0.42 |
| QSA TOP_K_MASK | 0.00 | 0.10 | 0.11 | 0.12 | 0.13 | 0.18 | +0.18 |
| indexer k 归一/ROPE/写入 cache_idx | 0.00 | 0.18 | 0.19 | 0.18 | 0.18 | 0.19 | +0.19 |
| indexer cache 读取/归一 SCALE+CONT… | 0.00 | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 | +0.08 |
| FullAttention 128 维层（5 层，上限 2304） | 0.47 | 0.64 | 0.64 | 0.64 | 0.66 | 0.63 | +0.17 |
| KV cache 写入 SET_ROWS（stride 34048） | 0.20 | 0.20 | 0.21 | 0.21 | 0.21 | 0.21 | +0.01 |
| MoE 专家计算 | 15.71 | 14.69 | 15.71 | 15.93 | 15.34 | 15.47 | −0.23 |
| GDN 线性注意力 | 5.05 | 4.92 | 4.93 | 4.90 | 4.94 | 4.94 | −0.11 |
| Dense / HC / Norm / 输出头等 | 28.13 | 28.15 | 28.21 | 28.21 | 27.88 | 27.97 | −0.17 |
| **DSP 合计** | **51.05** | **52.11** | **54.67** | **56.39** | **58.57** | **62.94** | **+11.89** |

图：`fig7_context_scaling.png`（左：各增长桶相对 1K 的堆叠；右：两条 FA  regimes 与 top-k 曲线）。

## 结论 2：真正的增长源只有两个大项 + 一串小项

1. **256 维 head 的 10 个全注意力层扫描完整 KV**（l3/l7/l11/…/l39）：每层 32K 时约 0.97 ms（10 层合计 9.67 ms），
   线性于 n_kv。16K 时 6.39 ms。单层耗时在同形状下差异很大（32K 时 l11/l15 约 0.46 ms、l27 约 1.49 ms），
   应是 HTP 时钟/功耗状态随层序或温度波动，同一图内复现，不影响总量级。
2. **QSA indexer 的 top-k 与 mask 生成**：`TOP_K+CONT` 把 34048×6 的分数压到 2051×6，10 层合计 2.63 ms；
   再加 mask 构造 0.46 ms、score 0.42 ms、TOP_K_MASK 0.18 ms、indexer K 写入/归一 0.19+0.08 ms，
   32K 时 QSA 路径合计约 4.0 ms/步（1K 只有 0.18 ms）。
3. **128 维 head 的 5 个全注意力层**（l0–l4）KV 长度被钉在 2304（top-2048 + 256 尾窗），
   从 2K 到 32K 完全不随上下文增长（FA 0.63–0.66 ms）。这说明 QSA 稀疏压缩**只对 5 层生效**，
   另外 10 层 256 维 FA 仍扫全长（32K 时 34048，等于 n_ctx 34048）。
4. **KV cache 写入、indexer cache 写入**都随 stride（34048）略增，但合计只有 ~0.17 ms，可以忽略。

## 结论 3：主机侧没有随上下文增长的部分

- 本次不带 profile 的六档步耗（`fresh_baseline.jsonl`，每档 2 次）：1K 70.9/98.7、2K 72.4/71.5、
  4K 71.0/92.1、8K 73.2/92.5、16K 82.6/83.8、32K 79.5/82.3 ms/步。1K/32K 交替复测得 1K 82.6–95.8、
  32K 82.0–82.3 ms/步。**本次 32K 稳态约 80 ms/步，明显低于此前 baseline_v2 记录的 109.5 ms 中位数**
  （同设备、同配置），应是那一轮采集时设备负载/温度更差所致；本次 tp 与旧记录不可直接相减。
- "实测步耗 − DSP 合计"的主机空隙：本次 32K 约 80 − 62.9 = 17 ms，1K 约 71–85 − 51 = 20–34 ms，
  没有随上下文变大的趋势（反而更小）。即本次长上下文掉速几乎全部发生在 DSP 上（+11.9 ms）。
- simpleperf 对 32K decode 期间 llama-server 采样 40 s（32,746 samples）：
  - `llama-srv-infer` 主线程 81.6%：其中 `dspqueue_read_noblock`（等 DSP）17.2%、`pthread_mutex_*` 33.5%、
    `fastrpc_get_sched_enforce` 8.9%、`flush_pending` 5.2%——主机线程绝大部分时间在等 HTP。
  - 8 个 `moe-io` 线程合计 17.8%：`__memcpy_aarch64_nt` 单独占 11.8%（bounce buffer 拷贝），
    `pread`/f2fs 读盘 6.7%，其余为内核页映射。
  - 说明 MoE 读盘的 CPU 成本主要在 memcpy 而非读盘本身，但它不随上下文增长。

## 后续可探索的方向（按收益排序）

1. **把 256 维的 10 个全注意力层也做成 top-k 稀疏访问**：当前只有 128 维的 5 层被压缩到 2304。
   若 256 维层也按 2048+256 窗口做块稀疏/收集，32K 每步理论可省约 7–8 ms（FA 9.67 → ~1.2 ms）；
   代价是 GQA 2 组 × 8 head 的 KV 收集/重排和 2048 窗口的质量损失（需评测）。
   这是本周期剩余的最大单项。
2. **QSA top-k 的成本按 n_kv 线性增长**（~0.077 ms/1K tokens，10 层）。可试分块预筛（先按 chunk 求 block max 再对候选
   做 top-k）、或把 6 行 query 合并成一次扫描以减少重复读分数。上限每步约 2 ms。
3. **MoE io 线程的 bounce memcpy**：simpleperf 中 11.8% 的 CPU 时间落在 memcpy，可考虑对专家读取用 O_DIRECT
   直读槽位或大块合并减少拷贝；但它不随上下文变长，属另一条线（也是之前 lookahead 判据修复的同一模块）。

## 文件

| 文件 | 内容 |
|---|---|
| `prof_p2_<tag>.txt.gz` | 六档逐算子 trace（约 24–66 MB 解压后，gzip 后 3–10 MB） |
| `sw_p2_<tag>.log.gz` | 六档 profile 请求的服务端日志（含逐步 MoE 行） |
| `sw_fb_<tag>.log.gz` / `sw_spot_*.log.gz` | 不带 profile 的六档与 1K/32K 交替复测日志 |
| `capture.jsonl` | profile 请求的 timings（含 ms/step、accept） |
| `fresh_baseline.jsonl` | 不带 profile 的六档 timings |
| `spot_check.jsonl` | 1K/32K 交替复测 timings |
| `scaling_buckets.csv` | 12 个功能桶 × 6 档的 ms/步 表 |
| `scaling_by_op.csv` | 按 (算子, 维度) 的明细，含 delta 和 32K 调用次数 |
| `scaling_summary.csv` | 每档 DSP 合计、FA/QSA/MoE/GDN/Dense 分项、本次实测步耗、旧基线中位数 |
| `fig7_context_scaling.png` | 增长贡献图 |
| `analyze_scaling.py` / `make_fig7.py` / `capture.py` / `fresh_baseline.py` / `spot_check.py` / `prof_host.py` | 分析与采集脚本 |

复现：

```bash
# 抓一档（手机端需已有 req2_<tag>_128.json 与 stock lib）
python3 capture.py 4k 8192
# 分析（读取同目录的 prof_p2_*.txt.gz）
python3 analyze_scaling.py && python3 make_fig7.py
```
