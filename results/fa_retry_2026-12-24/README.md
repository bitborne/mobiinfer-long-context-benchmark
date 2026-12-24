# FA 稀疏对半重试补丁的真机验证（2026-12-24，SM8850 / HTP v81）

目标：验证离线复盘方向 1（`ggml/src/ggml-hexagon/htp/flash-attn-ops.c` 的“对半重试”）是否真的能消掉 32K 下目标 FA 层的稠密回退、并带来端到端收益；同时验证方向 2（QSA 块级 top-k）。

## 设备与配置

- 设备：Qualcomm **SM8850**（16 GB），Hexagon **v81** skel（与上一台 SM8975/v85 不同）
- 服务：MobiInfer Android v0.5.7，`libllama.so` md5 `ab877b11…`（stock）、HTP v81 stock md5 `72faebe5…`
- 配置同基线：HTP0、`-ngl 99`、`-fa on`、`n_max=5`、DFlash2 草稿、v2 提示 `req2_{4k,16k,32k}_128.json`、`LLAMA_MOE_LOG_EVERY_STEP=1`
- 验证库：`libggml-htp-v81-fa-halve.so`（md5 `01fae3ee…`，由 `fa-sparse-halve-retry.patch` 编出，源码基 `9e44f47`；同一流水线编出的干净 v81 md5 与 stock 完全一致 `72faebe5…`，说明差异只来自补丁）
- 历史记录：上一台 SM8975 的 trace 在 `results/context_scaling_2026-12-23/`

## 方法

`ab_fa.py`：每一轮交错跑 `stock`（stock htp）与 `fa`（补丁 htp），每次重启服务（同库、同提示），先 warmup 一次再测 128 输出 token。32K 共 5 轮，16K 3 轮，4K 2 轮。`prof.py`：加 `GGML_HEXAGON_PROFILE=1` 抓逐算子 trace（`prof_prof_{32k,16k}_{stock_stock,stock_fa}.txt.gz`），`ana_fa.py`/`ana_fa2.py` 统计 10 个 256 维 FA 层的每次调用耗时。

## 结果 1：补丁机制有效（32K profile）

| | stock | fa 补丁 |
|---|---:|---:|
| 256 维 FA 调用 ms/次：快簇 / 慢簇（稠密回退） | 0.587 / 1.363（81.8% 回退） | 全部 <1.14（0% 回退）；均值 0.89 |
| 每步回退层数（共 10 层） | 8.18 | 0 |
| 目标 FA 合计 ms/步 | 12.22 | **8.90**（−3.32，−27%） |

16K 档：stock 本身 0 回退（FA 5.43 ms/步），补丁后 5.42 ms/步——16K 不需要该修复。

## 结果 2：端到端（32K，5 轮交错）

| 模式 | ms/步（各轮） | 均值 | predicted_ms（128 tok） | 每步 token | 输出 md5 |
|---|---|---:|---:|---:|---|
| stock | 103.4 / 103.0 / 103.4 / 104.0 / 103.3 | 103.43 | 3309.7 | 4.00 | `c59a5a0c…`（5/5） |
| fa 补丁 | 101.8 / 103.1 / 99.6 / 100.9 / 102.9 | **101.67** | **3151.8** | 4.13 | `c59a5a0c…`（5/5） |

- 每步平均 **−1.76 ms（−1.70%）**，4/5 轮更快；`predicted_ms` 平均 −158 ms（−4.8%，其中含多接受 1 个草稿 token、少 1 步）。
- 输出 md5 与 stock 完全一致（5/5）。
- 逐步日志 `interval_ms` 中位数：stock 100.4/100.7/103.0/103.4/102.3，fa 99.9/100.2/97.9/98.8/100.9。

## 结果 3：16K 与 4K 出现副作用

- 16K：`fa` 与 stock 的 FA 算子耗时相同，但补丁在对半重试时改变浮点求和顺序，贪心输出分叉（stock `a7527f34…` 564 字符 ×3；fa 出现 `9cfc7d15` 642 字符 ×1 与 `aeffdcd3` 617 字符 ×2）。新文本的专家访问模式不同，IO 吞吐下降（`pmgmt` 中位约 13 → 37 ms），每步 92.02 → 111.03 ms，`predicted_ms` 5.337 → 7.661 s（3 轮稳定）。属于**文本变化带来的副作用**，不是 FA 算子变慢。
- 4K：输出同样分叉（`f6fc0613` 608 字 vs `99959757` 638 字 / `1683f967` 599 字），每步均值 93.26 vs 91.61 ms（噪声内），但验证步数 55 → 59 使 `predicted_ms` 5.136 → 5.425 s（总 decode 时间更慢）。

## 结果 4：方向 2（块级 top-k）否决

- 先修了两个上游缺陷才跑通：`is_pos_2d()` 对所有 M-RoPE 文本为真（改为逐 token 比较 pos 分量）；`run_block_topk` 的 `ggml_get_rows(blk_cells_2d, top_blk_sorted)` 在 `s_len>1` 断言失败（改为 1-D gather）。
- 跑通后（取正式轮 `predicted_ms/步数`）：4K **84.99 → 116.86 ms/步**（+37.5%）、32K **103.41 → 143.28 ms/步**（+38.5%），且 32K 接受率从 62.7% 降到 20.8% 使 128 token decode 耗时从 3.31 s 涨到 9.17 s（若看服务端日志末 30 步间隔中位数，两组分别为 82.9→116.1 与 103.1→150.4 ms，口径不同结论一致）。
- 关投机单 token decode（`SPEC_OFF=1`）下输出也不同：stock 以 “The answer is: CAL-0001=92…” 开头（md5 `859b077d`，见 `block_topk/stock4k_so.txt`），块级 top-k 以 “The calibration constant CAL-0001…” 开头（md5 `0324dbb3`，见 `block_topk/topk4k_so.txt`）→ **非无损，不值得继续**。块级 top-k 的服务端对照日志、输出原文和脚本已归档在本目录 `block_topk/` 下。

## 判定

- 方向 1：机制成立、32K 有小幅正收益（−1.7%），但会因浮点顺序改变在部分档位改变输出轨迹；上线前应做质量评估，或仅在确实有回退的形状（如 32K，≥4 行 verify）启用。
- 方向 2：否决。

详细逐表表注、图 9 与汇报讲解见网页报告：[`reports/fa-retry-2026-12-24.html`](../../reports/fa-retry-2026-12-24.html)。
