# MobiInfer 长上下文解码性能实验

Qwen4-35B-A3B Q2_K · 1K–32K 输入 · 第 1–7 次在 SM8975（Hexagon v85），第 8 次在 SM8850（Hexagon v81）· MobiInfer Android v0.5.7（commit `9e44f47`）

- **最终成果**：[outcomes.html](outcomes.html) —— DDTree 32K +38%（仅调开关、输出轨迹改变）与 lookahead 判据修复 C3 32K +3.3%（源码补丁、输出 md5 完全一致）。
- **改进方向与第 8 次验证**：[directions-2026-12-24.html](directions-2026-12-24.html)（离线复盘）与 [fa-retry-2026-12-24.html](fa-retry-2026-12-24.html)（SM8850 真机验证：C4 32K 每步 −1.70% 但 16K/4K 分叉；C5 块级 top-k 慢 37.5%/38.5% 且非无损，否决）。
- **实验记录**：[sessions.html](sessions.html) —— 第 1–8 次逐次记录（对比场景、开关与换库、代码改动、逐表表注与图注）。
- **六档细粒度数据**：[context-scaling-2026-12-23.html](context-scaling-2026-12-23.html)。
- **长报告**：[完整实验报告](report.html) · [简版报告](plain-report.html) · [实验方法与原理](experiment-method.html)。

## 六档基线（第 1 次，SM8975）

| 输入 | 实测 tokens | 首字延迟 | Prefill | Decode | 每 verify 步 |
|---|---|---|---|---|---|
| ~1K | 945 | 2.10 s | 783 tok/s | 30.6 tok/s | 74.7 ms |
| ~2K | 1991 | 3.34 s | 831 tok/s | 32.0 tok/s | 77.0 ms |
| ~4K | 4090 | 5.97 s | 846 tok/s | 27.5 tok/s | 80.3 ms |
| ~8K | 7937 | — | 804 tok/s | 29.6 tok/s | 79.0 ms |
| ~16K | 15983 | — | 714 tok/s | 24.6 tok/s | 88.2 ms |
| ~32K | 33727 | — | 521 tok/s | 24.4 tok/s | 109.5 ms（稳态约 89） |

表注：1K–8K 为 `CTK/CTV=f16`、16K/32K 为 `q8_0`；32K Prefill 含 thermal-guard 降温暂停约 26 s。

![六档基线](../results/figures/fig1_baseline.png)
