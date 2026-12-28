# MobiInfer 长上下文解码性能实验

Qwen4-35B-A3B Q2_K · 1K–32K 输入 · 第 1–7 次在 SM8975（Hexagon v85），第 8–9、11 次在 SM8850（Hexagon v81），第 10 次为离线仿真 · MobiInfer Android v0.5.7（commit `9e44f47`；第 9 次起为上游 `dev`）

- **最终成果**：[outcomes.html](outcomes.html) —— DDTree 32K +38%（仅调开关、输出轨迹改变）与 lookahead 判据修复 C3 32K +3.3%（源码补丁、输出 md5 完全一致）。
- **改进方向与第 8 次验证**：[directions-2026-12-24.html](directions-2026-12-24.html)（离线复盘）与 [fa-retry-2026-12-24.html](fa-retry-2026-12-24.html)（SM8850 真机验证：C4 32K 每步 −1.70% 但 16K/4K 分叉；C5 块级 top-k 慢 37.5%/38.5% 且非无损，否决）。
- **实验记录**：[sessions.html](sessions.html) —— 第 1–11 次逐次记录（对比场景、开关与换库、代码改动、逐表表注与图注）。
- **QSA 32K+ mask 常驻（PR #567）**：[qsa32k-pr-2026-12-25.html](qsa32k-pr-2026-12-25.html) —— 上游 `dev` 改动已合并；四架构仿真 32K mask 压实 4.6×（v81 710,517→154,032 pcycles），SM8850 真机目标 FA 4.06→3.77 ms/步（−7.1%）、输出 md5 18/18 一致，9 轮端到端点估计 −5.2%（CI 跨 0）；维护者 v79 补测约 −12%。
- **QSA 64K+ prefill 深化（第 10 次，仿真）**：[qsa64k-followup-2026-12-27.html](qsa64k-followup-2026-12-27.html) —— 定位 v81 `vgather` 只能访问 VTCM 低 2 MiB；Group-B 窗口 + 2 MiB 守卫原型使 32K prefill 8.1×（v81 2,002,836→246,441 pcycles），49K+ 1.1–1.2×。
- **QSA 64K+ 真机验证（第 11 次，SM8850 / v81）**：[qsa64k-device-2026-12-28.html](qsa64k-device-2026-12-28.html) —— v1→v2 修复数值顺序（32K/16K/4K md5 与 stock 全一致）；冷却对照 32K prefill −0.3%（噪声），op 级 FA 时间持平，sim 8× 未转化为真机收益。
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
