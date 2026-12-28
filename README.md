# MobiInfer 长上下文解码实验（Qwen4-35B-A3B / SM8975 + SM8850）

> **在线成果网站（GitHub Pages）**：<https://bitborne.github.io/mobiinfer-long-context-benchmark/>（自动跳转到 `reports/index.html`）。网站页面仅展示实验数据、场景、开关与代码改动说明。

在 QDC 真机（第 1–7 次为 Qualcomm **SM8975**，16 GB RAM，Hexagon v85；第 8–9、11–12 次为 **SM8850**，16 GB RAM，Hexagon **v81**）上，以 **MobiInfer Android v0.5.7**（versionCode 25，commit `9e44f47`）为基线（第 9 次起转到上游 `dev`，先后提交 PR #567（已合并）与 [PR #736](https://github.com/IPADS-SAI/Mobiinfer-Android/pull/736)），固定模型量化、推理后端和运行配置，测量 Qwen4-35B-A3B Q2_K 在约 1K–32K 输入长度下的首字延迟、Prefill 与 Decode 性能，定位长上下文 Decode 掉速原因，并评估改进方向。共完成 **12 次记录**（10 次 QDC 真机记录，跨 8 个 QDC 会话与 2 种 SoC；1 次离线复盘；1 次基于上游 `dev` 的仿真深化探索）。

> **一句话结论**：输入变长后，Decode 每步的新增开销几乎全部来自**全注意力扫描历史 KV** 和 **QSA 稀疏注意力挑选位置**；MoE 专家计算、线性注意力和常规投影几乎不随上下文变化。根因是 QSA 虽然每步只选 2048 个位置，但注意力内核仍扫描全部 33792 个 KV（32K 时约 350.6 MiB/步），撞上带宽上限。

---

## 关键结果

| 输入长度 | 实测 tokens | 首字延迟 TTFT | Prefill | Decode（128 token 请求平均） | 每 verify 步平均 |
|---|---:|---:|---:|---:|---:|
| ~1K | 945 | 2.10 s | 783 tok/s | 30.6 tok/s | 74.7 ms |
| ~2K | 1991 | 3.34 s | 831 tok/s | 32.0 tok/s | 77.0 ms |
| ~4K | 4090 | 5.97 s | 846 tok/s | 27.5 tok/s | 80.3 ms |
| ~8K | 7937 | — | 804 tok/s | 29.6 tok/s | 79.0 ms |
| ~16K | 15983 | — | 714 tok/s | 24.6 tok/s | 88.2 ms |
| ~32K | 33727 | — | 521 tok/s | 24.4 tok/s | 109.5 ms（稳态约 89） |

> 注（12-24）：32K 的 Prefill 含 thermal-guard 主动降温暂停（该日志累计 26 s），扣除后纯计算约 680–700 tok/s；32K 的 Full-Attention 有约一半层调用是稀疏路径放不下而回退为稠密扫描。详见 [数据复盘与改进方向](reports/directions-2026-12-24.md)。

**每 decode 步的 HTP 算子耗时分解（ms/步）**

| 环节 | 约 1K | 约 32K | 变化 |
|---|---:|---:|---:|
| MoE 专家计算 | 13.60 | 13.73 | +0.13 |
| Dense / HC / Norm 等固定计算 | 29.17 | 28.71 | −0.46 |
| GDN 线性注意力 | 4.66 | 4.49 | −0.17 |
| Full-Attention（KV 扫描） | 1.51 | 15.45 | **+13.94** |
| QSA indexer / top-k / mask | 0.55 | 4.42 | **+3.87** |
| Q8 KV Hadamard | 0 | 0.27 | +0.27 |
| **DSP 合计** | **49.49** | **67.07** | **+17.58** |

![基线速度](results/figures/fig1_baseline.png)

![每步耗时拆解](results/figures/fig2_step_breakdown.png)

**改进评估与后续实测（2026-12-23）**：

- QSA 稀疏注意力：内核级逐行稀疏确实把 Attention 算子从 15.5 降到 8.6 ms/步，但拆分验证行带来额外启动/同步开销，端到端收益在噪声中不可分辨；2K 对照证明输出被浮点顺序翻转 1 个 token（不触发稀疏时新旧完全一致）。该方向如实降级为“机制有效、端到端不显著”。
- KV 卸载：32K KV 仅 394.5 MiB（16 GB 的 2.5%），卸载每步至少多读 21 MiB（UFS 约 5–7 ms），不划算。
- **投机验证策略（本轮有效结论）**：链式草稿宽度 `n_max` 超过 5（验证行数 >6）后每步耗时翻倍而产出不增；改用 **DDTree 树状验证**（仍限制在 8 个验证行内）后，32K 每步产出从 2.67 提到 4.0 token，Decode 从 29.7 提到 41.0 tok/s（交错 3 轮，**+38%**；仅 io-adaptive 的 App 默认下 +42%），16K 持平、4K 小幅提升。另补测 `LLAMA_SPEC_ADAPTIVE=1`（接受率自适应缩放松草稿宽度，默认关）：4K +13.7%、32K +3.4%，与 DDTree 正交但弱于后者（见 [完整报告 §7.4](reports/report.md)）。

**QSA 32K+ mask 常驻与 64K+ prefill 深化（第 9–11 次，2026-12-25/28，上游 `dev`）**：

- **PR #567（已合并 `75f69856`）**：32K decode 整张 QSA mask 常驻 stripe scratch，压实走 HVX `vgather`。v81 仿真 32K（33792，M=6）mask 扫描+压实 **710,517→154,032 pcycles（约 4.6×）**；SM8850 真机目标 FA **4.06→3.77 ms/步（−7.1%）**、全图 DSP 不变、输出 md5 18/18 一致；9 轮配对点估计 −5.24% 但 95% CI 跨 0。维护者在 SM8750/v79 补测 33,792 KV 约 **−12%**。详见 [专页](reports/qsa32k-pr-2026-12-25.md)。
- **64K+ prefill 深化（第 10 次，仅仿真）**：定位 v81 `vgather` 只能访问 VTCM 低 2 MiB（目标 ≥2 MiB 静默错掩码、源 ≥2 MiB 抛 VMEM error 0x26）；把 mask 暂存扩到闲置 Group-B 并加 2 MiB 守卫后，生产 prefill layout 下 **32K prefill 33792 为 2,002,836→246,441 pcycles（8.13×，v81）**；v79 49K 为 7.49×、49K–56K 其余 1.1–1.2×，v81 64K+ 仅 1.1–1.2×（L1 单段压实）。尚未做五架构构建与真机 A/B。详见 [专页](reports/qsa64k-followup-2026-12-27.md)。
- **Group-B 原型真机验证（第 11 次，SM8850/v81）**：v1 因扩大 scratch 连带把 `max_stripe_cols` 从 28,672 推到 32,256，改变 run/chunk 划分使 32K 输出 md5 与 stock 不同；v2 拆出 `stripe_cols_cap_bytes` 恢复原网格后，32K/16K/4K 输出 md5 与 stock 完全一致。冷却对照 32K prefill 仅 **−0.3%（噪声）**，op 级 profile 显示 `FLASH_ATTN` 总时长持平（7.63 vs 7.65 s）——sim 的 8× 未转化为真机收益。四架构 sim PASS、五架构构建/审计 0 error。详见 [专页](reports/qsa64k-device-2026-12-28.md)。

---

## 最终成果（2026-12-23）

| 成果 | 32K Decode 变化 | 代价 / 说明 |
|---|---:|---|
| **DDTree 树状验证**（`--spec-ddtree`，`n_max=8`） | 29.7 → **41.0 tok/s（+38%）**；App 默认配置 28.7 → 40.8（+42%） | 输出序列与链式不同（策略变化）；16K 持平、4K 小幅提升 |
| **lookahead 预取判据修复**（PR 补丁，源码 +42/−4 行，含注释） | 81.94 → **79.32 ms/步（+3.3%）** | 输出 md5、接受率、每步 token 数与 stock 完全一致 |

- 成果页（含两张图与改动行数）：[reports/outcomes.html](reports/outcomes.html) · [Markdown](reports/outcomes.md)
- 实验记录（11 次逐次详解，附每组数据与脚本链接）：[reports/sessions.html](reports/sessions.html) · [Markdown](reports/sessions.md)

## 报告与文档

| 文档 | 说明 |
|---|---|
| [简版报告](reports/plain-report.md) · [HTML](reports/plain-report.html) · [PDF](reports/pdf/plain-report.pdf) | 面向非工程读者，只讲实验过程与原理（第 1 次基线口径的历史报告） |
| [完整实验报告](reports/report.md) · [HTML](reports/report.html) · [PDF](reports/pdf/report.pdf) | 全部基线数据表、分解结果、改进评估与局限性（第 1 次基线与第 3 次跟进） |
| [实验方法与原理](reports/experiment-method.md) · [HTML](reports/experiment-method.html) · [PDF](reports/pdf/experiment-method.pdf) | 任务要求对照、E1–E14 实验步骤、计时埋点原理、数据来源与复现细节 |
| [最终成果](reports/outcomes.md) · [HTML](reports/outcomes.html) | DDTree 与 lookahead 判据修复的开关清单、diff、图、逐轮数据与口径表注 |
| [实验记录（按次）](reports/sessions.md) · [HTML](reports/sessions.html) | 11 次记录逐次详解（场景、开关、换库 md5、代码改动、逐表表注、逐图图注） |
| [数据复盘与改进方向](reports/directions-2026-12-24.md) · [HTML](reports/directions-2026-12-24.html) | 第一至八节为离线复盘（含验证前预估上限），顶部与第九节给出真机验证后的修正结论 |
| [FA 对半重试与块级 top-k 真机验证](reports/fa-retry-2026-12-24.md) · [HTML](reports/fa-retry-2026-12-24.html) | 第 8 次（SM8850/v81）专页：32K 慢簇 81.8%→0、端到端 −1.70%/步；16K/4K 输出分叉副作用；块级 top-k 修两个上游 bug 后更慢且非无损（否决） |
| [QSA 32K+ mask 常驻与 PR #567 验证](reports/qsa32k-pr-2026-12-25.md) · [HTML](reports/qsa32k-pr-2026-12-25.html) | 第 9 次（SM8850/v81）专页：四架构仿真 32K mask 压实 4.6×、真机目标 FA −7.1%（4.06→3.77 ms/步）、9 轮配对 A/B、五架构构建/审计与上游 PR 结果 |
| [QSA 64K+ prefill 深化探索](reports/qsa64k-followup-2026-12-27.md) · [HTML](reports/qsa64k-followup-2026-12-27.html) | 第 10 次（离线仿真）专页：覆盖分析、v81 vgather 2 MiB 地址限制的四组复现实验、Group-B 窗口 + 守卫原型与四架构/五长度结果 |
| [QSA Group-B retention 真机验证](reports/qsa64k-device-2026-12-28.md) · [HTML](reports/qsa64k-device-2026-12-28.html) | 第 11 次（SM8850/v81）专页：v1→v2 数值修复（md5 全一致）、热保护干扰与冷却协议、32K A/B −0.3%（噪声）、profile FA 时间持平 |
| [六档逐算子 trace 专页](reports/context-scaling-2026-12-23.md) · [HTML](reports/context-scaling-2026-12-23.html) | 第 6 次同构建六档 trace 分桶、FA 稀疏/回退双峰、热暂停剥离与全部原始文件下载链接 |

> 所有 HTML 报告都已内嵌图片并带统一的顶部导航栏，在线打开或下载到本地双击均可直接浏览。
>
> **Pages 部署**：`.github/workflows/pages.yml` 在每次 push 到 `main` 后通过 GitHub Actions 发布**仓库根目录**（`path: .`）；根目录 `index.html` 自动跳转到 `reports/index.html`。

---

## 仓库结构

```text
.
├── index.html                   # Pages 根入口（跳转到 reports/index.html）
├── reports/                     # 全部网页报告（Markdown / 内嵌图 HTML，历史长报告另附 PDF）
├── experiments/                 # 可复现的构建补丁、启动脚本、测量与分析脚本
│   ├── run_qwen4_server.sh
│   ├── bench_v2.py
│   ├── measure_ttft_v2.py
│   ├── make_prompts_v2.py
│   ├── analyze_v2.py
│   ├── project_qsa.py
│   ├── v057_build_cmake.patch
│   ├── spec_sweep.py / ab_ddtree.py / ab_adapt.py / ab_adaptwidth.py / ab_kernel.py / check_text.py
│   ├── ab_lookahead.py / ab_lookahead_pr.py   # lookahead 自适应对照与最终 PR A/B
└── results/
    ├── summary_baseline_v2.csv        # 六档基线汇总（中位数）
    ├── baseline_v2.jsonl              # 每次请求原始 timings
    ├── ttft_v2.jsonl                  # 1K/2K/4K 流式 TTFT 原始记录
    ├── profile_breakdown.csv          # 每步 HTP 算子分阶段耗时
    ├── attention_scaling.csv          # KV 维度/读取量/等效带宽
    ├── improvement_qsa_projection.csv # 稀疏 FA 收益测算
    ├── prompts/                       # v2 六档提示与三种请求 JSON
    ├── logs/                          # 选定的服务端日志（MoE I/O、步长窗口）
    ├── traces/                        # prof_1k.txt.gz … prof_32k.txt.gz，五档逐算子原始 trace（共约 4.4 MB）
    ├── preliminary/                   # 第一轮 v1 预实验记录（未用于最终结论）
    ├── followup_2026-12-23/           # DDTree、稀疏 FA 严格 A/B、宽度自适应；lookahead_ab/、io_probe/ 子目录
    ├── lookahead_pr_2026-12-23/       # lookahead 判据修复的最终 A/B、补丁与 PR 说明
    ├── context_scaling_2026-12-23/    # 1K–32K 六档逐算子 trace、FA 稀疏回退/降温暂停统计与分析脚本
    ├── fa_retry_2026-12-24/          # SM8850 真机验证：FA 对半重试 A/B、profile、补丁、v81 .so，以及 block_topk/ 对照日志与输出原文
    ├── qsa32k_2026-12-25/            # 第 9 次（PR #567）：32K/16K/4K A/B、日志、profile、v81 库、补丁、四架构仿真与五架构审计
    ├── qsa64k_2026-12-27/            # 第 10 次：Group-B 原型补丁、2 MiB 探针摘录、四架构五长度仿真与探索笔记
    ├── qsa64k_dev_2026-12-28/        # 第 11 次：v1/v2 补丁、真机 A/B 与 profile、日志、四架构 sim v2、五架构构建审计
    ├── figures/                       # fig1–fig12（含 fig7 增长分解、fig8 改进方向证据、fig9 SM8850 FA、fig10 QSA 32K、fig11 64K 仿真、fig12 64K 真机）
    └── integrity/                     # 44 个模型文件 SHA256 校验记录
```

---

## 实验方法概要

1. **构建**：使用骁龙交叉编译工具链 v0.8（Hexagon SDK 6.7）在 x86_64 上编译 v0.5.7，关闭 OpenCL、只编译 v79/v81/v85 三个 DSP skel（补丁见 `experiments/v057_build_cmake.patch`）。
2. **模型与配置**：Qwen4-35B-A3B Q2_K + 外置 40 层 HTP 专家包 + DFlash2 Q4_0 草稿；模型 44 个文件与官方 `SHA256SUMS` 全部一致。单一 HTP、`-ngl 99`、`-fa on`、greedy、投机 `n_max=5`，其余 MoE 槽位/窗口/预取参数按 App Qwen4 16 GB 默认配置固化。
3. **提示词**：固定开头指令和结尾问题，只改变中间资料段落数量，实际 token 数为 945 / 1991 / 4090 / 7937 / 15983 / 33727；避免不同长度的内容差异影响投机接受率。
4. **基线**：每档生成 128 token，1 次预热 + 多次重复取中位数；Decode 同时记录“每 verify 步毫秒数”，避免投机接受率（19%–35%）掩盖真实成本。
5. **拆解**：开启引擎自带的 Hexagon profiling，NPU 在每个算子前后读硬件计时器得到微秒级耗时与张量形状；按算子名归类为 MoE / Dense / GDN / Full-Attn / QSA / Hadamard。MoE 的闪存读取与槽位管理则来自运行时日志。
6. **根因**：32K 时 `FLASH_ATTN_EXT` 的 K/V 维度仍是 33792（只靠 `-inf` mask 屏蔽未选中位置），每步读取约 350.6 MiB KV，已达 24–34 GB/s 带宽级瓶颈；KV 缓存总量仅 394.5 MiB，容量不是瓶颈。
7. **改进**：比较 QSA 块稀疏 KV、KV 卸载、提高投机接受率三个方向，选定 QSA 块稀疏访问并给出量化收益。

---

## 复现

详细命令见 [experiments/README.md](experiments/README.md)。

```bash
# 1) 构建（镜像需已缓存或可 pull）
git clone https://github.com/IPADS-SAI/Mobiinfer-Android.git
cd Mobiinfer-Android && git checkout v0.5.7
cp docs/backend/snapdragon/CMakeUserPresets.json .
git apply /path/to/v057_build_cmake.patch

# 2) 测量（手机端已有 llama-server 在 127.0.0.1:8080，并已把 req2_*.json 推到手机工作目录）
QADB="adb -H 127.0.0.1 -P 5037" python3 experiments/bench_v2.py 1k 2k 4k 8k 16k 32k
QADB="adb -H 127.0.0.1 -P 5037" python3 experiments/measure_ttft_v2.py 1k 2k 4k

# 3) 分析（读取 results/，重新生成 CSV 与图）
python3 experiments/analyze_v2.py
python3 experiments/project_qsa.py
```

依赖：Python 3、`matplotlib`（见 `experiments/requirements.txt`）；`adb` 可用；模型权重不包含在本仓库中，需按 `results/integrity/SHA256SUMS` 从 ModelScope 获取。

---

## 说明与局限

- 第 1–7 次数据来自 SM8975 QDC 设备的多个会话，第 8–9、11–12 次来自 SM8850（HTP v81）会话；第 10 次为离线仿真（未连真机）。绝对速度受 SoC 型号、温度与系统负载影响明显，**优化结论均以同会话、同配置交错 A/B 为准，不跨会话直接比绝对值**；仿真 pcycles 含 stub DMA copy 模型，只用于比较同用例相对开销。
- Profiling 会拖慢整体墙钟（如 1K Decode 约 14 tok/s vs 基线 30 tok/s），因此绝对速度使用未 profile 的基线，拆解只使用 DSP 微秒值。
- 1K–8K 使用 F16 KV，16K/32K 按 App 默认策略使用 Q8_0 KV；跨长度比较已计入该差异。
- 1K–16K 的 profile 请求使用 v1 提示长度（976/2024/4124/15834 tokens），32K 使用 v2（33727）；逐算子耗时主要由 KV 长度和 verify 行数决定，verify 行数变化给 MoE/Dense 带来约 ±10–15% 波动。
- 原 QSA 收益为测算而非实现结果；后续实测表明端到端不显著（见 §7）。
- 后续 DDTree 实测在设备高负载（load≈48、prefill 波动 1.7 倍）下完成，采用交错 A/B 取 3 轮中位数；DDTree 改变了 32K 的输出文本（树探索不同分支），属解码策略变化而非逐 token 等价。

---

## 致谢与许可

- 基线项目：[IPADS-SAI/Mobiinfer-Android](https://github.com/IPADS-SAI/Mobiinfer-Android) `v0.5.7`（Apache-2.0）。
- 模型：[ModelScope `fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q2k`](https://modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q2k)。
- 本仓库中的实验报告、脚本与数据采用 Apache-2.0，详见 `LICENSE` 与 `NOTICE.md`。
