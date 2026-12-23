# MobiInfer Android v0.5.7 长上下文解码性能实测与改进评估

**设备**：QDC 远程真机，Qualcomm SM8975（Snapdragon 8 Elite Extreme Gen 6），16 GB RAM，Android 17，Hexagon NPU **v85**（root）
**基线**：MobiInfer-Android tag `v0.5.7`（versionCode 25，commit `9e44f47`，App 构建配置）
**模型**：Qwen4-35B-A3B **Q2_K**（`qwen4-les-hexagon.gguf` 13.22 GB） + 外置 40 层 HTP tiled 专家（10.57 GB） + DFlash2 `Q4_0` 草稿（328 MB）
**推理后端/运行配置**：Hexagon HTP（单 HTP 会话，`HTP0`，`-ngl 99`） + `llama-server`（与 App 核心同一份 v0.5.7 引擎），App 默认 Qwen4 16 GB 文本配置（chunk paging / shared decode pool / W≈192–240 非均匀窗口 / bank 256 / DFlash2 `n_max=5` / greedy temp=0），详见 `../experiments/run_qwen4_server.sh`。
**日期**：2026-12-22

---

## 0. 结论摘要

1. **Prefill 与首字延迟**：1K/2K/4K 实测 TTFT = **2.10 / 3.34 / 5.97 s**，Prefill = **783 / 831 / 846 tok/s**（1K–8K 约 780–846 tok/s；16K 714 tok/s；32K 降到 521 tok/s，冷启动首轮 437 tok/s）。4K 的 846 tok/s 与 v0.5.7 release note 的 767.8 tok/s 同量级并略高，说明基线构建/配置可信。
2. **Decode 不是简单的“单调掉速”**：固定 128-token 输出、不同长度文档 + 同一结尾问题时，1K/2K/4K/8K/16K/32K 的请求平均 Decode 分别为 **30.6 / 32.0 / 27.5 / 29.6 / 24.6 / 24.4 tok/s**。变化由两部分叠加：
   - **每步验证开销**随上下文增长（请求平均 74.7→109.5 ms/step；稳态窗口约 75→89 ms/step）；
   - **DFlash2 草稿接受率**随生成内容在 19%–35% 间波动，导致每步产出 token 数在 1+5·p_acc ≈ 2.3–2.8 间变化，掩盖了部分上下文开销。
3. **根因定位**：把每步 HTP DSP 算子耗时按类拆开后，**MoE 专家计算（12–14 ms）、GDN 线性注意力（4.0–4.7 ms）、Dense/HC/Norm（26–29 ms）基本与上下文长度无关**；随上下文增长的全部新增开销集中在 **Full-Attention 的 KV 扫描** 和 **QSA indexer/top-k/mask**：
   - `FLASH_ATTN_EXT`：1K **1.51 ms** → 4K 2.81 → 16K **5.05** → 32K **15.45 ms/step**；
   - QSA indexer/top-k/mask：1K 0.55 ms → 4K 2.19 → 16K 3.07 → 32K **4.42 ms/step**（`TOP_K+CONT` 单项 32K 占 3.01 ms）。
   - 在 32K 时两者合计约 **19.9 ms/step**，比 1K（2.06 ms）多出 **17.8 ms/step**，几乎解释了稳态步长 75→89 ms 的全部增量。
4. **关键机制**：QSA top-k 只把“未选中位置”置为 `-inf` mask，`FLASH_ATTN_EXT` 算子维度仍是**完整 KV 长度**（`256:15872:2:1`@16K、`256:33792:2:1`@32K），即 KV 扫描/访存量仍随上下文线性增长；32K 时等效 KV 读取约 **350.6 MiB/step**（Q8_0，10 层），已达 24–34 GB/s 带宽级瓶颈，时间出现超线性上升。KV Cache 内存本身在 32K 仅 **394.5 MiB**（16 GB 的 2.5%），不是限制；限制是 **KV 读带宽**。
5. **改进方向（深入评估）**：选择 **QSA 块稀疏 KV 访问优化**（在 FlashAttention 内核按 top-k block 跳过未选中 KV，或先 gather 选中 2048 个 cell 再算注意力）。维持 2048-token 预算时，32K 每步 KV 读取可从 350.6 MiB 降到 **21.2 MiB**（−94%），`FLASH_ATTN_EXT` 可从 15.45 ms 降到约 **3.3 ms**（2.3 ms 实测 2K 全注意力下界 + 1 ms gather 估算），32K 稳态步长 89→约 77 ms，**Decode 提速约 +16%**；按实测斜率外推到 64K/128K 可提速约 **+41% / +92%**。相比之下，KV 卸载到闪存只能省 0.4–1.5 GiB 内存，却给每步增加约 7–11 ms UFS 搬运，不划算。

---

## 1. 实验环境、基线固定与可复现性

### 1.1 设备与访问方式

| 项目 | 值 |
|---|---|
| QDC 设备 | SM8975（Snapdragon 8 Elite Extreme Gen 6），16 GB RAM（MemTotal 15207 MB），Android 17，Hexagon **v85** |
| 访问路径 | QDC 交互式会话 → SSH 隧道 → adb（root） |
| 存储/缓存 | 手机 `/data/local/tmp/mobiinfer/qwen4-q2k` 持久缓存模型；会话延长期间复用，避免每次重新下载 24.6 GB |
| 完整性校验 | 手机端 44 个模型/专家/清单文件 SHA256 与 ModelScope `SHA256SUMS` **44/44 全部一致**（`../results/integrity/sha256_phone.txt`；仅未使用 f16 mmproj） |

### 1.2 引擎构建（x86_64 交叉编译）

- 使用 `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`（Hexagon SDK **6.7.0.0** / Tools 21.0.04 / NDK r29）。文档默认 v0.7（SDK 6.6.0.0）无法编译 v85 所需的 `Q6_Vw_equals_Vsf` 等 HVX intrinsic 与 HAP 新字段，因此升级到 v0.8。
- 构建参数：`-DGGML_OPENCL=OFF`（v0.5.7 的 OpenCL 源在 NDK r29 下接口不匹配，Qwen4 HTP 路径不需要 OpenCL）、`-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_ANDROID_SERVER=ON`；只构建 v79/v81/v85 三个 DSP skel（`../experiments/v057_build_cmake.patch`）。
- 产出 `llama-cli`/`llama-server`/`llama-tokenize` 与 `libggml-htp-v{79,81,85}.so`，未修改 v0.5.7 引擎源码；所有 profiling 使用仓库自带开关（`GGML_HEXAGON_PROFILE=1`、`LLAMA_Q4_DSP_PROFILE_PATH`、MoE 日志）。

### 1.3 固定运行配置

`../experiments/run_qwen4_server.sh`（与 `tools/server/run-android-qwen4-server.sh` 一致，适配本地打包路径）：

- `--model qwen4-les-hexagon.gguf --moe-experts experts-htp-tiled --moe-slot-bank 256 --device HTP0 -ngl 99 -fa on --temp 0 --ctx-checkpoints 1 --no-context-shift -np 1 -fit off --no-warmup --cache-ram 0 --reasoning off`
- `-b 1024 -ub 1024 -t 4 -tb 4 --poll 0 --poll-batch 0`
- Qwen4 16 GB 默认：`LLAMA_MOE_DYNAMIC_WINDOW=1 LLAMA_MOE_CHUNK_PAGING=1 LLAMA_MOE_SHARED_PF_DEC_POOL=1 LLAMA_MOE_CHUNK_SLOTS=60 LLAMA_MOE_CHUNK_BUDGET_CHUNKS=128 LLAMA_MOE_DECODE_WINDOW=236 LLAMA_MOE_CHUNK_EVICT_WEIGHTS=...`（非均匀窗口，均值约 192）；`LLAMA_MOE_LOOKAHEAD_PREFETCH=1 DEPTH=4 HORIZON=2`；`LLAMA_MOE_IO_THREADS=8`；`O_DIRECT=on`（引擎自动探测）。
- 投机采样：`--spec-type draft-dflash --spec-draft-n-max 5`，`LLAMA_QWEN4_RS=5`、`LLAMA_Q4_DFLASH_SYNC_SCOPE=7`、`LLAMA_Q4_FUSED_RS_VERIFY=2`、`LLAMA_Q4_RS_HOST_BUFFER=1`、`LLAMA_Q4_TARGET_SYNC_SCOPE=3`。
- 上下文：1K–8K 使用 `-c 8192` + F16 KV（App 对 ≤8K 的默认策略）；16K/32K 为容纳提示分别使用 `-c 32768`/`-c 34048` + **Q8_0 KV**（App 在 >8K 自动切 Q8_0，`LLAMA_KV_PAGED=1`，页大小 256）。

### 1.4 提示词与测量口径

为避免 v1 提示中“文档长度改变导致结尾问题不同”，最终基线使用 v2 提示集：固定开头指令 + 固定结尾问题（“CAL-0001 是多少并总结主题”），仅改变中间技术段落数量；`llama-tokenize` 实测长度：**945 / 1991 / 4090 / 7937 / 15983 / 33727 tokens**（对应 ~1K/~2K/~4K/~8K/~16K/~32K），全文见 `../results/prompts/`。

- 每次请求 `n_predict=128`、`temperature=0`、`seed=42`、`cache_prompt=false`、`ignore_eos=true`，服务端返回 `prompt_n/cache_n/prompt_ms/predicted_ms/draft_n/draft_n_accepted`。
- **TTFT**：手机端 `curl -N` 流式请求首条含内容 SSE chunk 的时间戳减去请求发出时间（空载 adb 开销约 0.1–0.2 s），1K/2K/4K 各测 2 次。
- **Prefill**：`prompt_ms / prompt_n`（`prompt_n` 完整重算，`cache_n=0`）。
- **Decode**：`predicted_n / predicted_ms`（128 token 请求平均，含首步专家池切换开销）；同时给出 `ms/step = predicted_ms / (predicted_n − accepted)`（每 verify 步平均）与日志稳态窗口 `interval_ms/span`。
- 每长度 1 次预热 + 3 次重复（8K 2 次、16K 2 次、32K 2 次）。

---

## 2. 真机基线：输入变长后性能怎么变

| 输入长度 | 实测 tokens | TTFT (s) | Prefill (ms) | Prefill (tok/s) | Decode (tok/s，128-token 请求平均) | DFlash2 接受率 | ms / verify step（请求平均） |
|---|---:|---:|---:|---:|---:|---:|---:|
| ~1K | 945 | **2.10** | 1206.6 | **783.2** | **30.60** | 26.3% | 74.7 |
| ~2K | 1991 | **3.34** | 2396.7 | **830.7** | **31.98** | 30.0% | 77.0 |
| ~4K | 4090 | **5.97** | 4835.7 | **845.8** | **27.48** | 25.0% | 80.3 |
| ~8K | 7937 | —（约 9.9 s Prefill） | 9884.2 | 803.9 | 29.56 | 27.0% | 79.0 |
| ~16K | 15983 | —（约 22.4 s Prefill） | 22379.8 | 714.2 | 24.56 | 23.6% | 88.2 |
| ~32K | 33727 | —（冷 77.1 / 热 55.8 s Prefill） | 66481.9 | 520.6 | 24.36 | 35.1% | 109.5 |

![基线](../results/figures/fig1_baseline.png)

**解读**

- **Prefill 在 1K–8K 基本持平（783–846 tok/s）**，16K 起缓降（714），32K 明显下降（521，冷启动 437）——每步 Prefill 要处理更长上下文，QSA indexer/attention 与 MoE 流式加载共同使 Prefill 从计算/IO 受限转向注意力受限。
- **TTFT 几乎完全由 Prefill 决定**：TTFT ≈ `prompt_ms` + 0.9–1.1 s 固定首步开销（见 §3.4 的首步专家池切换）；1K→4K 的 TTFT 从 2.10 s 线性升到 5.97 s。
- **Decode 在 1K/2K/4K 没有单调下降**（30.6→32.0→27.5），但 **每步成本单调上升**（74.7→77.0→80.3 ms；8K 79.0；16K 88.2；32K 109.5）。表面 tok/s 的波动主要来自 DFlash2 接受率（25%–35%）：例如 2K 接受率最高 30% → 每步 2.5 token，4K 接受率 25% → 每步 2.25 token，放大了 4K 的掉速。**跨长度比较必须同时看 ms/step**。
- **与 release note 交叉验证**：4K Prefill 845.8 tok/s 与 v0.5.7 宣称的 767.8 tok/s 一致（甚至更高），说明设备/构建/配置正确。v0.5.7 宣称的 61.2 tok/s 解码对应更高草稿接受率（若 p_acc≈65%，1+5×0.65=4.25 token/step，按 75 ms/step 即 ~57 tok/s）；我们默认线性链 DFlash2 在合成文档上接受率仅 24%–35%，因此观测 24–32 tok/s。另用 `/v1/chat/completions` 聊天模板在 1K 复测：prompt 968 tokens、Decode 31.2 tok/s、接受率 37.8%，与 raw completion 基线同量级，确认非格式/接口伪影。

---

## 3. 定位掉速：Decode 阶段拆解

### 3.1 埋点方法

- 引擎自带 `GGML_HEXAGON_PROFILE=1` + `LLAMA_Q4_DSP_PROFILE_PATH`：在每个 HTP op 返回时记录 host 时间戳、DSP 执行 `usec` 与算子描述（名称/维度/dtype），包含 target 与 draft 的全部 HTP 算子。
- 对 1K/2K/4K/16K/32K 各跑一次 32-token 生成（~1K 976 / 2K 2024 / 4K 4124 / 16K 15834 / 32K 33727 tokens），按 `prompt_ms` 时间切出 decode 段，按 verify 步数（`predicted_n − accepted`）归一化为 **每步 ms**。
- 同步采集服务器 `[moe-ssd] prefill #... interval_ms span` 日志（每步 MoE 读盘/槽位安装/稳态步长）与 `statistics draft-dflash`（接受率/草稿耗时）。
- 注意：profile 模式只增加 host 侧记录与同步开销（profile 下 wall 变慢），DSP `usec` 为设备端算子执行时间，用于**相对拆解**；绝对墙钟以未 profile 基线为准。

### 3.2 每步 HTP 算子耗时分解

| 上下文 | prompt tokens | MoE 专家计算 | Dense/HC/Norm/其他 | GDN 线性注意力 | Full-Attn `FLASH_ATTN_EXT` | QSA indexer/top-k/mask | Q8 KV Hadamard | **DSP 合计/步** | 未 profile 稳态步长（约） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ~1K | 976 | 13.60 | 29.17 | 4.66 | **1.51** | 0.55 | 0 | **49.49** | 75 ms |
| ~2K | 2024 | 11.92 | 25.96 | 4.03 | **2.31** | 0.67 | 0 | **44.88** | 76 ms |
| ~4K | 4124 | 12.08 | 27.39 | 4.13 | **2.81** | 2.19 | 0 | **48.59** | 75–80 ms |
| ~16K | 15834 | 13.81 | 29.38 | 4.57 | **5.05** | 3.07 | 0.27 | **56.14** | 79 ms |
| ~32K | 33727 | 13.73 | 28.71 | 4.49 | **15.45** | 4.42 | 0.27 | **67.07** | 89 ms* |

\*32K 请求平均 109.5 ms/step 包含前 ~20 步专家缓存预热（日志窗口每步从 118 ms 递减到 88.6 ms）；稳态取最后窗口约 89 ms。16K 请求平均 88.2 ms/step 也含同样预热（稳态约 79 ms）。MoE/Dense/GDN 在 2K 略低是因为该次 profile 的 verify batch 宽度平均较小（4–6 行随自适应草稿长度变化），并非上下文越快。

![每步拆解](../results/figures/fig2_step_breakdown.png)

**关键结论**：MoE 专家计算、Dense 投影/HC/Norm、GDN 三块合计约 **46–47 ms/步**，从 1K 到 32K 始终平稳；**唯一随上下文增长的是 Full-Attention 与 QSA**（1K 2.06 ms → 32K 19.87 ms/步，+17.8 ms）。未 profile 时墙钟步长约 75 ms，比 DSP 合计多 ~20–26 ms，这部分是 host/UFS 专家 I/O、CPU 侧 QSA mask 准备、采样、草稿调度与 HTP 队列等待，随上下文基本不变（32K 稳态 89−67=22 ms）。

### 3.3 QSA 与 KV Cache 访问：为什么随上下文增长

| 上下文 | 算子实际 KV 维度 | KV/Index 缓存占用 (Q8/F16) | `FLASH_ATTN_EXT` ms/步 | 稠密扫描等效 KV (MiB/步) | 等效带宽 (GB/s) | QSA 合计 ms/步（其中 TOP_K+CONT） |
|---|---:|---:|---:|---:|---:|---:|
| ~1K | 1024 | 22.5 MiB (F16) | 1.506 | 20.0 | 13.9 | 0.55 (0) |
| ~2K | 2048 | 45.0 MiB (F16) | 2.309 | 40.0 | 18.2 | 0.67 (0) |
| ~4K | 4352 | 95.6 MiB (F16) | 2.814 | 85.0 | 31.7 | 2.19 (1.32) |
| ~16K | 15872 | 185.3 MiB (Q8_0) | 5.047 | 164.7 | 34.2 | 3.07 (1.95) |
| ~32K | 33792 | 394.5 MiB (Q8_0) | **15.450** | **350.6** | 23.8 | **4.42** (3.01) |

模型结构：40 层中每 4 层为 Full-Attention（共 10 层），GQA 2 个 KV head × 256 维 K/V，因此每 token KV = 10×(512+512) 元素：F16 **20,480 B/token**、Q8_0 **10,880 B/token**；另 QSA indexer side-cache 约 2,560 / 1,360 B/token。QSA 稀疏预算为 `indexer.top_k = 2048`，块压缩比 `r=4`。

**机制拆解**：

1. **≤2K：不触发 top-k 选择**（n_kv ≤ 2048，全部位置参与），QSA 只做 indexer 打分/softmax/top-k 融合小算子（0.55–0.67 ms/步）。
2. **≥4K：`n_kv > 2048` 触发 QSA block top-k**：`TOP_K+CONT`（dims `4352:5→2051:5`、`15872:6→2051:6`、`33792:6→2051:6`）对全部 KV 打分结果做 per-row top-2048 选择，再 `TOP_K_MASK` 生成 mask、`ADD+GET_ROWS` 写入。该路径随 n_kv 线性增长：0→1.32→1.95→3.01 ms/步，是 4K 后 QSA 成本的新增来源；indexer 的块打分 `ADD+CONT+MUL_MAT+RELU`（32K dims `128:4:6 x 128:1:8448 x 8448:6`）也随块数 8448 增长（32K 0.35 ms/步）。
3. **`FLASH_ATTN_EXT` 仍扫描完整 KV**：从 profile 维度可见 K/V 张量始终是完整长度（1K `256:1024:2:1` → 4K `256:4352:2:1` → 16K `256:15872:2:1` → 32K `256:33792:2:1`），top-k 结果只体现为 mask，FLASH_ATTN 算子本身并未 gather 成 2048 个 cell。于是每步 KV 访存量 = 10 层 × n_kv × 每 token KV 字节，随上下文线性增长：32K 达 **350.6 MiB/步**（1K 的 17.5 倍）。
4. **32K 超线性（5.05→15.45 ms，2.1 倍上下文 3.06 倍时间）**：此时等效带宽从 16K 的 34.2 GB/s 跌到 23.8 GB/s，说明单步 KV 读取量（350 MiB/step，按 ~20–30 token/s 即 7–10 GB/s 持续，加上 Q8 dequant/Hadamard 0.27 ms、分页 KV 页表与 6 行 query 的重复读取）已触及内存/缓存子系统上限；Q8 KV 页大小 256、页表/地址翻译与更大工作集造成效率下降。
5. **KV Cache 容量不是瓶颈**：即使 32K，Q8_0 KV+indexer 仅 **394.5 MiB**，占 16 GB 内存 2.5%；64K 约 0.8 GiB，128K 约 1.6 GiB。真正限制是**每步 KV 读带宽**，故“卸载省内存”在 32K 及以下不是主要矛盾（见 §4.4）。

![注意力扩展](../results/figures/fig3_attention_scaling.png)

### 3.4 MoE 专家计算与 I/O：为什么不随上下文增长

- **DSP 侧专家计算平稳**：`MUL_MAT_ID_SLAB_NX` + `SWIGLU+MUL_MAT_ID_SLAB_N` 合计每步 11.9–13.8 ms（1K 13.60、2K 11.92、4K 12.08、16K 13.81、32K 13.73）。相邻差异主要来自 verify batch 行数（自适应草稿长度 k=3–5 → 4–6 行）和 expert union 大小，与上下文无关。
- **专家读取由路由分布与缓存命中决定**：MoE 每步需要读取的专家集合只取决于当前 4–6 个 verify token 的 top-8 路由并集（约 25–35 个/层）与 4K 上下文无关；稳定运行时日志显示每步 `pread_wall ≈ 1–3 ms`、`pmgmt/install ≈ 9–15 ms`、缺失读取约 2–7 MiB/步（专家池 9.3 GiB 命中率高）。16K/32K 的只读量并未增加，`pmgmt` 甚至因缓存变热而下降。
- **每请求固定首步开销**：日志中每次请求第一次 decode 有 `decode #1 ... pmgmt≈0.9–1.0 s`（prefill bank/shared pool 向 decode 窗口切换、槽位表安装与首批专家搬运），与上下文长度无关；它解释了：
  - TTFT − `prompt_ms` ≈ 0.9–1.1 s 的恒定差；
  - 32K/16K 请求平均 ms/step 高于稳态窗口（长请求中该 1 s 被 48–64 步分摊 + 首 20 步缓存预热）。
  这是独立于上下文的可优化点（例如预热复用或异步切换），但不属于长上下文掉速主因。

### 3.5 投机解码（DFlash2）的收益与成本

| 上下文 | 接受率 p_acc (accepted/draft) | 每步 token 数 1+5·p_acc | 草稿耗时占步比例（日志 `proc`） | 说明 |
|---|---:|---:|---:|---|
| 1K | 26.3% | 2.32 | ~4–6% | 每步 ~3–5 ms |
| 2K | 30.0% | 2.50 | ~4–6% | 草稿 5 调用/步 |
| 4K | 25.0% | 2.25 | ~5–7% | |
| 16K | 23.6% | 2.18（冷/热差异大） | ~6–7% | 冷启动缓存 miss 时自适应缩短草稿 |
| 32K | 35.1% | 2.75 | ~8%（14 call 共 ~94.5 ms → ~6.7 ms/步） | 验证 batch 6 行共享一次 KV 扫描 |

![接受率与步长](../results/figures/fig4_acceptance_vs_step.png)

- 草稿模型本身（5 层 2048 hidden）每步只占 **~5–7 ms**（8–9% 步长），不是主要瓶颈；上下文变长后验证成本上升主要来自 target 的 6 行 verify batch 仍执行同样的全 KV 扫描（KV 读可按行共享，因此 spec 的收益在长上下文反而更可期）。
- 实测 tok/s 差异的主因是 p_acc 随生成内容变化（19%–35%），而非 p_acc 随长度系统性下降；固定内容/固定问题后 p_acc 在 1K–4K 为 25%–30%，16K/32K 为 24%–35%。因此“投机收益随上下文下降”在本设备上**不成立**；相反在长上下文下，投机把一次昂贵的 KV 扫描摊销到 2–4 个 token 上。

### 3.6 归因小结（1K → 32K）

| 环节 | 1K (ms/步) | 32K (ms/步) | 新增 | 占新增比例（相对 1K） |
|---|---:|---:|---:|---:|
| Full-Attn `FLASH_ATTN_EXT`（KV 扫描） | 1.51 | 15.45 | **+13.94** | ~78% |
| QSA indexer / top-k / mask | 0.55 | 4.42 | **+3.87** | ~22% |
| Q8 KV Hadamard | 0 | 0.27 | +0.27 | ~1.5% |
| MoE 专家计算（DSP） | 13.60 | 13.73 | +0.13 | ~0.7% |
| GDN | 4.66 | 4.49 | −0.17 | −1% |
| Dense/HC/Norm | 29.17 | 28.71 | −0.46 | −2.6% |
| **DSP 合计** | **49.49** | **67.07** | **+17.58** | 100% |
| 稳态墙钟步长 | ~75 | ~89 | +14 | （DSP 增量部分与 host 等待重叠/噪声） |

> 结论：**长上下文掉速的物理根因是 QSA 稀疏掩码没有减少 FLASH_ATTN 的 KV 扫描宽度，导致每步 KV 读取 O(n_kv) 增长并在 32K 触及带宽上限；QSA indexer/top-k 本身也 O(n_kv)。MoE 专家计算与 GDN 等与上下文无关。**

---

## 4. 改进方向：QSA 块稀疏 KV 访问优化（深入评估）

### 4.1 为什么选它

实测瓶颈的唯一上下文增长项是 Attention/QSA（§3.6），且在 32K 已占总步长 22%（19.9/89 ms），在 64K/128K 会继续线性放大。KV Cache 内存仅 0.4–1.6 GiB，卸载不是当前主矛盾；投机解码草稿成本仅 6–7 ms/步，且其收益随上下文不降反升。因此优先消除 **“选 2048 个 cell 却扫描/读取全部 n_kv KV”** 的结构性浪费。

### 4.2 现状与目标

- 现状（32K，6 行 verify batch，Q8_0 KV）：
  - 逻辑 KV Cache：10 层 × 33,792 cell × 10,880 B/token ≈ **394.5 MiB**；
  - 每步 `FLASH_ATTN_EXT` 读取（按完整 KV 维度计）：**350.6 MiB/step**，15.45 ms，等效 23.8 GB/s；
  - QSA 已选出每行 2048 个 cell（`TOP_K+CONT` 输出 2051，mask 选中 2048），但 FA 内核仍按 `33792` 的全长读取/掩码。
- 目标：让 FA 只处理被选中的 block/cell（2048 个 cell，块大小 4，或按 64-token 超级块跳过全 `-inf` 块），把每步 KV 读取降到 **21.2 MiB**（−94%），保持数学等价（`-inf` 掩码与 gather 等价，无损）。

### 4.3 实现路径与代价模型

1. **方案 A（推荐，改动最小）：在 HTP `FLASH_ATTN_EXT` 内做 block-sparse 跳过**
   - 已有 `TOP_K_MASK` 融合产出 block/cell 选择位图（`htp-fusion.cpp` 已融合 TOP_K_MASK），将其按 64-token 超级块压缩为 block 列表传入 FA 内核；内核仅对非空块执行 DMA→VTCM→QK/softmax/PV。
   - 代价：每层仅需遍历/校验 33792/64=528 个块的位图（可预压缩为 32–513 个有效块列表），几乎无额外访存；无需 gather 拷贝。
2. **方案 B：先 gather 选中 2048 cell 的 K/V 再跑现有 FA**
   - 每步 gather 数据量：10 层 × 2048 × 10880 B = **21.2 MiB**；按 20–30 GB/s 估计 **0.75–1.1 ms/步**（含索引读取与 scatter/gather 启动开销取 1 ms）。
   - 需处理 Q8_0 页表/布局与 6 行 query 的共享，gather 可放入现有 `GET_ROWS`/`qwen4-kv-streamer` 路径（仓库 `bench/qwen4_kv_ufs_bench.cpp` 已有 QSA top-2048 block-sparse gather 微基准可复用）。
3. **下界**：2K 上下文（n_kv=2048，全部参与，无 top-k）实测 `FLASH_ATTN_EXT` = **2.31 ms**（F16；Q8 下应更低）。保守取 2.3 ms 作为 2048-cell 稀疏 FA 的执行下界，加 1 ms gather/block-skip 开销 ≈ **3.3 ms/步**。

| 上下文 | 稠密 KV 读取 (MiB/步) | 稀疏后读取 (MiB/步) | FA 实测/外推 (ms) | 优化后 FA+gather (ms) | 预计节省 (ms/步) | 稳态步长 (ms) | 预计 Decode 提速 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16K | 164.7 | 21.2 | 5.05 | 3.3 | 1.7 | 79 → 77.3 | **+2.2%** |
| 32K | 350.6 | 21.2 | 15.45 | 3.3 | **12.1** | 89 → 76.9 | **+15.7%** |
| 64K（外推*） | 701.2 | 21.2 | 35.1 | 3.3 | 31.8 | 109 → 77.3 | **+41%** |
| 128K（外推*） | 1402.5 | 21.2 | 74.3 | 3.3 | 71.0 | 148 → 77.3 | **+92%** |

\*64K/128K 按 16K→32K 实测 FA 斜率 0.581 ms/1K tokens 线性外推，未计入 32K 以上可能的带宽进一步劣化（实际收益可能更大）与 QSA top-k 还需的 8.8/17.7 ms/步（若仅优化 FA，QSA 选择本身仍随 n_kv 增长，可在下一步用分层粗筛/块级 top-k 压缩继续优化）。

### 4.4 与其它方向的量化对比

| 方向 | 预期收益 | 代价/风险 | 结论 |
|---|---|---|---|
| **QSA 块稀疏 FA（选定）** | 32K −12 ms/步（+16% Decode），64K/128K +41%/+92%；同时降低 KV 读带宽与能耗 | 需改 HTP FA 内核或 gather 路径；需保证与 `-inf` mask 逐位一致（可用现有 4K/16K 输出 hash 回归） | **收益/改动比最高，直接针对实测瓶颈** |
| KV Cache 卸载到 UFS | 32K 省 394.5 MiB（2.5% RAM），128K 省 1.5 GiB | KV 每步至少读选中 21.2 MiB，UFS 3–4 GB/s → 额外 5–7 ms/步（+冷启动延迟），若稠密读 350 MiB/步则不可行 | 不划算；容量当前不是约束 |
| 提高草稿接受率 / 调 n_max | p_acc 25%→40% 可使每步 token 2.25→3.0（+33%），但受模型/内容限制 | 需要更高质量草稿或用 DDTree/树验证；32K 时草稿仅占 7%，接受率靠内容 | 值得做但非掉速根因；与稀疏 FA 正交，可叠加 |
| 降低 QSA top-k 预算（如 2048→1024） | 影响 FA 选中量，但当前 FA 扫描全长，单独改预算几乎不省 FA 时间；需与稀疏内核配合 | 质量风险（长文检索） | 仅在实现稀疏 FA 后作为二阶旋钮 |

### 4.5 落地建议（可执行）

1. 在 `ggml/src/ggml-hexagon/htp/flash-attn-ops.c` 增加 block-sparse 路径：输入 top-k mask/block list（由现有 `TOP_K_MASK` 融合产出），对全 `-inf` 的 64-token block 跳过 K/V DMA 与 QK/softmax/PV；6 行 verify query 共享同一 block list。
2. 或在 `llama-context`/Qwen4 graph 中把 QSA 选中 cell 先 `GET_ROWS` 成连续 2048-cell 紧凑 KV（Q8_0 保持 Hadamard 变换后格式），再调用现有 FA；先做方案 B 验证收益（改动集中在 graph/fusion，不动 FA 内核），再决定是否把跳过下沉内核。
3. 验收：与当前 v0.5.7 在相同 prompt（1K/4K/16K/32K）逐 token 输出 SHA256 对比（greedy），并复测 profile 中 `FLASH_ATTN_EXT` 维度/耗时由 `n_kv` 降为 2048；注意 Q8 KV 的 Hadamard 旋转与 128B cache line 对齐。

---


## 5. 局限性与说明

- **单设备单次会话**：所有数据来自同一台 SM8975 QDC 设备，绝对 tok/s 会受设备温度/系统负载影响；已用 3 次重复取中位数、请求间避免并发，并通过 `dmesg`/温度检查（32–42 °C，无热降频）。
- **Profile 开销**：profile 模式下 host 记录使 wall 变慢（如 1K profile predicted 14 tok/s vs 基线 30），因此绝对速度用非 profile 基线；拆解用 DSP `usec` 相对值，且不同长度 profile 的 verify 行数（4–6）存在波动（MoE/Dense ±10–15% 噪声），但 Attention/QSA 的单调增长远大于噪声。
- **KV 类型切换**：1K–8K 为 F16（`-c 8192`，App 默认策略），16K/32K 按 App >8K 策略切 Q8_0；Q8 已减半 KV 字节，若 16K/32K 仍用 F16，Attention 耗时/掉速会更严重。
- **32K 外推**：64K/128K 的 FA 时间由 16K→32K 实测斜率线性外推，未实测（32K Prefill 已需 55–77 s，128K 单次 Prefill 约 6–8 min，超出当前免费会话的便捷范围）；外推值已在表中标 `*`。
- **Prompt/模板**：基线用 raw `/completion` 控制精确 token 数；1K 用 `/v1/chat/completions` 交叉验证（31.2 tok/s、37.8% 接受率）结论一致。不同文本内容的 DFlash2 接受率差异（19%–35%）会改变表面 tok/s，报告用 ms/step 与分解数据消除该混淆。

---

## 6. 交付物清单

| 路径 | 内容 |
|---|---|
| `REPORT.md` / `report.html` | 本报告（HTML 版含内嵌图） |
| `../results/summary_baseline_v2.csv` | 1K–32K 基线汇总（TTFT/Prefill/Decode/接受率/ms per step） |
| `../results/baseline_v2.jsonl` | 每次请求原始 timings |
| `../results/ttft_v2.jsonl` | 1K/2K/4K 流式 TTFT 原始测量 |
| `../results/profile_breakdown.csv` | 每步 HTP 算子分阶段耗时 |
| `../results/attention_scaling.csv` | KV 维度/缓存量/FA 时间/等效带宽/QSA 时间 |
| `../results/improvement_qsa_projection.csv` | 稀疏 FA 改进收益测算 |
| `../results/fig1..4_*.png` | 基线、每步拆解、注意力扩展、接受率与步长 |
| `../results/traces/prof_*.txt.gz` | DSP 逐算子原始 profile（1K/2K/4K/16K/32K，压缩后 ~4.4 MB） |
| `../results/logs/*.log` | 选定的 llama-server 原始日志（MoE I/O、步长窗口、草稿统计） |
| `../results/prompts/` | v2 提示词与请求 JSON |
| `../results/integrity/sha256_phone.txt` + `SHA256SUMS` | 44/44 文件完整性校验记录 |
| `../experiments/run_qwen4_server.sh` | 手机端 App-parity 启动脚本 |
| `../experiments/bench_v2.py`, `measure_ttft_v2.py`, `analyze_v2.py`, `make_prompts_v2.py`, `project_qsa.py` | 基准 / TTFT / 分析 / 提示词 / 收益测算复现脚本 |
| `../experiments/v057_build_cmake.patch` | v0.5.7 在 SDK 6.7 工具链下的构建补丁（禁用 OpenCL/测试、仅 v79/v81/v85 skel） |

## 7. 后续跟进实验（2026-12-23）：稀疏 FA 落地复测与投机验证策略

> 原始数据与脚本见 `../results/followup_2026-12-23/` 与 `../experiments/`；以下全部为同机同配置实测。

### 7.1 稀疏 FA 内核改进的严格 A/B（结论：机制有效，端到端收益不成立）

上一轮提出并实现了两处实验性改动（默认关闭，见 `../experiments/v057_build_cmake.patch` 之外的 `sparse_exp/code_changes.patch`）：
1. 图级：投机 verify 的 6 行 query 拆成 6 次单行 FA（`LLAMA_Q4_QSA_ROW_FA=1`）；
2. 内核级：HTP HMX FA 在多行 mask 稀疏压缩失败时内核内逐行重试（≤8 行）。

本轮在固定草稿宽度（`LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0`、`n_max=5` → 每步 6 行验证）、32K 上下文、`CTK/CTV=q8_0` 下，对**旧/新 v85 内核**做交错 A/B（同 host 二进制、同参数，各 2 次重复）：

| 内核 | 每 verify 步 ms（2 次） | 输出 md5 / 长度 | draft_n / accepted |
|---|---:|---|---|
| 旧 v85 | 94.3 / 95.4 | `004f…` / 521 | 228 / 80 |
| 新 v85 | 101.5 / 88.9 | `b56f…` / 526 | 231 / 80 |

- **性能**：新旧每步耗时无可分辨差异（一轮快、一轮慢），并且设备基线负载很高（load ≈48，prefill 在 370–640 tok/s 间波动 1.7 倍），端到端收益无法从噪声中确认。上一轮观察到的 "FA 15.5→8.6 ms/步" 是算子层面的真实节省，但被内核内逐行循环等开销抵消，端到端只有个位数百分比以内的影响。
- **数值等价性**：新旧输出首次分歧在第 400 字符处，旧版 "two themes" vs 新版 "two recurring texts"，随后若干 token 不同（len 521 vs 526，draft_n 228 vs 231）。作为对照，**2K 输入（KV < 2048，不触发稀疏路径）时新旧内核输出 md5 完全一致**。说明差异来自稀疏路径的浮点累积顺序，在 greedy 解码接近相等的候选处翻转了 1 个 token，不是内存写坏或 bug；但这意味着严格等价性无法保证，作为商用优化需要更高精度验证或概率容差评估。
- **结论**：该方向已按实测如实修正——理论下界 +15.7% 是"6 行共享同一份 2048 KV"的乐观模型；按行拆分后每行各读 2048，总读取量是 6×21.2=127 MiB（基数 350.6 MiB 的 36%），实测端到端收益仅个位数且不显著。**不作为主改进继续**，仅保留代码与数据供参考。

### 7.2 投机解码：草稿宽度扫描与 DDTree 树状验证（本轮正向结论）

按 §4.4 与 §3.5 的分析，真正的杠杆是"每步产出的 token 数"而不是继续压缩 attention 时间。本轮在相同提示词、相同配置下测试：

**a) 链式草稿宽度 `n_max` 扫描（4K 上下文，固定自适应关闭）**

| n_max（验证行数） | 每步产出 tokens | 接受率 | 每步 ms | Decode tok/s |
|---:|---:|---:|---:|---:|
| 3 | 2.29 | 44.4% | 74.9 | 30.8 |
| 4 | 2.29 | 33.0% | 86.5 | 26.8 |
| 5 | 2.25 | 25.4% | 83.4 | 26.9 |
| 6 | 2.17 | 20.5% | 154.2 | 14.1 |
| 8 | 2.29 | 18.8% | 197.0 | 11.6 |

- 增大 `n_max` 并不能提高每步产出（额外草稿几乎全被拒绝），反而在 **验证行数超过 6（n_max≥6）后每步耗时翻倍**（HTP 路径/窗口规划的临界点）。所以不能靠加宽度，**6 行是当前快路径上限**。

**b) DDTree 树状验证（`--spec-ddtree`，每步仍限制在 6–8 个验证行内）**

| 上下文 | 配置 | 每步产出 | 接受率 | 每步 ms | Decode tok/s |
|---|---|---:|---:|---:|---:|
| 4K | 链式 n5 | 2.25–2.29 | 25% | 83.8 | 26.9 |
| 4K | DDTree n8 | 2.78 | 37.3% | 85.7–99.3 | 28.0–32.5 |
| 16K | 链式 n5 | 2.03 | 21.2% | 90.9 | 22.4 |
| 16K | DDTree n8 | 2.00 | 21.2% | 87.9 | 22.8 |
| **32K** | **链式 n5** | **2.67** | **34.6%** | **89.7** | **29.7** |
| **32K** | **DDTree n8** | **4.00** | **62.3%** | **97.6** | **41.0** |
| 32K（App 默认，仅 io-adaptive） | 链式 n5 | 2.67 | 34.6% | 93.0 | 28.7 |
| 32K（App 默认，仅 io-adaptive） | DDTree n8 | 4.00 | 62.3% | 98.1 | **40.8** |

- **32K 交错 A/B 3 轮**（同权重、同 prompt、自适应关）：链式 30.9 / 29.7 / 23.2 tok/s，DDTree **40.7 / 41.0 / 41.4 tok/s**；每步产出从 2.67 提到 4.0，接受率从 34.6% 提到 62.3%，步耗只增加约 8 ms（89.7→97.6 ms），**Decode 稳定 +38%**（仅 io-adaptive 的 App 默认设置下 +42%）。
- **16K 持平**（2.0 vs 2.03 tok/step），说明树状验证的收益依赖长上下文中草稿与目标分布的关系；在 16K 该提示上分支覆盖没有带来更多接受。
- DDTree 日志显示 32K 时 64.5% 的调用走了链式快路径（`chain_fastpath=40`），树步 22 次、分支获胜 6 次(`branch_wins=6`)，最终 96/154 接受；即"树只在链式不确定时展开"。
- 代价：DDTree 输出文本长度不同（526 vs 551）且生成内容不同（树探索了不同分支，属于不同但合法的 greedy 输出路径），因此不是逐 token 等价的同一程序输出；它是解码策略层面的改变，不改变模型数学定义，但会改变生成的具体 token 序列。若要用于生产，需要做质量评测，不过表面上文本内容与答案一致。

### 7.3 对原报告结论的修正

- 原 §4 的"QSA 稀疏优化收益 +16%"是基于"6 行共享一份选中 KV"的乐观下界，**未落地达到**；实测仅在内核算子级（FA 时间 −32%~−44%），端到端不显著，且引入浮点顺序差异。
- 原 §4.4 "把每步产出从 2.67 推到 3.5+" 的判断被验证：**DDTree 在 32K 把每步产出推到 4.0，Decode 实测提升 38~42%**，是本轮最有实际价值的改进方向；代价是 32K 输出序列与链式不同（策略改变），16K 无明显收益，4K 小幅提升。

### 7.4 补测：接受率自适应草稿宽度（`LLAMA_SPEC_ADAPTIVE=1`）

之前 §7.2 表中标为“自适应开（App 默认）”的那组，日志只显示 `io-adaptive spec enabled`，**按接受率动态调整草稿宽度的控制器默认关闭**；App 侧仅默认开启 `spec_io_adaptive`。本节补测真正的宽度自适应（`LLAMA_SPEC_ADAPTIVE=1`，以及同时关闭 io-adaptive 的隔离组），4K 与 32K 各 2 轮交错，其余配置（`CTX_SIZE`、Q8 KV、`n_max`、prompt）不变。

| 上下文 | 配置 | 每步 token | 接受率 | 草稿数 draft_n | 步数 | 每步 ms（两轮） | Decode tok/s（中位） | 输出长度 |
|---|---|---:|---:|---:|---:|---|---:|---:|
| 32K | 仅 io-adaptive（App 默认） | 2.72 | 36.0% | 225 | 47 | 95.4（89.3–101.4） | 28.6 | 526 |
| 32K | 宽度自适应 **开** | 2.42 | 45.5% | 165 | 53 | **81.6**（80.8–82.3） | **29.6** | 505 |
| 32K | 宽度自适应开 + 关 io-adaptive | 2.51 | 46.1% | 167 | 51 | 105.0（82.4–127.6） | 25.1 | 505 |
| 32K | DDTree n8 + 宽度自适应 | **4.00** | 62.3% | 154 | 32 | 100.3（99.2–101.5） | **39.9** | 551 |
| 4K | 仅 io-adaptive（App 默认） | 2.27 | 26.4% | 272 | 56 | 84.3（80.2–88.4） | 26.9 | 606 |
| 4K | 宽度自适应开 | 2.25 | 38.6% | 184 | 57 | **73.6**（71.8–75.3） | **30.6** | 594 |
| 4K | 宽度自适应开 + 关 io-adaptive | 2.13 | 35.2% | 193 | 60 | 85.6（85.2–86.0） | 24.9 | 628 |
| 4K | DDTree n8 + 宽度自适应 | 2.33 | 37.8% | 193 | 55 | 78.5（77.8–79.1） | 29.7 | 620 |

- **宽度自适应做了什么**：日志显示 `adaptive spec enabled: n_min=3, n_base=5, n_max_cap=5`。它在接受率 EMA 变低时把每步草稿数从 5 收缩到 3–4（32K 下平均草稿 165/53≈3.1，即从 5 每次降到 3），接受率高时再扩回 5；因此接受率从 36% 升到 45.5%、每步耗时从 95.4 降到 81.6 ms，**32K Decode 28.6 → 29.6 tok/s；4K 26.9 → 30.6 tok/s（+13.7%）**。
- **每步产出未增反降**：宽度自适应是“少承诺、少浪费验证行”的自适应收缩——降低了验证成本，但每步输出从 2.72 → 2.42（32K）、2.27 → 2.25（4K）。所以它主要改善短-中长度和波动内容，**在 32K 上收益很小（+3.4%），且低于 DDTree 的 +42%**；两者机制正交：宽度自适应节省无效验证行，DDTree 提高有效分支覆盖率。2 轮重复中输出 md5 各自稳定（宽度自适应 `1b7e…`，DDTree `c59a…`），但与未开宽度自适应的 `b56f…` 不同——因为实际提交的 token 数量与验证形状改变，属于解码策略/执行粒度变化，不是精度 bug。
- `LLAMA_SPEC_IO_ADAPTIVE=0` 的隔离组反而更慢（每步 105.0 vs 81.6 ms，且两轮 82.4 与 127.6 波动大、设备负载仍高 load≈48–49）：io-adaptive 在 32K 可用专家窗（W=236，max_rows=6）下默认没必要关闭；单独看宽度自适应没有叠加收益。
- **汇总（32K 同 prompt，2 轮中位）**：仅 io 28.6 → 宽度自适应 29.6 → DDTree+宽度自适应 39.9；DDTree 在本轮仍是唯一两位数收益（+40% 相对 28.6）。

数据：`../results/followup_2026-12-23/adaptwidth_summary.csv`、`ab_adaptwidth_32k.jsonl`、`ab_adaptwidth_4k.jsonl`；脚本 `../experiments/ab_adaptwidth.py`。
