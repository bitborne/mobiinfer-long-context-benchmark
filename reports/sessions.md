# 实验记录（第 1–8 次按次详解）

本页把 2026-12-22 至 2026-12-24 的 **8 次记录**（7 次 QDC 真机记录，跨 5 个 QDC 会话、2 种 SoC；外加 1 次离线复盘）逐次展开：每次交代**对比场景、打开了/关闭了哪些开关、替换了哪些库、改了哪些代码、每张表和每张图怎么读，以及给老师汇报的串词**。

首次阅读或准备汇报，建议先看 **[汇报导航 `guide.html`](guide.html)**（含路线表、基线开关总表、代码改动清单和 FAQ）。

| 记录 | 时间 | QDC 会话 / 设备 | 主题 |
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
- **会话/设备**：sa1142216（第 1 次会话）
- **目标**：建立 1K–32K 的 Qwen4-35B-A3B Q2_K 真机基线，定位长上下文 Decode 掉速的来源，并筛出值得深入的方向。
- **场景概要**：SM8975（16 GB，HTP v85），QDC 会话 `sa1142216`；stock v0.5.7；提示用 v2 提示族 `req2_{tag}_128.json`（`n_predict=128, temp=0, seed=42, cache_prompt=false, ignore_eos=true`）；六档实测 prompt token 945/1991/4090/7937/15983/33727；每档先 1 次 warmup（rep=-1），再 3 次正式测量（在档位间交错），汇总取中位数。TTFT 用 `req2_*_stream.json`（`stream=true`、取首个非空白 content）在 1K/2K/4K 测量。profile 另用 `req2_*_32.json`（32 token）抓五档 trace。

### 对比场景与实验设计
- **`CTX_SIZE` 与 KV 精度分档**：1K–8K 均在 `CTX_SIZE=8192` 下运行、用脚本默认的 **`CTK/CTV=f16`**（F16 KV）；16K 用 `CTX_SIZE=32768 CTK=q8_0 CTV=q8_0`，32K 用 `CTX_SIZE=34048 CTK=q8_0 CTV=q8_0`（34048 给 33727 prompt + 128 输出留余量）。因为 KV 精度不同（F16 vs Q8_0），比较跨长度 KV 访存字节数时要注明 KV 类型，时间则以实测算子 ms 为准。
- **投机与自适应**：`SPEC_DRAFT_N_MAX=5`（6 行验证），链式（无 `--spec-ddtree`），未手动设 `LLAMA_SPEC_ADAPTIVE`（CLI 默认 false），保留 `LLAMA_SPEC_IO_ADAPTIVE=1`（默认开）。
- **“每 verify 步 ms”算法**：`predicted_ms / (predicted_n - draft_n_accepted)`；Decode tok/s 是服务端 `predicted_per_second`（128 token 总均值，不是末段稳态）。因此 32K 请求平均 109.5 ms/步里包含了前段回退多、后段回退少的混合，稳态窗口约 89 ms/步。

### 打开/关闭了哪些开关（含换库）
- **未改任何源码、未换库**：全部使用 stock v0.5.7（commit `9e44f47`）交叉编译出的 `llama-server` 与 v85 skel。
- 唯一改动的“开关”是启动上下文 `CTX_SIZE`（8192 / 32768 / 34048）和对应的 `CTK/CTV`（f16 → q8_0），以及测量时的 `GGML_HEXAGON_PROFILE=1`（仅 profile 请求开，基线请求关）。
- MoE 相关基线开关全按 App Qwen4 16 GB 配置固化：`LLAMA_MOE_DECODE_WINDOW=236`、`LLAMA_MOE_IO_THREADS=8`、lookahead prefetch 开（depth 4、horizon 2、自适应开）、`-b 1024 -ub 1024`、`-t 4`、`-fa on`、`--temp 0`。

### 修改了哪些代码
- **性能代码零改动**。唯一源码构建补丁是 `v057_build_cmake.patch`（删去 `CMakeLists.txt` 的 v73/v75 skel 编译行）加 `-DGGML_OPENCL=OFF`，目的是让 v0.5.7 在 SDK 6.7 / NDK r29 下顺利编出 `llama-server` 和 v85 skel，不改变任何运行期算子逻辑。

### 做了什么
1. 在 x86_64 上用 v0.8 工具链镜像（Hexagon SDK 6.7）交叉编译 MobiInfer v0.5.7（只编 v79/v81/v85、关 OpenCL）；遇到 v0.7/SDK 6.6 编不过 v85 HVX intrinsic、v85 HAP 探针与 NDK r29 不兼容两个坑，均绕过后得到可用 `llama-server`。
2. 把 24 GB 模型（主模型 13.2 GB + 40 层外置专家 10.57 GB + DFlash2 草稿 328 MB + mmproj）传到手机，44 个文件 SHA256 与官方清单逐一校验一致。
3. 固定运行配置（HTP0、-ngl 99、-fa on、greedy、DFlash2 `n_max=5`、MoE 窗口/预读/线程参数按 App 默认固化），构造 6 档提示（945 / 1991 / 4090 / 7937 / 15983 / 33727 tokens）。
4. 测基线：每档 1 次预热 + 多次重复；另用流式请求测 1K/2K/4K 首字延迟。
5. 用引擎自带 `GGML_HEXAGON_PROFILE=1` 在每个 HTP 算子前后读硬件计时器，抓 1K/2K/4K/16K/32K 五档逐算子 trace；按算子名归类为 MoE / Dense / GDN / Full-Attn / QSA / Hadamard。
6. 分析 `FLASH_ATTN_EXT` 的张量维度，确认 QSA top-k 只写 `-inf` mask、KV 扫描长度没有缩短。
7. 撰写完整报告、实验方法、简版报告，并搭建本成果仓库与 GitHub Pages。

### 关键数据与逐表解读

**六档基线（v2 中位数）**

| 输入 | 实测 tokens | 首字延迟 | Prefill | Decode | 每 verify 步 |
|---|---|---|---|---|---|
| ~1K | 945 | 2.10 s | 783 tok/s | 30.6 tok/s | 74.7 ms |
| ~2K | 1991 | 3.34 s | 831 tok/s | 32.0 tok/s | 77.0 ms |
| ~4K | 4090 | 5.97 s | 846 tok/s | 27.5 tok/s | 80.3 ms |
| ~8K | 7937 | — | 804 tok/s | 29.6 tok/s | 79.0 ms |
| ~16K | 15983 | — | 714 tok/s | 24.6 tok/s | 88.2 ms |
| ~32K | 33727 | — | 521 tok/s | 24.4 tok/s | 109.5 ms（稳态约 89） |

> **表注与读法**：
> - **怎么读**：Prefill 是 128-token 请求里的 `prompt_per_second`，Decode 是 `predicted_per_second`（平均接受率下每步约 2.2–2.7 token）。
> - **两个关键坑（汇报时主动交代更稳）**：① 32K 的 Prefill 521 tok/s 里混入了约 **26 s thermal-guard 降温暂停**，扣除后纯计算约 680–700 tok/s；② 32K 的 109.5 ms/步是这台云机高负载时的中位数，第 6 次在同型号机器另一会话复测同配置 32K 稳态约 80 ms/步。
> - **为什么 1K→2K Decode 反而从 30.6 升到 32.0 tok/s**：ms/步只从 74.7 涨到 77.0（+3%），但 2K 这条文本内容的草稿接受率更高，每步多产出 token 抵消了步耗上涨——这正是后来做严格 A/B 时必须看“每步 ms”和“接受率”两列的原因。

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

> **表注与读法**：
> - **口径**：单位都是 DSP 上算子执行的 ms/步（用 `GGML_HEXAGON_PROFILE` 硬件计时汇总），**不含主机侧等 HTP 与等 IO 的间隙**，所以表中 DSP 合计（49.5→67.1 ms）小于端到端实测步耗（74.7→109.5 ms），差值主要是主机调度、提交间隙和 MoE IO 等待。
> - **桶口径注意**：本表是第 1 次按 `profile_breakdown.csv` 聚合的，`FullAttn_FA` 的 `FA_op_count_per_step` 为 11.8–13.7，**包含部分草稿模型 FA 调用**，所以 32K FA 是 15.45 ms；第 6 次精细分桶只算目标模型 10 个 256 维层时是 13.60 ms。讲给老师说“含草稿聚合桶 15.45 / 纯目标层 13.60”即可对得上。

### 图与怎么看图

![基线速度随上下文长度变化（左：Prefill 与首字延迟；右：Decode 速度与每步耗时）](../results/figures/fig1_baseline.png)

> **图注**：**左图**：横轴为上下文档位；蓝圆实线（左轴 tok/s）Prefill 在 4K 见顶（846 tok/s）后下降，紫方块虚线（右轴秒）TTFT 在 1K/2K/4K 为 2.10/3.34/5.97 s。**右图**：绿圆实线（左轴）Decode tok/s 总体下行，红三角虚线（右轴 ms/步）每步耗时在 16K、32K 抬升。**讲法**：“两条线的分叉说明 Decode 掉速是每步验证变贵造成的。”

![每步 HTP 算子耗时拆解（堆叠柱状图，5 档 profile 请求）](../results/figures/fig2_step_breakdown.png)

> **图注**：堆叠柱从下往上：MoE、Dense/HC/Norm、GDN 的厚度从 1K 到 32K 几乎不变（底座平）；顶部新增的厚度几乎全部来自橙色 Full-Attn（1.5→15.5 ms）与红色 QSA（0.55→4.42 ms）。柱顶 49.5/44.9/48.6/56.1/67.1 是每步 DSP 算子总耗时。

![注意力 KV 扫描与 QSA 开销随扫描 KV 长度的增长](../results/figures/fig3_attention_scaling.png)

> **图注**：横轴注意不是 prompt 长度，而是 HTP FA 实际扫描的 KV 长度（按块 padding 后的 cell 数 1024→33792）；红线（FA）在 16K→32K 段急剧变陡（5.05→15.45 ms/步），等效带宽已达 ~23.8 GB/s（内存带宽墙）。橙线 QSA 合计涨到 4.42 ms/步。

![草稿产出近似与每步耗时：Decode 变慢主要来自步耗而非接受率](../results/figures/fig4_acceptance_vs_step.png)

> **图注**：蓝菱形线（`1+5×p_acc` 近似）贴近底部、全档约 2.2–2.7，说明每步产出 token 数没有随上下文大幅变化；红三角虚线（右轴 ms/步）持续抬升，与绿色 Decode tok/s 下行呈镜像关系。

### 给老师怎么讲（本节串词）

> “这部分回答老师的第 1 和第 2 个问题：基线怎么变、为什么变慢。我们把六档输入跑下来，再把每一步在 NPU 上的算子用硬件计时器拆开。结论很清楚：模型里 30 层线性注意力和 MoE 专家计算都不随历史长度变贵，只有那 10 层全注意力在扫 KV——虽然 QSA 每一步只挑出 2048 个位置，但它只是写一个掩码，FlashAttention 内核还是把全部 KV 扫了一遍。32K 每步光 KV 就要读约 350 MB，等效带宽约 24 GB/s，已经顶到内存带宽墙。这也解释了为什么 KV 只有 394 MB、根本不用卸载到闪存，真正的问题是读带宽而不是容量。”

### 结论

- Decode 随上下文的增量几乎全部来自全注意力 KV 扫描和 QSA indexer；MoE、GDN、Dense 基本不随长度变化。
- 根因：QSA 每步只选 2048 个位置，但 `FLASH_ATTN_EXT` 仍扫描完整的 33792 个 KV（32K 时约 350.6 MiB/步），已到带宽级瓶颈；KV 总量仅 394.5 MiB，不是容量问题。
- 提出 QSA 块稀疏 KV 访问方向（当时测算是 32K 约 +16%）；下一轮用实验验证。

### 原始数据、脚本与相关报告
**数据与补丁**：
- [六档基线原始记录](../results/baseline_v2.jsonl)
- [首字延迟流式记录](../results/ttft_v2.jsonl)
- [汇总表](../results/summary_baseline_v2.csv)
- [每步耗时拆解表](../results/profile_breakdown.csv)
- [注意力随长度变化](../results/attention_scaling.csv)
- [逐算子 trace（5 档压缩）](../results/traces/)
- [服务端日志（12 份）](../results/logs/)
- [44 个模型文件校验](../results/integrity/)

**脚本**：
- [make_prompts_v2.py](../experiments/make_prompts_v2.py)
- [bench_v2.py](../experiments/bench_v2.py)
- [measure_ttft_v2.py](../experiments/measure_ttft_v2.py)
- [analyze_v2.py](../experiments/analyze_v2.py)
- [project_qsa.py](../experiments/project_qsa.py)
- [run_qwen4_server.sh](../experiments/run_qwen4_server.sh)
- [构建补丁 v057_build_cmake.patch](../experiments/v057_build_cmake.patch)

**报告**：
- [完整实验报告](report.html)
- [简版报告](plain-report.html)
- [实验方法与原理](experiment-method.html)

<a id="s2"></a>

## 第 2 次：稀疏 FA 落地——图级按行拆分与 HTP 内核逐行回退

- **时间**：2026-12-22 22:00 – 12-23 00:30
- **会话/设备**：sa1143615（第 2 次会话）
- **目标**：按第 1 次的方向做 QSA 稀疏注意力：让 FA 只算被选中的 KV，看端到端能快多少。
- **场景概要**：SM8975 / HTP v85，新 QDC 会话 `sa1143615`；32K 场景（`CTX_SIZE=34048`，Q8_0 KV），对比 stock、图级按行拆 FA、HTP 内核逐行回退三组。测量用 profile 模式（`GGML_HEXAGON_PROFILE=1`）看算子耗时，同时跑非 profile 的 warm 请求看端到端 ms/步。

### 对比场景与实验设计
- 本轮是**探索性初测，不是严格 A/B**：未固定草稿宽度自适应（`LLAMA_SPEC_ADAPTIVE`/`LLAMA_SPEC_IO_ADAPTIVE` 保持默认），导致部分重复间接受草稿宽度变化影响，输出 md5 不稳定；且测试时设备 `load average` 高达约 **48**，端到端单次波动可达 10–15 ms。
- 所以本轮读数只看**方向性信号**（FA 算子确实能降到 8.6–10.5 ms/步），端到端到底赚不赚留给第 3 次严格 A/B 裁定。

### 打开/关闭了哪些开关（含换库）
- **基线**：stock host `libllama.so` + stock v85 skel，`LLAMA_Q4_QSA_ROW_FA` 不存在（或未开）。
- **图级拆分实验组**：换 C1 编译出的 host `libllama.so`，启动 env 设 **`LLAMA_Q4_QSA_ROW_FA=1`**，HTP skel 用 stock v85。
- **内核逐行回退实验组**：换回 stock host（不拆图），只换 C2 编译出的 **`libggml-htp-v85.so`**（DSP skel 内部自动在压缩失败时逐行重试，无额外 env 开关）。

### 修改了哪些代码
- **C1（`src/models/qwen4exp.cpp`）**：`build_attn_qsa` 中当 `LLAMA_Q4_QSA_ROW_FA=1` 且 `1 < top_k->ne[1] <= 8`、`ne[3]==1` 时，把 `q` 和 `kq_mask_top_k` 按 query 行用 `ggml_view_*` 切片，循环调 `n_tps` 次 `build_attn_mha`，再 `ggml_concat` 拼接。限制 `<=8` 是为了避开大行数 prefill 的崩溃。
- **C2（`ggml/src/ggml-hexagon/htp/flash-attn-ops.c`）**：`hmx_flash_attn_ext` 多行子块压缩失败（`n_chunks==0`）后，若 `1 < sub_rows_q <= 8`，逐行（`g=1`）调 `fa_scan_compact_sparse_runs` + `fa_hmx_run_sparse_subblock`；全行成功才 `q_start += sub_rows_q` 跳过原块，任一行失败落回稠密分支整体覆盖重算。
- 两处完整 diff 在 [code_changes.patch](../results/followup_2026-12-23/code_changes.patch)。

### 做了什么
1. 图级尝试：在 `src/models/qwen4exp.cpp` 里把 verify 的 6 行 query 拆成 6 次单行 FA（新开关 `LLAMA_Q4_QSA_ROW_FA=1`，默认关）；行数 >8 的 prefill 会崩，故限制 `top_k->ne[1] <= 8`。
2. 内核尝试：在 `ggml/src/ggml-hexagon/htp/flash-attn-ops.c` 中，当 HMX FA 的多行 mask 稀疏压缩不满足（超过 VTCM mask 缓冲）时在内核里逐行重试（≤8 行）。
3. 构建带新内核的 v85 skel 与实验版运行包，在 32K 下用 profile 模式对比 FA 算子耗时。
4. 发现新内核让 FA 从 15.5 ms/步降到 8.6 ms/步（−44%），但端到端是否受益要看整步耗时；这一轮设备负载已经在 48 左右，整步波动大。

### 关键数据与逐表解读

**32K 稀疏 FA 算子级与端到端（第 2 次会话 初测）**

| 配置 | FA ms/步 | DSP 合计 ms/步 | 端到端 ms/步（两次） |
|---|---|---|---|
| 基线（稀疏关） | 15.47 | 68.3 | 95.3 / 112.5 |
| 图级按行拆分 | 10.52 | 63.3 | 98.4 / 106.8 |
| 内核逐行回退 | 8.63 | 61.4 | 91.3 / 90.8（噪声大，待复核） |

> **表注与读法**：
> - **三行各自的看点**：第 2 行（图级拆分）FA 从 15.47 降到 10.52 ms（−32%），DSP 合计也从 68.3 降到 63.3 ms，但**端到端 ms/步完全没赚**（基线 95.3/112.5，图级 98.4/106.8，区间重叠）。原因：把 1 次多行 FA 拆成 6 次单行 FA，计算图多出约 50 次 HTP 算子调度与 `VIEW/CONCAT` 开销，每次 HTP 往返固定开销把省下的算子时间吃光了。
> - **图级拆分的一个亮点**：它的输出 md5 与基线**完全一致**（因为选中的 KV 掩码完全没改，只是把同一批行分开算再拼回），所以它的失败纯碎是调度开销问题，不是精度问题。
> - **第 3 行（内核逐行回退）**：不拆图，在 DSP 内核里重试，所以只多出 DSP 内部处理、不增加主机往返——FA 降到 8.63 ms/步（−44%），端到端 warm 两次 91.3/90.8 ms 看似比基线快，但基线本身有 95.3/112.5 的大波动、且草稿宽度自适应开着，必须到第 3 次关掉自适应严格 A/B 才算数。

### 给老师怎么讲（本节串词）

> “基线指出 KV 扫描是瓶颈后，我们第一个尝试就是让注意力别扫未选中的 KV。两条路：在计算图上把 6 行拆成 6 个单行 FA，或者不改图、直接在 DSP 内核里做稀疏压缩失败后的逐行重试。两条路都证明了一件事：**HTP 的稀疏 FA 内核是真的能把算子时间砍下来的**（15.5 降到 10.5 甚至 8.6 ms）。但图级拆分被多出来的主机往返吃掉了收益；内核版初测看着快一点，但当时手机负载在 48 左右、草稿宽度还在自适应变，所以我们没急着下结论，下一轮固定宽度重测。”

### 结论

- 机制成立：稀疏路径确实能把 FA 算子的时间降下来。
- 图级拆分虽然 FA −32%，但多出约 50 次 HTP 调用，端到端基本持平；内核版初测看似 +4~5% 但设备负载高、输出 md5 不稳定，必须固定草稿宽度再做严格 A/B。

### 原始数据、脚本与相关报告
**数据与补丁**：
- [图级拆分 off trace（prof_sparse_off.txt.gz）](../results/traces/prof_sparse_off.txt.gz)
- [图级拆分 on trace（prof_sparse_on.txt.gz）](../results/traces/prof_sparse_on.txt.gz)
- [内核逐行回退 trace（prof_sparse_kernel.txt.gz）](../results/traces/prof_sparse_kernel.txt.gz)
- [源码改动合并 patch（含 C1 图级拆分与 C2 内核逐行回退，未提上游）](../results/followup_2026-12-23/code_changes.patch)
- [源码改动与初测说明 PROGRESS.md](../results/followup_2026-12-23/PROGRESS.md)

<a id="s3"></a>

## 第 3 次：稀疏 FA 严格 A/B、草稿宽度扫描、DDTree 与宽度自适应

- **时间**：2026-12-23 12:20–14:25
- **会话/设备**：sa1145106（第 3 次会话）
- **目标**：给稀疏 FA 一个干净的裁定；同时扫描投机解码的草稿宽度并测试树状验证（DDTree），寻找真正能提高每步产出的策略。
- **场景概要**：SM8975 / HTP v85，QDC 会话 `sa1145106`。严格 A/B 与宽度扫描/DDTree 全部统一 `CTK=q8_0 CTV=q8_0`，提示 `req2_{4k,16k,32k}_128.json`（128 输出 token）。每轮交错跑对照组与实验组（先 A 后 B），每档每次启动都先 1 次 warmup（rep=-1）再正式测量（rep≥0）。

### 对比场景与实验设计
- **稀疏 FA 严格 A/B**：`CTX_SIZE=34048`，`SPEC_DRAFT_N_MAX=5`（固定 6 行 verify），`LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0`（两个自适应都显式关，保证验证行数恒定），host `libllama.so` 不动，只换 v85 skel `.so` 文件。
- **链式 `n_max` 扫描**：4K（`CTX_SIZE=8192`），`n_max=3,4,5,6,8`，两个自适应均关。
- **DDTree A/B**：32K（`34048`）3 轮、16K（`16896`）2 轮，两个自适应关；另用 `ab_adapt.py`（`extra_env` 为空，即保留默认 io-adaptive、`LLAMA_SPEC_ADAPTIVE` 未设）补测“默认配置”下的链式 vs DDTree（2 轮）。
- **接受率自适应宽度**：`LLAMA_SPEC_ADAPTIVE=1`（其余按脚本），4K/32K 各 2 轮取中位数（表中为 2 轮中位，与 DDTree 3 轮均值口径略有差异，比较时看量级即可）。

### 打开/关闭了哪些开关（含换库）
- **DDTree 实验组**：`SPEC_DRAFT_N_MAX=8` + `EXTRA_ARGS="--spec-ddtree"`；**对照组**：`SPEC_DRAFT_N_MAX=5` + 不传 `--spec-ddtree`。两组严格表都设 `LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0`；“App 默认”两行则是 `extra_env` 空（`LLAMA_SPEC_IO_ADAPTIVE` 默认 1 开）。
- **宽度自适应实验组**：`LLAMA_SPEC_ADAPTIVE=1`（`common.h` 中 `params.adaptive` 默认 `false`，所以必须显式设 1 才打开），对应可叠加 `n_max` 与 `--spec-ddtree`。
- **稀疏内核 A/B**：只替换 `libggml-htp-v85.so`（旧 md5 对应 stock，新为 C2 补丁内核），不换 host `.so`。

### 修改了哪些代码
- DDTree 与宽度自适应部分：**未改任何代码**，纯用 MobiInfer v0.5.7 已有的命令行参数（`--spec-ddtree`）和环境变量（`LLAMA_SPEC_ADAPTIVE`）。
- 稀疏 FA A/B：沿用第 2 次的 **C2** 内核补丁，本轮只编译验证与写 A/B 脚本（`ab_kernel.py`、`spec_sweep.py`、`ab_ddtree.py`、`ab_adapt.py`、`ab_adaptwidth.py`）。

### 做了什么
1. 严格 A/B：固定 `n_max=5`（每步 6 行验证）、关闭宽度自适应（`LLAMA_SPEC_ADAPTIVE=0`、`LLAMA_SPEC_IO_ADAPTIVE=0`），旧/新 v85 内核交错各 2 次；发现新内核输出有 1 个 token 不同，补做 2K 对照（不触发稀疏路径，新旧完全一致），定位为稀疏路径浮点归约顺序，不是内存写坏。
2. 4K 下扫描 `n_max=3,4,5,6,8`（链式）；发现 `n_max≥6` 后步耗翻倍、产出不增，6 行是快路径上限。
3. 测试 `--spec-ddtree` 树状验证（每步仍限 6–8 行），在 4K/16K/32K 做交错 A/B；32K 三轮均显著。
4. 补测 `LLAMA_SPEC_ADAPTIVE=1`（按接受率自适应缩放松草稿宽度，默认关）：4K +13.7%、32K +3.4%，与 DDTree 正交但弱得多。
5. 把结果写回报告 §7，并提交到本仓库。

### 关键数据与逐表解读

**稀疏 FA 严格 A/B（32K，固定 n_max=5，旧/新内核各 2 次）**

| 内核 | 每步 ms（2 次） | 输出 md5 / 长度 | draft_n / accepted |
|---|---|---|---|
| 旧 v85 | 94.3 / 95.4 | 004f… / 521 | 228 / 80 |
| 新 v85 | 101.5 / 88.9 | b56f… / 526 | 231 / 80 |

> **表注与读法**：
> - **为什么两组每步 ms 区间几乎重叠就判否**：旧内核 94.3/95.4，新内核 101.5/88.9——新内核一次比旧慢 7 ms、一次比旧快 6.5 ms，均值都在 ~95 ms 附近，而步间自然噪声就有 10 ms 量级。
> - **md5 不同怎么解释**：旧内核两次固定 `004f…`（521 字符、draft_n 228、accepted 80），新内核两次固定 `b56f…`（526 字符、draft_n 231、accepted 80），**两边各自都很确定，但互不相同**，第一处分歧在第 400 字符（旧 “two themes” vs 新 “two recurring texts”）。补测 2K（不走稀疏压缩回退）时新旧 md5 完全相同（`eabb…`），证明不是写坏内存，而是稀疏块与稠密块的 fp16 点积归约顺序不同，在贪心 top-1 接近相等时翻了 1 个 token。

**4K 链式 n_max 扫描（自适应关）**

| n_max（验证行数） | 每步 tokens | 接受率 | 每步 ms | Decode tok/s |
|---|---|---|---|---|
| 3 | 2.29 | 44.4% | 74.9 | 30.8 |
| 4 | 2.29 | 33.0% | 86.5 | 26.8 |
| 5 | 2.25 | 25.4% | 83.4 | 26.9 |
| 6 | 2.17 | 20.5% | 154.2 | 14.1 |
| 8 | 2.29 | 18.8% | 197.0 | 11.6 |

> **表注与读法**：
> - **为什么 `n_max=6` 和 `8` 每步 tokens 没涨、步耗却翻倍**：6 行是 HTP 该形状下快路径的上限。链式 n_max=5 对应 6 行 query（1 个目标 + 5 个草稿），验证矩阵形状一旦超过 6 行（n_max=6 → 7 行，n_max=8 → 9 行），HTP 的执行/tiling 落到慢路径，单步从 ~80 ms 跳到 **154/197 ms**；同时草稿接受率反而从 25% 降到 20%/19%（链式前缀越远越不准），所以 tokens/步停在 2.2 左右，Decode tok/s 从 27–31 直接腰斩到 11–14。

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

> **表注与读法**：
> - **DDTree 表的读法**：看 32K 两行——`每步 tokens` 2.67→4.00（+50%），`每步 ms` 只从 89.7 涨到 97.6（+8.8%），两者相除 `4.00/0.0976 = 41.0 tok/s` 比 `2.67/0.0897 = 29.8 tok/s` 净增 **+38%**。接受率列也从 34.6% 升到 62.3%（注意分母 draft_n 不同，n_max=8 发的草稿更多，但接受占比也更高）。
> - **为什么 DDTree 比单纯把链式 `n_max` 加到 8 好**：链式 n_max=8 是 9 行一条长链，步耗 197 ms；DDTree n8 把候选组织成树并复用公共前缀（`chain_fastpath=40/62`，64.5% 的步直接走链式快路径，只在链不确定时展开分支），把验证批控制在快路径预算内，同时提高单步候选质量。日志中 `branch_wins=6` 说明有 6 次是非主链分支获胜带来的额外 token。
> - **16K 为什么持平**：16K 这条提示上链式接受率只有 21.2%，DDTree 展开分支也没多抓到 token（2.03→2.00 tok/步），只省了一点调度时间（90.9→87.9 ms），属于噪声内。
> - **DDTree 轮次原始值**：32K 三轮链式 30.89/29.72/23.24 tok/s（第 3 轮受负载拖累偏低），DDTree 40.72/40.98/41.36 tok/s——DDTree 三次非常集中，链式受环境波动大，但即便只比最稳的 40.7 vs 30.9 也高出三成以上。

**宽度自适应 `LLAMA_SPEC_ADAPTIVE=1`（各 2 轮中位）**

| 上下文 | 配置 | 每步 tokens | 接受率 | 每步 ms | Decode tok/s |
|---|---|---|---|---|---|
| 32K | 仅 io-adaptive（默认） | 2.72 | 36.0% | 95.4 | 28.6 |
| 32K | 宽度自适应开 | 2.42 | 45.5% | 81.6 | 29.6 |
| 32K | DDTree n8 + 宽度自适应 | 4.00 | 62.3% | 100.3 | 39.9 |
| 4K | 仅 io-adaptive（默认） | 2.27 | 26.4% | 84.3 | 26.9 |
| 4K | 宽度自适应开 | 2.25 | 38.6% | 73.6 | 30.6 |
| 4K | DDTree n8 + 宽度自适应 | 2.33 | 37.8% | 78.5 | 29.7 |

> **表注与读法**：
> - **读这张小表**：`LLAMA_SPEC_ADAPTIVE=1` 在 4K 单独用有 +13.7%（26.9→30.6 tok/s），在 32K 只有 +3.4%。一旦与 DDTree n8 叠加，32K 是 39.9 tok/s、4K 是 29.7 tok/s，**都不如纯 DDTree n8 的 41.0 / 32 附近**，说明两种“提高每步产出”的机制在候选行预算上互相挤占，不能简单相加。

### 图与怎么看图

![DDTree vs 链式：32K/16K/4K 的 Decode 速度与每步产出](../results/figures/fig5_ddtree.png)

> **图注**：左子图是 Decode tok/s（灰柱 chain n5、蓝柱 DDTree n8，柱顶标提升百分比：32K +38%、16K +2%、4K +12%——注意图里百分比按**中位数**算，4K 中位数约 30.2/26.9≈+12%，而正表给的是逐次波动范围 28.0–32.5 tok/s）。右子图是每步产出 tokens（32K 2.67→4.00 标 +50%，4K 2.25→2.78 标 +24%）。**指图讲法**：“右图每步产出多了 50%，扣掉每步多花约 8 ms 的成本，左图净落袋 +38% 的速度。”

### 给老师怎么讲（本节串词）

> “这一轮有三个关键产出：第一，给上一轮的稀疏 FA 一个公正判决——固定 6 行、关掉自适应交错测，算子快但端到端没赚，还会因浮点顺序差翻转一个 token，所以不作为主线。第二，扫草稿宽度发现 HTP 有硬边界：验证超过 6 行步耗翻倍，链式草稿加宽走不通。第三，找到本轮最大的正收益 DDTree：它不加宽单链，而是把 8 个草稿位组织成树、大部分时候还走快路径，32K 每步产出从 2.67 提到 4.0，速度 +38%。代价我也如实测了：32K 输出文本和链式不同，属于解码策略改变；16K 上这条提示没有增益。”

### 结论

- 稀疏 FA：算子上确实快（15.5→8.6 ms/步），但端到端收益不显著，且 greedily 翻转 1 个 token。不作为主路线，代码与数据留档。
- n_max 不能靠加宽：>6 行步耗翻倍，产出不增。
- DDTree 是这一轮唯一两位数收益：32K 每步产出 2.67→4.00 token，Decode +38%（App 默认 +42%）；代价是输出序列与链式不同（解码策略变化，非逐 token 等价）以及 16K 持平。

### 原始数据、脚本与相关报告
**数据与补丁**：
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

**脚本**：
- [ab_kernel.py](../experiments/ab_kernel.py)
- [spec_sweep.py](../experiments/spec_sweep.py)
- [ab_ddtree.py](../experiments/ab_ddtree.py)
- [ab_adapt.py](../experiments/ab_adapt.py)
- [ab_adaptwidth.py](../experiments/ab_adaptwidth.py)
- [check_text.py](../experiments/check_text.py)

**报告**：
- [§7.1–7.4 详细表格](report.html)

<a id="s4"></a>

## 第 4 次：MoE 槽位读盘深挖、decode-split 与 lookahead 自适应的发现

- **时间**：2026-12-23 15:40–19:00
- **会话/设备**：sa1145106（第 3 次会话续）
- **目标**：DDTree 之后重新逐行解析 MoE 日志，找下一个瓶颈：32K 下每步还有 10–20 ms 不在 DSP 上。
- **场景概要**：SM8975 / HTP v85，同一会话 `sa1145106` 后段（15:40–19:00，19:00 被远端回收断开）；统一 `CTK=q8_0 CTV=q8_0`、stock v0.5.7 库、`n_max=5` 链式。用 `LLAMA_MOE_LOG_EVERY_STEP=1` 把每一步 40 层 MoE 的 miss、槽位安装、读盘耗时打出来逐行解析。

### 对比场景与实验设计
- 为什么盯 MoE：DDTree 之后重新看 32K 步预算，DSP 算子加起来只有 60–67 ms，但实测整步要 90–110 ms，中间有 10–25 ms 不在 NPU 算子上——查日志发现主要是等专家从 UFS 读盘并安装到槽位。
- 本轮全部为**纯环境变量 A/B**（交错 2–3 轮），未改源码；由于 QDC 会话在 19:00 被回收，补丁还没写就到下一轮新会话完成。

### 打开/关闭了哪些开关（含换库）
- 基线：`LLAMA_MOE_DECODE_WINDOW=236`、`CHUNK_SLOTS=60`、`IO_THREADS=8`、`LOOKAHEAD_PREFETCH=1`、`DEPTH=4`、自适应 lookahead 开（未设 `LLAMA_MOE_LOOKAHEAD_ADAPTIVE` 或默认 1）。
- 对照组只改一个变量的实验：① `LLAMA_MOE_DECODE_WINDOW=252` + `LLAMA_MOE_CHUNK_SLOTS=64`；② `LLAMA_MOE_DECODE_SPLIT_OVERLAP=1`；③ IO 线程/zero-copy/O_DIRECT/chunk-steal 参数；④ **`LLAMA_MOE_LOOKAHEAD_ADAPTIVE=0`**（关闭自适应控制器，强制预取深度保持 4）；⑤ `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8` + `W=232`。

### 修改了哪些代码
- **零源码改动，零换库**：全部使用 stock 二进制，通过 `run_qwen4_server.sh` 的 `EXTRA_ENV` 注入环境变量。本轮末尾完成了代码阅读定位（未编译改动）：`src/llama-moe-adaptive-prefetch.h` 中 `pf_share_pct = pf_used / unique_experts` 参与降档判断。

### 做了什么
1. 解析 4K/16K/32K 的逐步 MoE 日志（`LLAMA_MOE_LOG_EVERY_STEP=1`）：32K 每步约 41 次专家 miss，`pmgmt`（槽位安装总时间）约 21–23 ms，其中 `install ≈ pmgmt ≈ pread_wall`，且 `pread_sum` 是它们的 4–5 倍（8 线程读取的实际并发度只有约 4–5）。
2. 尝试 `LLAMA_MOE_DECODE_WINDOW=252`（窗口 236→252，chunk slots 60→64）：miss 45.8→39.5，但 `pmgmt` 不降、端到端持平（110.8 vs 110.0 ms）。
3. 尝试强制 `LLAMA_MOE_DECODE_SPLIT_OVERLAP=1`：W=236 下 92% 常驻，auto 不启用；强制后略慢且输出变化，放弃。
4. A/B 调参 `LLAMA_MOE_IO_THREADS`、`LLAMA_MOE_IO_ZEROCOPY_DIRECT=0`、`LLAMA_MOE_O_DIRECT=0`、`LLAMA_MOE_IO_CHUNK_STEAL=2`：均无稳定收益。
5. 发现自适应 lookahead 控制器在 `pf_hit=35–59%` 时仍会把预取深度 4→0，且之后基本不再回升；日志里降档点的 `pf_hit` 为 45.9–59.3%。关闭自适应（`LLAMA_MOE_LOOKAHEAD_ADAPTIVE=0`，相当于深度 4 常开）做 4K/16K/32K 交错 A/B：32K +4.4%、4K 最高 +17%、16K 持平；再试 `PREFETCH_DEPTH=8` + W=232 无增益。
6. 定位到代码：`src/llama-moe-adaptive-prefetch.h` 用 `pf_used / unique_experts < 1.5%` 判断预取可省，而深度 K=4 的预取器每层只能覆盖 4/29 个专家，这个比例结构上只有 ~1%。
7. 会话在 19:00 左右被远端断开，这一轮只做到根因定位与对照实验，补丁还没写。

### 关键数据与逐表解读

**逐上下文 lookahead 对照（同一提示词，交错 2–3 轮；自适应关 = 预取深度恒为 4）**

| 上下文 | 配置 | ms/步 | Decode tok/s | 相对默认 |
|---|---|---|---|---|
| 32K | 默认（自适应开） | 92.2 | 28.92 | — |
| 32K | `LLAMA_MOE_LOOKAHEAD_ADAPTIVE=0` | 88.4 | 30.19 | +4.4% |
| 16K | 默认 | 90.0 | 22.7 | — |
| 16K | `ADAPTIVE=0` | 88.7 | 22.9 | 在噪声内 |
| 4K | 默认 | 91.9 | — | — |
| 4K | `ADAPTIVE=0` | 78.5 | — | 最高 +17% |

> **表注与读法**：
> - **表里 `ADAPTIVE=0` 的含义**：指 **`LLAMA_MOE_LOOKAHEAD_ADAPTIVE=0`**（关的是 **MoE 预取**的自适应），**不是** `LLAMA_SPEC_ADAPTIVE`（投机的自适应）。这两个名字很像，给老师讲时一定说全称“MoE lookahead 预取自适应”或“投机草稿宽度自适应”，避免混淆。
> - 结果规律：32K +4.4%（92.2→88.4 ms/步，28.92→30.19 tok/s）稳定；16K 90.0→88.7 在噪声内；4K 最好一对从 91.9 降到 78.5 ms（最高 +17%），但 4K 波动大，所以第 5 次写补丁时改用均值 3 轮配对严格核账。

**每步 MoE 日志（末尾窗口均值；`pmgmt` 与 `install`、`pread_wall` 同时记录）**

| 日志（32K 稳态） | 专家 miss / 步 | pmgmt ms/步 | install ms/步 | pread_wall ms/步 | pfread / 步 |
|---|---|---|---|---|---|
| 默认自适应（深度 4→0） | 约 41 | 约 22.8 | 约 21.5 | 约 22.2 | 约 6.7 |
| 预取恒开（ADAPTIVE=0） | 约 31 | 约 16.9 | 约 15.6 | 约 16.3 | 约 18.5 |

> **表注与读法**：
> - **机制读法**：`install`（把专家装进 NPU 槽位）约 21.5 ms、`pread_wall`（读闪存墙钟）约 22.2 ms，而 `pmgmt`（整个槽位管理阶段耗时）约 22.8 ms——三者几乎相等，说明 `pmgmt` 的时间就是在等 `pread` 读完，CPU 管理动作本身不是大头。
> - 预取恒开（`ADAPTIVE=0`）后：`pfread`（预取读次数/步）从约 6.7 升到 **18.5**，`miss` 从约 41 降到 **31**，`pmgmt` 从 22.8 降到 **16.9 ms/步**。这就是“预取开着时很多本来要同步等的读被提前并行做了”的直接证据。

### 给老师怎么讲（本节串词）

> “拿到 DDTree 的 38% 后，我们把剩下的步耗预算翻出来看：DSP 算子只占六七成毫秒，剩下十几毫秒在等闪存。日志证明槽位管理时间就是读盘墙钟，调窗口、调线程数、O_DIRECT 全都没用。真正有意思的是我们试着把 MoE lookahead 预取的‘自适应开关’整个关掉、让深度 4 常开，32K 立刻快 4.4%、4K 最高快 17%。顺着日志查到源码，发现控制器的降档判据用 `pf_used/unique` 小于 1.5% 判断预取没用——但预取深度只有 4、每层有 29 个专家，这个比例结构上就只有 1% 左右，所以预取经常误伤自己、被关成 0 之后还很难再恢复。下一轮我们就针对这个判据写补丁。”

### 结论

- `pmgmt` 的数值基本等于读盘墙钟 `pread_wall`（22.8 vs 22.2 ms/步），说明安装等待主要就是等读盘；直接调 IO 参数（窗口、线程数、zero-copy、O_DIRECT、chunk-steal、decode-split）都没有稳定收益，真正的问题在控制策略。
- 真正可落地的漏洞是 lookahead 自适应判据：它用 `pf_used/unique` 做「预取可省」判据，分母错了（深度 K 的预取器结构上不可能覆盖高比例）；保留预取深度 4 实测 32K +4.4%、4K 最高 +17%。下一轮据此写补丁。

### 原始数据、脚本与相关报告
**数据与补丁**：
- [逐步 MoE 日志 32K](../results/followup_2026-12-23/io_probe/sw_io_32k_base.log)
- [逐步 MoE 日志 4K](../results/followup_2026-12-23/io_probe/sw_io_4k_base.log)
- [窗口 252 实验](../results/followup_2026-12-23/io_probe/sw_io_32k_w252c.log)
- [IO 参数 A/B 日志（目录）](../results/followup_2026-12-23/io_probe/)
- [lookahead 自适应 A/B（4K/16K/32K）](../results/followup_2026-12-23/lookahead_ab/ab_la.jsonl)
- [lookahead 自适应 A/B 第二轮](../results/followup_2026-12-23/lookahead_ab/ab_la_round1.jsonl)
- [lookahead 深度 8 对照](../results/followup_2026-12-23/lookahead_ab/ab_k8.jsonl)
- [对应逐步日志（目录）](../results/followup_2026-12-23/lookahead_ab/)

**脚本**：
- [io_probe.py](../results/followup_2026-12-23/io_probe/io_probe.py)
- [parse_steps.py](../results/followup_2026-12-23/io_probe/parse_steps.py)
- [ab_io.py](../results/followup_2026-12-23/io_probe/ab_io.py)
- [ab_split.py](../results/followup_2026-12-23/io_probe/ab_split.py)
- [ab_lookahead.py（本轮对照）](../experiments/ab_lookahead.py)

**报告**：
- [过程与交叉验证详见第 4 次数据目录](../results/followup_2026-12-23/io_probe/)

<a id="s5"></a>

## 第 5 次：修复 lookahead 判据并完成最终真机 A/B（PR 改动）

- **时间**：2026-12-23 19:42–21:00
- **会话/设备**：sa1146107（第 4 次会话，新设备）
- **目标**：把第 4 次发现的判据漏洞写成可提交的补丁：用「预取实际省掉的 miss 占比」替代「占 unique 专家的比例」，并给出严格 A/B 与主机单测。
- **场景概要**：新 QDC 会话 `sa1146107`（同一 SoC 型号 SM8975 / v85 的新实例，重新下载并校验 24 GB 模型）。stock 库放 `pkg/lib_orig/`，补丁库放 `pkg/lib_pr/`，每次切换先 `killall llama-server`、复制两个 `.so`、核对 md5 后重启。32K/4K 各 3 组交错（base, pr 交替 3 轮），16K 2 组交错；每档每次先 warmup 再测 128 token。

### 对比场景与实验设计
- `CTX_SIZE`：32K=`34048`，4K=`8192`，16K=`16896`；全部 `CTK=q8_0 CTV=q8_0`；`SPEC_DRAFT_N_MAX=5`，`EXTRA_ARGS=""`（链式，不开 DDTree）。
- `EXTRA_ENV='LLAMA_Q4_QSA_ROW_FA=0 LLAMA_MOE_LOG_EVERY_STEP=1'`：确保图级拆分关、记录逐步 MoE 日志；**`LLAMA_MOE_LOOKAHEAD_ADAPTIVE` 两组都没设（即两组自适应都开着）**，差异只在库文件里的判据代码。

### 打开/关闭了哪些开关（含换库）
- **对照组 stock**：`libllama.so` md5 `ab877b11…`、`libllama-common.so` md5 `40b769d5…`；运行时默认自适应 lookahead 开。
- **实验组补丁**：`libllama.so` md5 `893d66df…`、`libllama-common.so` md5 `cc2066b5…`；运行时开关与 stock **一模一样**（没有靠关开关取巧），只是把“什么时候允许降档到 depth 0”的判断从旧公式换成 `pf_saved_pct` 公式。
- **中间版对照**：`ab_final_v1_10pct.jsonl` 是阈值 10% 版本，`ab_final_v2_3pct.jsonl` 是 3% 版本。

### 修改了哪些代码
- **C3 补丁（3 文件，+92/−17）**：`src/llama-moe-adaptive-prefetch.h`（+40/−2，新增 `zero_pf_saved_cap_pct=3.0` 配置、`pf_saved_pct = 100*sum_pf_use/(sum_pf_use+sum_misses)` 计算与 `win_pf_saved_pct` 决策字段，降档判据改为 `pf_dispensable = (sum_pf_pub == 0) || (pf_saved_pct < zero_pf_saved_cap_pct && (pf_hit_pct < zero_pf_hit_cap_pct || pf_share_pct < zero_pf_share_cap_pct))`）；`src/llama-moe-slot.cpp`（+2/−2，日志加打 `pf_saved=%.1f%%`）；`tests/test-moe-adaptive-prefetch.cpp`（+50/−13，新增 1 个回归测试，更新 6 处夹具）。
- 完整代码片段与逐行解释见 [汇报导航第 3 节](guide.html#code) 与 [outcomes.html](outcomes.html#outcome2)，patch 原文在 [adaptive-lookahead-saved-share.patch](../results/lookahead_pr_2026-12-23/adaptive-lookahead-saved-share.patch)。

### 做了什么
1. 新会话对应一台全新设备，重传运行包并从 ModelScope 并行下载 24 GB 模型（40 个专家层大小逐一核对，manifest 一致）；开始前核对补丁库与基线的 md5。
2. 先按 10% 阈值实现 `pf_saved_pct = pf_used / (pf_used + demand_misses)`（`src/llama-moe-adaptive-prefetch.h`），4K 实测发现仍会降档（触发点 `pf_saved≈9.3–9.7%`），说明 10% 过高。
3. 把 `zero_pf_saved_cap_pct` 调为 3%，并在 `adaptive-lookahead: depth` 日志里加 `pf_saved=%.1f%%` 便于核对；测试夹具改为真正空闲的预取器（0 命中）后再断言降档，新增设备形态回归测试。
4. 重新交叉编译 `libllama.so` / `libllama-common.so` 并推设备；stdout 与 backup 库（lib_orig/lib_pr）md5 锁死，避免设备重启后库不一致。
5. 32K/4K 各 3 组、16K 2 组交错 A/B（stock 对补丁库）：32K −3.3%、4K −2.5%，3 组配对全部更快，接受率、每步 token 数、输出 md5 完全一致；补丁版深度转换次数全程 0。
6. 主机单测（`g++ … test-moe-adaptive-prefetch.cpp`）全部通过；补丁在干净 v0.5.7 树上 `git apply` 后再跑单测通过；生成 PR 说明、patch 与带补丁的 `.so`。

### 关键数据与逐表解读

**最终真机 A/B（stock v0.5.7 vs 补丁库，`n_max=5`，交错）**

| 上下文 | 版本 | ms/步（各轮） | Decode tok/s | 步数 | 输出 md5 |
|---|---|---|---|---|---|
| 32K | stock | 81.94（81.47/82.01/82.34） | 32.55 | 48 | 004f6ce8… |
| 32K | 补丁 | **79.32**（79.12/79.21/79.62） | **33.62（+3.3%）** | 48 | 004f6ce8… |
| 4K | stock | 71.89（70.77/72.24/72.67） | 32.38 | 55 | 72901548… |
| 4K | 补丁 | **70.16**（70.35/70.05/70.09） | **33.17（+2.4%）** | 55 | 72901548… |
| 16K | stock | 78.77（78.69/78.84） | — | 54–62 | 两次不同（接受率不同） |
| 16K | 补丁 | 74.61（74.15/75.06） | — | 57 | 8f813fb4… |

> **表注与读法**：
> - **主结论只读 32K 和 4K 两行**：这两组输出 md5 与接受率完全一致（32K 都 `004f6ce8…`、接受率 0.351、每步 2.67 token、48 步；4K 都 `72901548…`、接受率 0.275、每步 2.33 token、55 步），是**严格同输出下的纯提速**。
> - **百分比口径**：32K 每步耗时 `81.94→79.32` 是 −2.62 ms/步（−3.20%），对应 `32.55→33.62 tok/s` 为 **+3.3%**；4K `71.89→70.16` 是 −2.41%，对应 tok/s **+2.4%**（图上四舍五入标 +2.5%）。4K 逐对配对是 `70.77→70.35`、`72.24→70.05`、`72.67→70.09`（三对全胜；commit message 里引用的 `72.24→70.05` 就是第 2 对）。
> - **16K 那行为何标“仅参考”**：16K 两轮 stock 自身的输出 md5 就不一样（接受率也不同，78.77 ms/步是平均），补丁版是另一个 md5（`8f813fb4…`），两边走了不同文本轨迹（虽然 74.61 比 78.77 快，但样本少且接受 token 数不同），不能算严格等价证据。

**每步 MoE 日志（末尾 48 步均值）**

| 上下文 | 指标 | stock | 补丁 |
|---|---|---|---|
| 32K | 专家 miss / 步 | 27.3 | 17.4 |
| 32K | pmgmt ms / 步 | 11.1 | 7.3 |
| 32K | pfread / 步 | 0.4 | 13.3 |
| 4K | 专家 miss / 步 | 25.0 | 20.9 |
| 4K | pmgmt ms / 步 | 10.2 | 9.0 |

> **表注与读法**：
> - **MoE 日志怎么对上步耗收益**：补丁把预取深度一直留在 4，32K 每步 `pfread` 从 0.4 升到 **13.3**（预取真正在干活），所以原本要在 demand 阶段同步读的专家被提前装进了池子——`miss` 从 27.3 降到 **17.4**，`pmgmt` 等待从 11.1 降到 **7.3 ms/步**（省 3.8 ms/步槽位管理时间，摊到整步净省约 2.6 ms/步）。
> - **深度转换次数**：补丁版三个档位日志里 `adaptive-lookahead: depth` 转换次数全为 **0**；stock 每次请求 3–5 次 `4→0`（偶尔 `0→4` 抖动），每次降到 0 后再回来要重新预热，产生额外同步 miss。

### 图与怎么看图

![修复前后的步耗配对、每步 miss 与安装等待](../results/figures/fig6_lookahead.png)

> **图注**：三个面板按“结果 → 原因”排列：左图是 32K/4K 三轮 ms/步配对（灰点 stock、蓝点补丁、横线均值），每对都是补丁低；中图是每步专家 miss（32K 27.3→17.4，4K 25.0→20.9），右图是槽位安装等待 `pmgmt`（32K 11.1→7.3 ms，4K 10.2→9.0 ms）。标题里的 “last 48 steps” 表示统计每请求 decode 最后 48 步的日志窗口。

### 给老师怎么讲（本节串词）

> “这一轮我们把上一轮的发现做成了可以提 PR 的正式补丁。我们没有去关掉整个自适应功能，而是只把分母写错的那条判据换掉：从‘预取命中占所有 unique 专家的比例’改成‘预取省掉的 miss 比例’，并要求这个比例小于 3% 才允许关预取。阈值 10% 我们真机试过，4K 会卡在 9.5% 附近误关，所以定到 3%。最后结果是 32K 快 3.3%、4K 快 2.4%，3 轮配对全部更快，而且输出文本的 MD5、接受率和步数跟原版一模一样——这是无损的。代价就是它是细粒度修复，收益比粗暴关掉整个自适应小，但更稳、不会影响低内存场景的原有保护。”

### 结论

- 改动只有 2 个源文件 + 1 个测试文件，源码净增约 40 行（绝大多数是注释）；行为改变只是把「预取可省」的判据从单条件 `OR` 改为 `pf_saved < 3% AND (...)`。
- 效果：32K 步耗 −3.3%、4K −2.5%，输出与接受率和 stock 完全一致（策略层面无副作用）；MD5 与日志双向验证。
- 相比第 4 次「关整个自适应」在 4K 得到的最高 +17%，此处只修判据、保留了其他自适应行为，所以 4K 收益只有 −2.5%；但它是可提交的最小修复，且不会影响低驻留（W<192）等其它形状的原有保守策略。

### 原始数据、脚本与相关报告
**数据与补丁**：
- [32K/4K/16K A/B jsonl](../results/lookahead_pr_2026-12-23/)
- [补丁 patch](../results/lookahead_pr_2026-12-23/adaptive-lookahead-saved-share.patch)
- [PR 说明](../results/lookahead_pr_2026-12-23/PR_DESCRIPTION.md)
- [逐步 MoE 日志（stock）](../results/lookahead_pr_2026-12-23/sw_fin_32k_base_0.log)
- [逐步 MoE 日志（补丁）](../results/lookahead_pr_2026-12-23/sw_fin_32k_pr_0.log)
- [中间版本（10% 阈值）](../results/lookahead_pr_2026-12-23/ab_final_v1_10pct.jsonl)
- [中间版本（3% 阈值）](../results/lookahead_pr_2026-12-23/ab_final_v2_3pct.jsonl)

**脚本**：
- [ab_lookahead_pr.py（本轮 A/B）](../experiments/ab_lookahead_pr.py)

**报告**：
- [完整成果页（含两张图）](outcomes.html)

<a id="s6"></a>

## 第 6 次：六档细粒度性能监控——把随上下文变长的操作找全

- **时间**：2026-12-23 22:36–23:30
- **会话/设备**：sa1146107（第 4 次会话续）
- **目标**：用同一构建、同一族提示重抓 1K/2K/4K/8K/16K/32K 的 decode-verify 逐算子 trace，把随上下文增长的操作全部列出来，并核对主机侧是否有随上下文变长的部分。
- **场景概要**：SM8975 / HTP v85，会话 `sa1146107` 后段（22:36–23:30），stock `libllama.so`（md5 `ab877b11…`）与 stock v85 skel。六档全部 **`CTK=q8_0 CTV=q8_0`**（注意这与 s1 基线 1K–8K 用 F16 KV 不同）；`CTX_SIZE` 按档设 `1k=2048, 2k=4096, 4k=8192, 8k=8704, 16k=16896, 32k=34048`。

### 对比场景与实验设计
- **提示与请求**：统一用 v2 提示族 `req2_{tag}_128.json`（即 945/1991/4090/7937/15983/33727 tokens），**每档 profile 抓的是 128 输出 token 请求**（1 次 warmup + 1 次 profile 请求），不再像 s1 只用 32 token；`LLAMA_Q4_QSA_ROW_FA=0`、`n_max=5`、不传 `--spec-ddtree`、`LLAMA_SPEC_ADAPTIVE` 未设（默认 false），保留默认 `LLAMA_SPEC_IO_ADAPTIVE=1`。
- **三组对照数据**：① `capture.jsonl` + trace（开 `GGML_HEXAGON_PROFILE=1` 和 `LLAMA_MOE_LOG_EVERY_STEP=1`）；② `fresh_baseline.jsonl`（**不开 profile**、其它完全同配置的六档各 2 次，用来量真实端到端步耗）；③ `spot_check.jsonl`（1K/32K 交替复测各 2 轮，排除时间漂移）。
- **分桶与统计规则**：每段 decode 去掉前 2 张计算图（预热），其余全部图取均值；把 **DFlash2 草稿模型**（从每步第一个 `inp_noise_embd` 开始的算子，含 5 层 128 维滑窗 FA）单独放一个桶；把**目标模型 10 个全注意力层**（`l3/l7/…/l39`，256 维）单独统计，再按耗时拆稀疏与稠密回退。

### 打开/关闭了哪些开关（含换库）
- 只开了两个观测开关：`GGML_HEXAGON_PROFILE=1`（DSP 逐算子计时）和 `LLAMA_MOE_LOG_EVERY_STEP=1`（逐步 MoE 日志）；外加主机侧 `simpleperf` 对 32K decode 采样 40 秒（32746 samples）。
- 没有改任何模型、投机或 MoE 策略开关；`fresh_baseline` 对照组与 profile 组之间只差 profile 开关（用来估计 profile 开销和主机空隙）。

### 修改了哪些代码
- **引擎源码零改动**。新增的是仓库里的离线分析/采集脚本：`capture.py`、`fresh_baseline.py`、`spot_check.py`、`prof_host.py`（simpleperf）和 `analyze_scaling.py`、`make_fig7.py`、`make_fig8.py`（位于 `results/context_scaling_2026-12-23/`）。

### 做了什么
1. 恢复 stock v0.5.7 库（md5 ab877b11…），对六档用 v2 提示重抓 `GGML_HEXAGON_PROFILE=1` 逐算子 trace（1 次预热 + 1 次 profile 请求），同时开 `LLAMA_MOE_LOG_EVERY_STEP=1` 记逐步 MoE 日志。
2. 另抓不带 profile 的六档基线（每档 2 次）作对照，并交替复测 1K/32K 各 2 轮。
3. 写 `analyze_scaling.py` 把算子按功能分桶：每段 decode 去掉前 2 张图后全部取均值，DFlash2 草稿模型的算子（含 5 层 128 维 FA）单独成桶，目标模型 10 个全注意力层（head 维 256）的每次调用再分成稀疏路径与稠密回退两类；输出每档 ms/步与（算子, 维度）明细。
4. 在 32K decode 期间用 simpleperf 对 llama-server 采样 40 s（32,746 samples），看主机线程时间分布。

### 关键数据与逐表解读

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

> **表注与读法**：
> - **这张表是整个项目最精确的一次“随上下文增长归因”**：DSP 合计从 51.37 涨到 67.27 ms（+15.90 ms），拆开看——目标 FA +12.32 ms（**占增量 77%**），QSA 五项加起来约 +3.9 ms（`TOP_K+CONT` +2.57、mask 构造 +0.46、indexer 打分 +0.42、TOP_K_MASK+K写入 +0.44，合计约 25%）；MoE（15.77→15.50）、GDN（5.04→4.96）、Dense（24.77→24.54）、草稿模型（4.25→4.52）的变化都在 ±0.3 ms 以内，属于噪声。
> - **为什么这里没有 KV 分页开关完全一致的问题**：`run_qwen4_server.sh` 里 `LLAMA_KV_PAGED=1` 只在 `CTX_SIZE>4096` 时开启，所以 1K（CTX 2048）和 2K（CTX 4096）分页关、4K 以上开；由于 KV 写入桶 `SET_ROWS` 各档都是 0.17–0.19 ms，这个差异不影响增长结论。

**不带 profile 的实测步耗（ms/步，同会话、同配置，与旧 baseline_v2 对照）**

| 上下文 | 本次 2 次实测 | 1K/32K 交替复测 | 旧 baseline_v2 中位数 |
|---|---|---|---|
| 1K | 98.7 / 70.9 | 95.8 / 82.6 | 74.7 |
| 2K | 72.4 / 71.5 | — | 77.0 |
| 4K | 92.1 / 71.0 | — | 80.3 |
| 8K | 73.2 / 92.5 | — | 79.0 |
| 16K | 82.6 / 83.8 | — | 88.2 |
| 32K | 82.3 / 79.5 | 82.0 / 82.3 | 109.5 |

> **表注与读法**：
> - **为什么要列这张表**：说明第 1 次基线表的 109.5 ms/步不是“模型在 32K 就该这么慢”。同一模型同一配置，本次 fresh 测到 79.5/82.3 ms/步、交替复测 82.0/82.3 ms/步。旧中位数 109.5 反映的是**当时 QDC 机架高负载/热降频状态下的值**。
> - **主机侧空隙估算**：用不带 profile 的较快实测步耗减去 DSP 合计，得到主机空隙约 12–24 ms，各档没有随上下文变长的趋势——证明增长确实都发生在 DSP 侧，不是 CPU 循环随长度变慢。

### 图与怎么看图

![随上下文的 DSP 增长（左）与目标 FA 稀疏/稠密双峰（右）](../results/figures/fig7_context_scaling.png)

> **图注**：左图是相对 1K 的增量堆叠：柱顶 `+0.0/+0.8/+3.5/+5.1/+7.0/+15.9 ms`；32K 柱子里浅蓝斜纹段（FA 稠密回退带来的额外开销）约 8.7 ms，是最大的单块。右图是单次目标 FA 层调用（6 行 query）的耗时：蓝圆稀疏路径（0.13→0.49 ms，缓慢上升），红方稠密回退（8K 起出现，0.47→1.02→2.16 ms），紫三角实测均值被红色拉高（32K 为 13.60/10 ≈ 1.36 ms/次），红字标出回退率 7%（8K）→21%（16K）→52%（32K）。**讲法**：“32K 目标 FA 平均每层 1.36 ms，不是因为稀疏本身变慢了，而是 52% 的调用掉进了 2.16 ms 的稠密回退。”

### 给老师怎么讲（本节串词）

> “为了不让第一次基线的高负载噪声误导方向，我们换了同一套 v2 提示、同一构建把六档重新抓了一遍，而且把草稿模型的算子单独分出去，只统计目标模型那 10 层 256 维注意力。这次拿到了两个关键事实：第一，DSP 每步从 51 涨到 67 ms 的 15.9 ms 增量里，12.3 ms 是目标注意力、约 3.9 ms 是 QSA 选位置，MoE 和线性注意力一点没涨；第二，目标注意力每次调用是双峰的——正常稀疏只要 0.49 ms，一旦回退成稠密就要 2.16 ms，32K 有 52% 的调用回退。主机 CPU 用 simpleperf 采样也证明主线程 80% 以上在等 NPU，没有随上下文变慢的 CPU 瓶颈。”

### 结论

- 增长全在 DSP 上：DSP 合计 51.37 → 67.27 ms/步（+15.90 ms），其中目标 FA +12.32 ms（77%），QSA 各项合计约 +3.9 ms。MoE、GDN、Dense、KV 写入、草稿模型都不随上下文变长。
- 本次 32K 稳态步耗约 80 ms/步，低于旧 baseline_v2 的 109.5 ms 中位数（同设备同配置），旧记录应是在设备负载或温度更差时采集的；以本次为准，主机侧空隙（实测 − DSP）为 12–24 ms，**没有随上下文增长**。
- 目标模型 10 个全注意力层都走 QSA mask + HTP 块稀疏路径，但单层耗时呈双峰：32K 时稀疏路径 0.49 ms/次、稠密回退 2.16 ms/次，回退比例 32K 52%、16K 21%、8K 7%，这是 FA 增长的主要来源；根因分析见第 7 次。
- simpleperf（32K decode 40 s，32,746 samples）：llama-srv-infer 主线程 81.6% 在等 HTP（dspqueue_read_noblock 17.2% + pthread_mutex 33.5% + fastrpc_get_sched_enforce 8.9% + flush_pending 5.2%）；8 个 moe-io 线程合计 17.8%，其中 __memcpy_aarch64_nt 占 11.8%（bounce buffer 拷贝），pread/f2fs 读盘占 6.7%。

### 原始数据、脚本与相关报告
**数据与补丁**：
- [全部数据目录（README + 原始 trace/日志/CSV）](../results/context_scaling_2026-12-23/)
- [功能桶汇总表](../results/context_scaling_2026-12-23/scaling_buckets.csv)
- [按（算子, 维度）明细](../results/context_scaling_2026-12-23/scaling_by_op.csv)
- [每档汇总表](../results/context_scaling_2026-12-23/scaling_summary.csv)
- [分析脚本 analyze_scaling.py](../results/context_scaling_2026-12-23/analyze_scaling.py)
- [抓取脚本 capture.py](../results/context_scaling_2026-12-23/capture.py)

**报告**：
- [六档细粒度数据专页（含全部 CSV/trace 下载表与说明）](context-scaling-2026-12-23.html)
- [该轮结果目录 README](../results/context_scaling_2026-12-23/README.md)

<a id="s7"></a>

## 第 7 次：离线复盘——FA 稀疏回退、块级 top-k 失效与降温暂停

- **时间**：2026-12-24 00:40–02:00
- **会话/设备**：无（离线分析，未连真机）
- **目标**：不新增实验，重新分析第 6 次的六档 trace 与服务端日志，找出可以落地的下一步改进方向，并核对相关代码。
- **场景概要**：纯离线复盘（2026-12-24 凌晨，未连真机），数据全部来自第 6 次的 `results/context_scaling_2026-12-23/` trace 和日志，源码对照 `9e44f47` 工作区。

### 对比场景与实验设计
- 没有新增任何真机开关或请求；所有表格数字由 `analyze_scaling.py` 扩展统计（`fa_sparse_fallback.csv`、`fa_fallback_by_layer.csv`、`prefill_thermal_guard.csv`）和 `make_fig8.py` 从原始 trace/日志算出，可离线复现。

### 打开/关闭了哪些开关（含换库）
- **未运行任何真机任务**。涉及代码阅读的开关：`ubatch.is_pos_2d()`（定义在 `src/llama-batch.h`，仅判断 `n_pos >= 3`）、`LLAMA_QSA_BLOCK_TOPK`（源码默认 true）、thermal-guard（Android 默认开，阈值 prompt≥8192 且 AThermal≥SEVERE(3)）。

### 修改了哪些代码
- **本轮未改任何代码**，只读代码定位了两个后续补丁的切入点与预期改动位置（当时写的改法建议）：① `flash-attn-ops.c` 压缩失败处按半拆重试（即后来在 s8 实现的 C4），或固定放大 chunk 缓冲，或调大 `FA_SPARSE_GAP_BRIDGE_BLK4`；② `qwen4exp.cpp` 的 `qsa_can_use_block_topk` 把 `ubatch.is_pos_2d()` 改成真正的 2D 位置判断（即后来在 s8 实现的 C5 前半部分）。

### 做了什么
1. 把第 6 次统计出的 FA 双峰（32K 稀疏 0.49 ms / 稠密回退 2.16 ms，回退率 52%）按层、按 decode 步展开：32K 时 l27/l31/l35 回退率 79–84%，l11 只有 9%；同一请求前段回退多、末段少。
2. 从 1/4/6 行验证图的对比与 `flash-attn-ops.c` 代码定位根因：decode 的 Br=4 把 6 行拆成 4+2；压缩 mask 缓冲按 `4 × Br / sub_rows` 分 chunk，4 行块只有 4 个 chunk（≤320 run），并集分散时就放不下而回退。
3. 发现 trace 中 QSA 一直是 token 级 top-k（34048 → 2051），据此查到 `qwen4exp.cpp` 已有的块级 top-k 被 `ubatch.is_pos_2d()` 挡住；Qwen4 为 IMROPE，每个 ubatch 的 n_pos=4，因此这条路径从未运行。
4. 在服务端日志中发现 `[thermal-guard]` 主动暂停：32K 预填充每次被暂停 0–28 s，扣除后纯计算速度为 673–705 tok/s；旧 baseline_v2 的 32K 日志也累计有 26 s 暂停。
5. 新增 `make_fig8.py` 与 `prefill_thermal_guard.csv`，撰写改进方向文档。

### 关键数据与逐表解读

**目标 FA 层调用：稀疏 vs 稠密回退**

| 档位 | 稀疏 ms/次 | 稠密回退 ms/次 | 回退比例 | FA ms/步 | 若不回退 | 可省 |
|---|---|---|---|---|---|---|
| 8K | 0.389 | 0.474 | 7.4% | 3.96 | 3.89 | 0.06 |
| 16K | 0.448 | 1.024 | 20.7% | 5.67 | 4.48 | 1.19 |
| **32K** | 0.490 | 2.159 | **52.1%** | 13.60 | 4.90 | **8.70** |

> **表注与读法**：
> - **表里的“若不回退”和“可省”怎么算的**：假设该档所有目标 FA 层调用都走稀疏路径（按稀疏簇均值 0.490 ms/次 × 10 层 ≈ 4.90 ms/步），与现在实测 13.60 ms/步相减得到理论上限 8.70 ms/步。
> - **这是上限估算，不是承诺收益**：它假定拆小重试本身零额外成本，而真机 s8 验证证明拆块重试有调用开销，最终 32K 目标 FA 在 SM8850 上从 12.22 降到 8.90 ms（省 3.32 ms 而不是 8.7 ms），端到端每步只省 1.76 ms。**汇报时务必说“8.7 ms 是理论上限”**。
> - **层间差异**：32K 回退集中在 l27/l31/l35（回退率 79–84%），而 l11 只有 9%——说明不是硬件坏了，而是不同层注意力分布的“聚集程度”不同：选中的 2048 个位置在 KV 上越分散，压缩后的连续 run 数越多，4 行块 320 个 run 的预算越容易爆。

**32K 预填充：降温暂停 vs 纯计算**

| 请求 | 预填充总时长 | 降温暂停 | 纯计算 | 纯计算速度 |
|---|---|---|---|---|
| profile #0 | 49.7 s | 0 | 49.7 s | 679 tok/s |
| profile #1 | 68.9 s | 20.0 s | 48.9 s | 690 tok/s |
| 无 profile #0 | 69.2 s | 19.0 s | 50.1 s | 673 tok/s |
| 无 profile #1 | 73.9 s | 26.0 s | 47.9 s | 704 tok/s |
| 无 profile #2 | 75.9 s | 28.1 s | 47.9 s | 705 tok/s |

> **表注与读法**：
> - **怎么读**：5 次 32K 请求的纯计算时间稳定在 **47.9–50.1 s**（折合 **673–705 tok/s**），差别全在中间一列“降温暂停”（0 到 28.1 s）。日志行形如 `[thermal-guard] status=3 streak=4 prompt_tokens=20480 paused=5010ms`，`streak` 越大单次停得越久（2s、3s、4s…封顶 6s）。
> - 因此首页基线表里“32K Prefill 521 tok/s”应理解为“含机架降温暂停的端到端表观吞吐”，纯算力吞吐约 690 tok/s。

### 图与怎么看图

![FA 回退逐步分布、32K 每步预算与 32K 首字延迟中的降温暂停](../results/figures/fig8_directions.png)

> **图注**：(a) 横轴是 decode 步号、纵轴是该步 10 个目标 FA 层里回退的层数：红线（32K）前 36 步普遍在 4–9 层回退，末段降到 0–3 层——所以只看末段 trace 会严重低估回退率；(b) 32K 每步预算对比：`now`（实测较快步耗 79.5 ms）与 `no FA fallback`（假设回退全消的理论投影 70.8 ms），斜纹蓝段 8.7 ms 是估算可省上限，最右侧黄点段 Host/sync 约 12.2 ms 是主机空隙；(c) 五次 32K 预填充：蓝色纯计算部分都在 48–50 s 一条平线上，粉色斜纹的 thermal-guard 暂停从 0 s 到 28 s 不等。

### 给老师怎么讲（本节串词）

> “这一轮没花机时，把上一轮的 trace 往深里挖，找到了两个可以直接动手改的代码点，外加一个重要的测量口径发现。第一，FA 回退的根因在缓冲容量公式：6 行验证被 `Br=4` 切成 4+2 两行组，压缩 mask 的 chunk 配额按 `4×Br/sub_rows` 分，4 行组只有 4 个 chunk、最多装 320 段连续 run，这 4 行选中的位置一分散就塞不下，于是整块 4 行退回稠密扫全长——这也解释了为什么 2 行块基本都能稀疏成功。第二，代码里其实有一段现成的块级 top-k，但被 `is_pos_2d()` 挡住：Qwen4 用 IMROPE、位置分量数 n_pos=4，而 `is_pos_2d()` 只判断 `n_pos>=3`，导致连纯文本也被当成二维图像位置，块级 top-k 从未运行过。第三，32K 首字延迟里有二三十秒是手机热保护主动暂停，以后报告必须拆开写。然后我们把前两个方向写成补丁，拿到第 8 次真机上去验。”

### 结论

- 第一优先：修复 FA 稀疏路径的容量回退（失败时对半重试，或为小 Br 放大压缩缓冲）。32K decode 每步最多省 8.7 ms（79.5 → 70.8 ms，约 +12% tok/s），16K 省 1.2 ms，只改变浮点累加顺序。
- 第二优先：把块级 top-k 的入口判断改成“确实是图像位置”，约 10 行改动；估计 decode 每步省 1–2 ms，32K 预填充省 1.5–2.5 s，设计上无损，需真机核对 md5。
- 测量口径：32K 首字延迟中有 28–37% 是 thermal-guard 主动暂停；之后应同时报告 `LLAMA_THERMAL_GUARD=0` 的结果。暂停策略本身属于安全和速度之间的取舍，需要真机温度实验。
- 这三项都还没有真机验证；下一轮的验证计划（约 60–90 分钟）见方向文档第八节。

### 原始数据、脚本与相关报告
**数据与补丁**：
- [FA 稀疏/回退统计](../results/context_scaling_2026-12-23/fa_sparse_fallback.csv)
- [按层回退率](../results/context_scaling_2026-12-23/fa_fallback_by_layer.csv)
- [预填充降温暂停](../results/context_scaling_2026-12-23/prefill_thermal_guard.csv)
- [作图脚本 make_fig8.py](../results/context_scaling_2026-12-23/make_fig8.py)

**报告**：
- [数据复盘与改进方向](directions-2026-12-24.html)

<a id="s8"></a>

## 第 8 次：SM8850 真机验证——FA 对半重试小幅有效，块级 top-k 否决

- **时间**：2026-12-24 16:27–17:50
- **会话/设备**：sa1148128（第 5 次会话，SM8850 / HTP v81）
- **目标**：把离线复盘的两个方向做成补丁，在新会话的 SM8850 设备（HTP v81）上验证机制与端到端收益。
- **场景概要**：新 QDC 会话 `sa1148128`，**设备为 SM8850（16 GB），HTP skel 为 v81**（不是前 7 次的 SM8975/v85！因此本轮所有基线都是 SM8850 上现测的 stock，绝不直接套用 SM8975 的绝对值）。host 库 stock `libllama.so`（md5 `ab877b11…`），`CTK=q8_0 CTV=q8_0`，`SPEC_DRAFT_N_MAX=5`（链式，无 `--spec-ddtree`），`LLAMA_MOE_LOG_EVERY_STEP=1`。每轮重启服务、1 次 warmup + 1 次正式测量，同一上下文内 stock 与补丁交错多轮。

### 对比场景与实验设计
- **切库方法（不改编译期开关，靠换 `.so` 做 A/B）**：
- - **方向 1（FA 对半重试）**：host `libllama.so` 两组都用同一个 stock（md5 `ab877b11…`），只替换 DSP 库 `pkg/lib/libggml-htp-v81.so`：stock 为 `72faebe5…`，补丁为 `01fae3ee…`（用 `lib_ours_fa/` 与 `lib_orig/` 互拷并每次校验 md5）。
- - **方向 2（块级 top-k）**：HTP 库两组都用 stock v81（`72faebe5…`），只替换 host 库 `libllama.so`：stock `ab877b11…` vs 补丁 `b55eef08…`（含 C5 两处修改）。另外单独测了 `LLAMA_QSA_BLOCK_TOPK=0` 验证开关可关，以及 **`SPEC_OFF=1`**（`--spec-type none` 单 token decode）验证无损性。
- - **代码正确性前置验证**：同一条 v0.8 交叉编译流水线编出的**干净未打补丁 v81** md5 也是 `72faebe5…`，与手机原配 stock 逐字节一致——证明性能差异只来自补丁那几行代码，排除了编译环境差异。

### 打开/关闭了哪些开关（含换库）
- 方向 1 补丁**没有新增环境变量开关**，触发条件写在代码里（多行子块 `sub_rows_q` 在 `2..8` 之间且原稀疏压缩返回失败时才重试）；切换靠换 `libggml-htp-v81.so` 并重启服务。
- 方向 2 使用代码已有的 **`LLAMA_QSA_BLOCK_TOPK`** 开关：源码里 `qsa_block_topk_env_enabled()` 默认返回 **true**（未设 env 即为 true），只有设为 `'0'` 才强制关闭。补丁后真正执行的是块级路径，对照组可设 `LLAMA_QSA_BLOCK_TOPK=0` 或直接用 stock `libllama.so`。
- 无损性专项对照组开了 **`SPEC_OFF=1`**（启动脚本转成 `--spec-type none`），排除投机多行验证的干扰，纯看单 token decode 两条 top-k 路径是否选出一样的 KV。

### 修改了哪些代码
- **C4（FA 对半重试，`flash-attn-ops.c`，+45/−0）**：在 4 行（或 2 行）子块首次 `fa_scan_compact_sparse_runs` 返回 `n_chunks==0` 之后，不再直接落稠密，而是进入 `while` 循环按 `g=(sub_rows+1)/2` 分组重试：先试 `g` 行一组的压缩与稀疏子块计算（`fa_hmx_run_sparse_subblock`），成功就 `rr+=g` 接着处理剩下的行；失败就把 `g` 减半（`4→2→1`）；直到 `g=1` 仍失败才置 `retry_ok=false` 落回原有稠密分支（稠密会重算并覆盖整个子块全部行，所以部分行已写结果不污染正确性）。
- **C5（块级 top-k，`qwen4exp.cpp`，2 个 commit 共 +28/−3）**：① `qsa_can_use_block_topk` 中 `ubatch.is_pos_2d()` 换成新函数 `qsa_ubatch_pos_is_1d(ubatch)`（逐 token 比较 `n_pos` 个位置分量是否全等，`pos==nullptr` 防御）；② `run_block_topk` 第三步先把 `top_blk_sorted [k_blk, s_len]` `ggml_reshape_1d` 成 `[k_blk*s_len]` 再 `ggml_get_rows(blk_cells_2d, top_blk_flat)`，再 reshape 为 `[1, k_blk*r, s_len]`，避开 `a->ne[2]==b->ne[1]` 断言。完整 patch 见下方链接。

### 做了什么
1. 按 `fa-sparse-halve-retry.patch` 编出 v81 skel（`01fae3ee…`）；同一流水线编的干净 v81 md5 与设备 stock 一致（`72faebe5…`），确认差异只来自补丁。
2. 32K 逐算子 profile：stock 下 10 个 256 维 FA 层有 81.8% 的调用走稠密回退（0.59 vs 1.36 ms/次，8.18 层/步）；补丁后回退 0%，目标 FA 12.22 → 8.90 ms/步（−3.32）。16K 两边均 0 回退（5.43 vs 5.42 ms/步）。
3. 32K 交错 A/B 5 轮：每步 103.43 → 101.67 ms（−1.76 ms，−1.70%，4/5 轮更快），输出 md5 全部一致；`predicted_ms` 3309.7 → 3151.8（含多接受 1 个草稿 token）。
4. 16K/4K：补丁在对半重试时改变浮点求和顺序，贪心输出分叉（16K stock `a7527f…` 564 字 vs fa `aeffdc…` 617 字）；16K 新文本的专家 IO 吞吐下降（2.2 → 0.45 GB/s），步耗 92.0 → 111.0 ms；4K 在噪声内。
5. 块级 top-k：先修两个上游缺陷（`is_pos_2d()` 对 M-RoPE 文本恒真；`run_block_topk` 在 s_len>1 时 `ggml_get_rows` 形状断言失败），跑通后 4K 82.9 → 116.1 ms/步、32K 103.3 → 150.4 ms/步，且单 token decode 输出也与 stock 不同 → 否决。

### 关键数据与逐表解读

**32K FA 对半重试交错 A/B（5 轮，同提示 `req2_32k_128.json`；每轮 1 次 warmup + 1 次正式测量）**

| 模式 | ms/步（5 轮） | 均值 ms/步 | Decode tok/s（均值） | 每步 token / 步数 | predicted_ms 均值 | 输出 md5 |
|---|---|---|---|---|---|---|
| stock | 103.38 / 103.02 / 103.41 / 104.04 / 103.29 | 103.43 | 38.68（38.69/38.83/38.68/38.45/38.73） | 4.00 / 32 步（acc 96） | 3309.7 ms | `c59a5a0c…`（5/5，551 字符） |
| fa 补丁 | 101.74 / 103.13 / 99.62 / 100.93 / 102.93 | **101.67** | **40.62**（40.58/40.04/41.45/40.91/40.12） | 4.13 / 31 步（acc 97） | **3151.8 ms** | `c59a5a0c…`（5/5，551 字符） |

> **表注与读法**：
> - **先解释为什么这里 ms/步是 101–103 而不是 SM8975 的 80–82**：换了 SM8850/v81 硬件，且这台机器上该提示的输出轨迹让 DFlash2 草稿特别容易猜中（accepted=96/153=62.7%，每步 4.00 token，所以 Decode tok/s 高达 38.68）。看绝对 tok/s 就知道不能跨设备直接比。
> - **行内数据的自洽关系**：stock 每轮都是 32 步（`128−96`），fa 每轮都是 31 步（`128−97`）。fa 的 `predicted_ms` 少 158 ms，拆开来是：少做 1 步省约 103 ms + 其余步每步省 1.76 ms 约省 55 ms。因此**每步 −1.76 ms（−1.70%）是干净的单步收益**，而 `predicted_ms` −4.8% 里有一半是“碰巧多接受 1 个草稿 token”的运气成分。
> - **md5 一致很重要**：32K 下两边 5 次输出都是 `c59a5a0c…`（551 字）——在 32K 上重试拆分虽然换了稀疏计算的行分组，但没有触发贪心 token 翻转。

**32K 正式请求的预填充、热保护暂停与整请求墙钟分解（单位秒，来自 `prompt_ms` / 日志 `paused=` / curl `wall_s`）**

| 模式（每轮固定先 stock 后 fa） | 预填充 `prompt_ms` 均值 | thermal-guard 暂停均值（5 次合计） | decode `predicted_ms` 均值 | 整请求 `wall_s` 均值 |
|---|---|---|---|---|
| stock | 84.77 s（85.00/90.90/88.74/74.45/84.74） | 24.82 s（25.02/31.03/29.03/14.01/25.02，共 124.11 s） | 3.31 s | 89.15 s |
| fa 补丁 | 92.10 s（90.87/91.42/95.20/91.42/91.56） | 31.83 s（31.03/31.03/35.03/31.03/31.03，共 159.15 s） | 3.15 s | 96.28 s |

> **表注与读法**：
> - **这张表是给老师展示“科研诚实度”的关键**：32K 解码每步确实快了 1.76 ms、总 decode 快了约 0.16 s，但**用户等待的整请求时间从 89.15 s 变成了 96.28 s（慢了 7.13 s）**。
> - **慢在哪**：慢在预填充 `prompt_ms` 从 84.77 s 变成 92.10 s（+7.33 s），而预填里 thermal-guard 主动降温暂停从平均 24.82 s 变成 31.83 s（+7.01 s）——两者几乎 1:1 对应。
> - **为什么不能据此说补丁导致发热**：因为 `ab_fa.py` 每一轮都是先启动 stock 跑一次、再启动 fa 跑一次，没有反过来做 B→A 反序对照；跑到 fa 时上一个请求刚把机身/SoC 焐热，热暂停自然更多。严谨结论是：**32K 这类预填高达 80–90 s 的任务，首字等待被热保护主导，1.7% 的 decode 优化完全左右不了整请求体验**。

**32K 与 16K 逐算子 profile：256 维目标 FA 层单次调用分布**

| 指标（统计范围） | stock v81 | FA 对半重试 v81 |
|---|---|---|
| 32K：采样图数 / 目标 FA 层调用次数 | 60 个 decode-verify 图 / 600 次 | 58 个 decode-verify 图 / 580 次 |
| 32K：快簇与慢簇 ms/次 | 快簇 0.587 / 慢簇 1.363 | 无 >1.2 ms 调用（全部 ≤1.14 ms），均值约 0.89 |
| 32K：耗时 >1.2 ms 的调用占比（每步平均层数/10） | **81.8%**（8.18 层/步） | **0%**（0 层/步） |
| 32K：目标 FA 合计 ms/步 | 12.22 | **8.90**（−3.32，−27%） |
| 16K：目标 FA 层调用分布（1050/1140 次）与 FA 合计 ms/步 | 0.382–0.860 ms，均值 0.543；FA 5.43 ms/步 | 0.382–0.829 ms，均值 0.542；FA 5.42 ms/步 |

> **表注与读法**：
> - **读左半与右半**：左半（32K）清楚证明补丁的机制是对的——stock 在 600 次目标层调用里 >1.2 ms 的占 81.8%，补丁 580 次调用最大只有 1.136 ms，慢簇彻底消失。注意表述严谨性：我们没有在内核里加打印计数“回退了几次”，81.8%→0% 是**按耗时阈值统计的慢簇占比**（结合 s6/s7 的双峰形态，可以合理对应稠密回退，但严格说是耗时分布证据）。
> - **右半（16K）解释了为什么 16K 不该开这个补丁**：16K 的 FA 算子耗时两边一模一样（5.43 vs 5.42 ms/步，最大单次 0.86 vs 0.83 ms）。profile 只覆盖部分 decode 图（stock 46+55+4 张、fa 63+34+12+… 张），而且重试条件对**2 行子块**同样生效（`sub_rows_q > 1 && <= 8`），2 行块在 16K 即便压缩失败落稠密，耗时就几百微秒、混在 0.4–0.8 ms 簇里看不出来——但重试拆成单行稀疏改变了它的计算路径与求和顺序，最终改变了文本输出。

**16K 与 4K 端到端交错 A/B 对照（各次正式测量均值，同提示 128 输出 token）**

| 上下文（轮数） | stock ms/步（各轮） | FA 补丁 ms/步（各轮） | 步数 stock → fa | 输出 md5 与长度（stock vs fa） | predicted_ms 均值 stock → fa |
|---|---|---|---|---|---|
| 16K（3 轮） | 92.02（91.87/92.05/92.13） | **111.03**（110.48/111.53/111.07） | 58 步 → 69 步 | `a7527f34` 564 字（3/3）vs `9cfc7d15` 642 字（1 次）+ `aeffdcd3` 617 字（2 次） | 5.337 s → 7.661 s（+43.5%） |
| 4K（2 轮） | 93.26（85.96/100.55） | 91.61（86.55/96.66） | 55 步 → 59 步 | `f6fc0613` 608 字（2/2）vs `99959757` 638 字 / `1683f967` 599 字 | 5.136 s → 5.425 s（+5.6%） |

> **表注与读法**：
> - **16K 与 4K 的三个数字别记混**：16K ms/步均值 92.02→111.03 没错；但生成满 128 token 的总 decode 时间（`predicted_ms`）是 **5.337→7.661 s（慢 44%）**，因为步数从 58 变成 69 步、每步又慢 20.7%。4K 更典型：平均 ms/步看着从 93.26 降到 91.61（似乎略好），但 `predicted_ms` 从 5.136 涨到 **5.425 s（更慢）**——因为 fa 那两轮接受草稿更少、验证步数从 55 涨到 59。这就是**为什么汇报不能只看 ms/步均值，必须同时看生成 128 token 的总耗时**。
> - **md5 的非确定性细节**：stock 在 16K 和 4K 的多次重复中 md5 都固定不变；fa 在 16K 跑出两种文本（一次 642 字、两次 617 字）、4K 跑出两种文本（638 字、599 字）。说明补丁路径一旦偏离 stock 轨迹，后续解码落在数值不稳定区域，对细微运行差异敏感。

**块级 top-k（方向 2，修好入口与多 token 形状后）真机对照**

| 测试场景（SM8850，host 换 `libllama.so`，HTP 均 stock；每轮 1 次 warmup + 1 次正式测量，下表取正式轮） | stock 表现 | 块级 top-k 补丁表现 | 判定 |
|---|---|---|---|
| 4K（`n_max=5` 投机，128 输出） | `predicted_ms` 4589.31 ms / 54 步 = **84.99 ms/步**（末 30 步间隔中位 82.9 ms）；输出 `f6fc0613`（608 字） | **116.86 ms/步**（`predicted_ms` 5375.64 ms / 46 步；末 30 步间隔中位 116.1 ms），预填 `prompt_ms` 5.74→6.58 s（慢 14.8%）；输出 `ec7341f9`（541 字） | 每步慢 31.87 ms（+37.5%） |
| 32K（`n_max=5` 投机，128 输出） | `predicted_ms` 3309.22 ms / 32 步 = **103.41 ms/步**（末 30 步间隔中位 103.1 ms）；接受率 96/153（62.7%） | **143.28 ms/步**（`predicted_ms` 9170.05 ms / 64 步；末 30 步间隔中位 150.4 ms）；接受率 64/308（20.8%），输出 `a1a877b8`（591 字） | 每步慢 39.87 ms（+38.5%），128 tok decode 耗时 3.31→9.17 s（慢 2.77 倍） |
| 4K（`SPEC_OFF=1` 关投机，单 token decode） | 输出以 “The answer is: CAL-0001=92…” 开头，md5 `859b077d`（576 字）；`prompt_ms` 5671.18 ms | 输出以 “The calibration constant CAL-0001…” 开头，md5 `0324dbb3`（622 字）；`prompt_ms` 6530.90 ms（慢 15.2%） | **非无损**（单 token 下也不等价）；单 token 本身速度两边相当（67.81 vs 67.55 ms/token） |

> **表注与读法**：
> - **为什么这张表很重要**：它记录了否决方向 2 的完整证据链。单看投机验证下 4K/32K 变慢（按全请求每步计 +31.87/+39.87 ms/步；按日志末 30 步间隔中位计 +33.2/+47.3 ms/步），还可以争辩“是不是新加节点没优化好”；但 `SPEC_OFF=1` 单 token decode 下输出依然不同，直接说明**块级 top-k 选的 KV 集合与 token 级 top-k 不同**，不是等价计算——那即使以后优化快了也改变模型注意力结果，失去了“无损加速”的初衷。

### 图与怎么看图

![SM8850 FA 对半重试机制验证与端到端副作用（左：32K 单次 FA 耗时分布；中：32K 五轮 ms/步；右：16K 三轮 ms/步）](../results/figures/fig9_fa_sm8850.png)

> **图注**：(a) 横轴是单次目标 FA 层调用耗时（ms）、纵轴是调用次数：灰色 stock 分成两堆——左边 0.5–0.6 ms 一小堆（稀疏快路径）和右边 1.2–1.5 ms 一大堆（稠密回退，占 81.8%）；蓝色补丁把这些调用全部移到了中间 0.8–1.14 ms 一带，1.2 ms 红线右边彻底空了。(b) 32K 五轮配对：蓝点大多略低于灰点（5 轮 4 胜），连线很短（只差约 1.8 ms）。(c) 16K 三轮配对：红点全部远高于灰点（高出约 19 ms），原因是文本分叉后专家读盘等待变长。

### 给老师怎么讲（本节串词）

> “最后一次真机验证是在一台 SM8850 机器上做的，HTP 是 v81，所以我们所有的基线都在这台机器上重新测，没有套用前面 SM8975 的数字。两个方向的结果刚好相反相成：FA 对半重试这个补丁，从机制上看完全成功——左图灰色在 1.2 ms 以上的慢簇被彻底消掉了，目标注意力合计每步省了 3.3 ms。但放到端到端，32K 每步只快 1.7 ms、约 1.7%，而且用户真正等的整请求时间反而因为预填热暂停多了 7 秒而更久；更重要的是，在 16K 和 4K 上它改变了浮点求和顺序，让贪心生成的文字变了，16K 新文本的读盘模式变差，每步慢了 19 ms。块级 top-k 这边，我们先修好了上游两处代码 bug 才让它真正跑起来——其中一处是多 token 下 `get_rows` 必崩的形状 bug——但跑通后不仅更慢，单 token 解码输出都和原版不同，说明它不是无损的，所以我们直接否决。总的来说：这一周期真正能交付的还是 DDTree 和 lookahead 预取补丁这两个成果。”

### 结论

- **FA 对半重试（方向 1）机制成立**：32K 下耗时 >1.2 ms 的慢簇调用占比从 81.8% 降到 0%，目标 10 层 FA 合计从 12.22 降到 8.90 ms/步（−3.32 ms/步）；端到端 5 轮配对每步 103.43→101.67 ms（−1.76 ms，−1.70%，4/5 轮更快），且 32K 输出 md5 与 stock 完全一致。
- **但端到端收益被两件事抵消**：① 拆分重试增加了子块调用与失败扫描开销，FA 省的 3.32 ms 只有约 1.8 ms 落到步耗上；② 每轮固定先跑 stock 后跑 fa，补丁组预填时手机更热，thermal-guard 平均多停 7.01 s，把 decode 省下的 0.16 s 完全淹没，整请求 `wall_s` 反而 89.15→96.28 s。
- **副作用（16K/4K 输出分叉）**：补丁改变了部分子块执行的算子路径与 fp16 累加顺序，贪心 top-1 在数值临界处翻转，16K 与 4K 的文本和 stock 分叉（16K stock 3/3 固定 564 字，fa 出现 642 字与 617 字两种轨迹）。16K 新文本的专家 IO 吞吐下降（`pmgmt` 中位约 13→37 ms），加上验证步数 58→69，使 16K 每步从 92.02 涨到 111.03 ms。因此 C4 只能算“特定形状下小幅收益的实验补丁”，不建议无条件默认开启。
- **块级 top-k（方向 2）否决**：修通了两个上游缺陷（`is_pos_2d()` 对 M-RoPE 文本恒真；`run_block_topk` 多 token 时 `ggml_get_rows` 形状断言必崩），跑通后按 `predicted_ms/步数` 4K 慢 31.87 ms/步（84.99→116.86）、32K 慢 39.87 ms/步（103.41→143.28），且在 `SPEC_OFF=1` 单 token decode 下输出也与 stock 不同（非无损）→ 当前实现不值得继续；其中多 token `ggml_get_rows` 形状修复本身是独立成立的上游 bugfix。

### 原始数据、脚本与相关报告
**数据与补丁**：
- [本轮全部数据目录](../results/fa_retry_2026-12-24/)
- [交错 A/B 记录 `ab_fa.jsonl`](../results/fa_retry_2026-12-24/ab_fa.jsonl)
- [32K stock profile（压缩）](../results/fa_retry_2026-12-24/prof_prof_32k_stock_stock.txt.gz)
- [32K fa profile（压缩）](../results/fa_retry_2026-12-24/prof_prof_32k_stock_fa.txt.gz)
- [FA 对半重试补丁 `fa-sparse-halve-retry.patch`](../results/fa_retry_2026-12-24/fa-sparse-halve-retry.patch)
- [块级 top-k 补丁（含形状修复，已否决）`qsa-block-topk-1d-pos.patch`](../results/fa_retry_2026-12-24/qsa-block-topk-1d-pos.patch)
- [块级 top-k 对照日志与输出原文目录 `block_topk/`](../results/fa_retry_2026-12-24/block_topk/)
- [`SPEC_OFF=1` stock 输出原文（`stock4k_so.txt`）](../results/fa_retry_2026-12-24/block_topk/stock4k_so.txt)
- [`SPEC_OFF=1` 块级 top-k 输出原文（`topk4k_so.txt`）](../results/fa_retry_2026-12-24/block_topk/topk4k_so.txt)

**脚本**：
- [ab_fa.py（本轮 A/B）](../results/fa_retry_2026-12-24/ab_fa.py)
- [prof.py / ana_fa.py（profile 采集与分析）](../results/fa_retry_2026-12-24/prof.py)

**报告**：
- [本轮专页（含图 9、完整表注与讲法）](fa-retry-2026-12-24.html)
- [原始数据目录 README](../results/fa_retry_2026-12-24/README.md)
