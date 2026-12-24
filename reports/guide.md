# 汇报导航：实验、开关、代码与讲解路线全解

> **这个页面是给汇报人（你）准备的“总控台”。** 汇报时建议直接从本页的路线表开始点鼠标：每一站都写明了**打开哪个页面、指着哪张图/哪张表、口头怎么讲**。所有开关名、环境变量、替换的 `.so` 库和代码改动文件都在本页有索引；各实验页（`sessions.html` 第 1–8 次）里每张表、每张图下面也单独写了说明和讲解词。

<div class="toc" markdown="1">
**本页目录**：
[0. 怎么点鼠标（汇报路线）](#route) ·
[1. 硬件、模型与基线开关](#base) ·
[2. 开关与指标公式速查](#metrics) ·
[3. 我们改了哪些代码（含 diff）](#code) ·
[4. 全部实验“场景×开关×代码”矩阵](#matrix) ·
[5. 8+1 张图逐图讲解](#figs) ·
[6. 老师高频追问与标准答案（FAQ）](#faq)
</div>

<a id="route"></a>
## 0. 怎么点鼠标（汇报路线与串场话术）

### 0.1 开场 30 秒：先把整件事一句话讲清

<div class="talk" markdown="1">
<span class="lbl">可以直接念的电梯陈述：</span>

“我们在手机 NPU（高通 Hexagon HTP）上测了 MobiInfer v0.5.7 跑 Qwen4-35B-A3B 从 1K 到 32K 的长上下文性能，完成了您布置的基线、计时拆解和瓶颈方向评估。拆解发现：**32K 掉速的根源不是 KV 放不下内存，而是注意力每步仍扫描全部 KV，加上 QSA 挑选位置的开销**；同时每步还有一部分时间花在**从闪存同步读 MoE 专家权重**。围绕这两个瓶颈，我们拿到了**两个可复现的正收益成果**：一是**开启 DDTree 树状验证**，32K 解码速度提升 **38%**（不改代码，只改投机验证方式，代价是输出轨迹与链式不同）；二是**修复 MoE lookahead 预取的自适应判据**，写了一个源码补丁，32K 提速 **3.3%**、4K 提速 **2.4%**，**输出文本逐 token 完全一致**。此外我们还把复盘发现的两个注意力稀疏化方向写成了内核/图补丁并做了真机验证：一个只对 32K 有 1.7% 的每步收益且有副作用，另一个修通后更慢且非无损，被我们否决了。”
</div>

### 0.2 标准汇报路线（约 20–25 分钟，7 站，全程在本网站内跳转）

| 站 | 点击这里打开 | 页面打开后看什么（指哪里） | 你口头怎么讲（核心话术） | 时长 |
|---|---|---|---|---|
| **1. 研究问题与基线** | [首页 `index.html`](index.html) | 顶部介绍段 + “关键结果”六档基线表 + 第一张蓝/绿曲线图（图注在图下） | “输入从 1K 涨到 32K，Prefill 从 783 掉到 521 tok/s，Decode 从 30.6 掉到 24.4 tok/s。但注意 32K 的 Prefill 里混了 26 秒主动降温暂停，Decode 的 109.5 ms 也是高负载下的中位数——这两个口径问题我们后来专门查清了。” | 2.5 min |
| **2. 瓶颈定位（老师任务第 2 条）** | [第 1 次实验 `sessions.html#s1`](sessions.html#s1) | 先看“本次开关与代码”“实验场景”，再看“每 decode 步的 HTP 算子耗时”表和图 1–图 4 的图注 | “用引擎自带的 HTP 硬件计时器把每一步拆开：MoE 计算、GDN 线性注意力、常规投影几乎不随长度变；真正涨的只有全注意力 KV 扫描（1.5→15.5 ms）和 QSA 挑位置（0.55→4.42 ms）。QSA 虽然每步只选 2048 个位置，但只是把没选中的位置写成 `-inf` 掩码，FA 内核仍在扫全部 33792 格 KV。” | 4 min |
| **3. 第一个成果：DDTree（+38%）** | [最终成果页 `outcomes.html`](outcomes.html#outcome1)（先看 DDTree 部分） | 成果①的“开关与对照场景”框 → 图 5（左右两子图） → 32K/16K/4K 数据表下的表注 | “我们发现草稿宽度加到 6 行以上 HTP 步耗翻倍，所以加宽链式草稿没用。DDTree 不改代码，只是把同样的验证行组织成树：32K 每步接受 token 从 2.67 涨到 4.00，Decode 从 29.7 涨到 41.0 tok/s（+38%）。代价是输出文本与链式不同，属于解码策略改变，上线前要做质量评估；16K 这条提示上持平。” | 4 min |
| **4. 第二个成果：lookahead 预取补丁（+3.3%）** | [最终成果页 `outcomes.html#outcome2`](outcomes.html#outcome2) | 成果②的“开关与换库清单” → “代码改了哪几行”（新旧判据 diff） → 图 6 与配对表注 | “每步还有十几毫秒在等闪存读专家。控制器有个自适应逻辑：命中率太高时把预读深度从 4 降到 0。它的判据 `pf_used/unique < 1.5%` 分母用错了——深度 4 每层最多管 4 个专家、每层约 29 个 unique 专家，这个比例天生就在 1% 左右，导致预读在还有 35–56% 命中率时被误关、而且关了就很难再打开。我们把判据改成‘预取实际省掉的 miss 占比 <3%’，32K/4K 各 3 轮配对全胜，输出 md5 完全一致。” | 4.5 min |
| **5. 六档精细复测与离线复盘** | [第 6 次 `sessions.html#s6`](sessions.html#s6) → [改进方向页 `directions-2026-12-24.html`](directions-2026-12-24.html) | s6 的六档 DSP 分桶表 → 方向页顶部“验证结论速览”+ 图 7、图 8（图注已写好） | “后来用同一构建、同一提示族复测六档，DSP 增量 15.9 ms 里目标注意力层占 12.32 ms（77%）。进一步看单次层调用是双峰的：32K 有 52% 的层调用回退成稠密扫描（0.49 vs 2.16 ms/次），根因是 VTCM 压缩缓冲按 `4×Br/sub_rows` 分 chunk，6 行验证拆成 4+2 后 4 行块只有 4 个 chunk（≤320 个 run）。另外 QSA 已有的块级 top-k 被 `is_pos_2d()` 误挡，从未在文本上运行。” | 3.5 min |
| **6. 真机验证结果：正收益有限、果断否决坏方向** | [FA/块级 top-k 验证专页 `fa-retry-2026-12-24.html`](fa-retry-2026-12-24.html) | 顶部判定速览 + **图 9 三个子图** + 三张数据表的表注（注意此页换到了 SM8850 / v81 设备） | “换了台 SM8850 真机验证这两个方向。FA 对半重试确实把慢调用簇消掉了，目标 FA 从 12.22 降到 8.90 ms/步，但端到端每步只省 1.76 ms（103.43→101.67），而且因为浮点累加顺序改变，16K 和 4K 的贪心输出分叉、专家 IO 变差，整请求墙钟反而变长。块级 top-k 修了入口和多 token 形状断言两个上游 bug 才跑通，结果 4K/32K 都慢了三四十毫秒/步，且单 token 解码输出也不同——证明非无损，直接否决。” | 3.5 min |
| **7. 收尾：贡献与遗留项** | 回到 [首页 `index.html`](index.html#directions) 或 [实验方法 `experiment-method.html`](experiment-method.html) | 首页“改进方向”总结段，或实验方法第 0 节任务对照 | “总结：三个老师布置的任务都完成并超额做了代码级优化。两个正向成果里，DDTree 可直接用开关复现，lookahead 补丁源码 + 单测 + PR 说明都已就绪（尚未向上游仓库正式提 PR）。稀疏 FA 和块级 top-k 的真机结果如实说明：不是所有算子级加速都能变成端到端加速，浮点归约顺序变化引起的输出分叉是主要约束。” | 1 min |

### 0.3 如果老师只给 8–10 分钟（精简 4 站路线）

1. **[首页](index.html) 六档基线表**（1.5 min）：讲 1K→32K 的现象和“KV 读带宽瓶颈而非容量瓶颈”。
2. **[最终成果页 `outcomes.html`](outcomes.html)**（4 min）：直接讲两个正收益（DDTree +38%、lookahead +3.3%），用图 5 和图 6，强调“一个不改代码只调策略，一个改约 10 行逻辑且输出完全不变”。
3. **[验证专页 `fa-retry-2026-12-24.html`](fa-retry-2026-12-24.html)**（2.5 min）：讲图 9，展示后续两个方向一个只有 1.7% 且分叉、一个否决，体现科研判断诚实可靠。
4. **[实验记录页 `sessions.html`](sessions.html)** 顶部目录（1 min）：告诉老师 8 次实验每次的目标、开关、数据和脚本都在这页，可随时点开核查。

### 0.4 老师布置的三项任务完成情况对照

| 老师任务要求 | 对应实验与网站位置 | 完成情况 |
|---|---|---|
| 1. 选约 1K、2K、4K 等输入长度，记录首字延迟（TTFT）、Prefill、Decode 速度 | E4–E6 → [实验方法](experiment-method.html)、[第 1 次 `sessions.html#s1`](sessions.html#s1)、首页基线表 | **超额完成**：测了 6 档（实测 945 / 1991 / 4090 / 7937 / 15983 / 33727 tokens）；TTFT 对 1K/2K/4K 流式实测；Prefill/Decode 六档全测；后续第 6 次又复抓六档并剥离 thermal-guard 降温暂停 |
| 2. 用计时埋点拆解 Decode，检查 QSA、KV Cache 访问、MoE 专家计算等，量化随上下文增长的新增开销 | E7–E8 → [完整报告 §3](report.html)、[第 6 次 `sessions.html#s6`](sessions.html#s6) | **超额完成**：用 HTP 算子级硬件计时（`GGML_HEXAGON_PROFILE=1`）拆出 MoE / Dense / GDN / FA / QSA / Hadamard；用 `LLAMA_MOE_LOG_EVERY_STEP=1` 和 simpleperf 拆出主机侧 UFS 读专家、槽位安装与拷贝开销 |
| 3. 根据实测瓶颈选一项深入评估 | E10 → [完整报告 §4](report.html)、[方向复盘](directions-2026-12-24.html) | **完成且不止于评估**：选定 QSA 块稀疏 KV 访问做内核/图级实现并多轮真机 A/B；另定量评估了 KV 卸载 UFS、调低 top-k 预算、投机宽度与 DDTree、MoE 预取策略，产出 2 个正向成果和 3 个内核/模型源码补丁 |

---

<a id="base"></a>
## 1. 硬件、模型与基线配置（所有实验的共同背景）

### 1.1 两台真机、5 个 QDC 会话与 8 次记录

QDC（Qualcomm Device Cloud）交互式会话到期后会被平台回收（SSH 端口转发返回 `administratively prohibited`），每次换新会话要重新下载 24 GB 模型或传缓存包。因此全周期跨了 5 个 QDC 会话、涉及**两台不同型号的 SoC**：

| 记录编号 | 时间（2026 年） | QDC 会话 / 设备 | SoC 与 HTP skel | 引擎/库状态 | 核心任务 |
|---|---|---|---|---|---|
| 第 1 次 `s1` | 12-22 12:00–17:00 | `sa1142216` | **SM8975** / Hexagon **v85** | stock v0.5.7（`9e44f47`） | 六档基线、TTFT、逐算子拆解、QSA/KV 方向评估 |
| 第 2 次 `s2` | 12-22 22:00–12-23 00:30 | `sa1143615` | **SM8975** / **v85** | 自编译图级拆分版 + 逐行回退内核版 | 稀疏 FA 首次落地（图级拆分 vs 内核逐行回退） |
| 第 3 次 `s3` | 12-23 12:20–14:25 | `sa1145106` | **SM8975** / **v85** | stock 与补丁 v85 内核 + stock host | 稀疏 FA 严格 A/B、`n_max` 扫描、DDTree、宽度自适应 |
| 第 4 次 `s4` | 12-23 15:40–19:00 | `sa1145106`（同会话续） | **SM8975** / **v85** | stock v0.5.7（只改环境变量） | MoE 槽位读盘深挖、窗口/IO/decode-split 调参、发现 lookahead 漏洞 |
| 第 5 次 `s5` | 12-23 19:42–21:00 | `sa1146107`（新设备） | **SM8975** / **v85** | stock 与 lookahead 补丁两套 host 库 | 写 lookahead 补丁、3% 阈值定稿、最终 PR A/B、主机单测 |
| 第 6 次 `s6` | 12-23 22:36–23:30 | `sa1146107`（同会话续） | **SM8975** / **v85** | stock `libllama.so`（md5 `ab877b11…`） | 六档同构建细粒度 trace、FA 双峰统计、simpleperf 采样 |
| 第 7 次 `s7` | 12-24 00:40–02:00 | 无（离线复盘） | 分析 `sa1146107` 的 trace/日志 | 无真机运行 | 定位 FA 容量回退根因、块级 top-k 被误挡、thermal-guard 暂停 |
| 第 8 次 `s8` | 12-24 16:27–17:50 | `sa1148128`（新设备） | **SM8850** / Hexagon **v81** | stock v81 与 FA 对半重试 v81；stock 与块级 top-k host 库 | 真机验证 FA 对半重试与块级 top-k（含上游形状 bug 修复） |

> **汇报提醒**：第 1–7 次全部在 **SM8975（v85）** 上；只有第 8 次在 **SM8850（v81）** 上。老师问“32K 每步到底多少毫秒”时，先说是哪台机器、哪次会话（见 FAQ Q1）。

### 1.2 模型、推理栈与编译环境

- **引擎源码**：`Mobiinfer-Android` tag **v0.5.7**（versionCode 25，commit **`9e44f47`**）。所有基线测量不改算子源码；性能补丁都在这个 commit 上打 patch 后重编。
- **交叉编译**：x86_64 Linux + Docker 镜像 `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`（Hexagon SDK 6.7 / tools 21.0.04 / NDK r29）；`-DGGML_OPENCL=OFF`（v0.5.7 的 OpenCL 后端与 NDK r29 不兼容，Qwen4 走 HTP 不需要它）；`ggml/src/ggml-hexagon/CMakeLists.txt` 只保留 v79/v81/v85 skel（构建兼容补丁 `v057_build_cmake.patch`）。需要 `-DLLAMA_BUILD_ANDROID_SERVER=ON` 才能生成 Android 版 `llama-server`。
- **目标模型**：Qwen4-35B-A3B **Q2_K**（`qwen4-les-hexagon.gguf`，13.22 GB）。混合架构共 40 层：
  - **30 层 GDN 线性注意力**：每步约 4.6–5.0 ms，不随上下文长度增长；
  - **10 层全注意力**：第 l3/l7/l11/…/l39 层，`head_dim=256`，配 **QSA** 稀疏掩码——indexer 给历史 KV 打分，每行只选 **2048** 个 token（加上边界/对齐后 top-k 宽度为 2051），把其余位置在 mask 里置 `-inf`；
  - **MoE**：总参数 35B、激活约 3B，每层 top-8 路由；专家权重不放在主 GGUF 里，而是拆成 **40 个外置 HTP tiled 专家包**（`layer_000.bin`–`layer_039.bin`，共 **10.57 GB**）放在手机 UFS 闪存，运行时靠内存里的专家窗口缓存与预读搬运；
  - **位置编码**：IMROPE（M-RoPE 变体），`n_pos_per_embd() = 4`（顺序位置复制到各位置分量），纯文本 4 个位置分量值相同——这点是后面块级 top-k 判断的根据。
- **草稿模型**：**DFlash2** `Q4_0`（328 MB），5 层，`head_dim=128`，自带 **2304 格滑窗 KV**，每步草稿前向只花约 4.3–4.5 ms（不随上下文增长）。
- **内存与模型校验**：16 GB RAM；44 个模型/专家/清单文件在手机端 `sha256sum` 与官方 `SHA256SUMS` **44/44 一致**（`results/integrity/`）。KV+indexer 缓存在 32K 用 Q8_0 时仅 **394.5 MiB**（占 16 GB 的 2.5%）。

### 1.3 请求与提示词控制（为什么数据能横向比）

- **提示族 v2（`make_prompts_v2.py`）**：固定开头指令（要求回答技术档案中的校准常数）+ N 个带唯一编号 `CAL-0001…` 的同风格段落 + 固定结尾短问题。段落数 5/11/23/45/91/192 对应六档，用 `llama-tokenize` 实测 token 数为 **945 / 1991 / 4090 / 7937 / 15983 / 33727**。
  - 为什么放弃 v1 提示？v1 不同长度拼的内容不同，DFlash2 草稿接受率在 **33%–52%** 大幅波动，把“上下文变长”和“文本好不好猜”两个效应混在一起；v1 的流式首块有时只是换行 `\n\n`，也会污染首字延迟。
- **三种请求 JSON**（`results/prompts/`）：
  - `req2_<tag>_128.json`：**基线与正式 A/B 都用它**。`n_predict=128, temperature=0, seed=42, cache_prompt=false, ignore_eos=true, stream=false`。
    - `cache_prompt=false`：每次完整重算 prompt（`cache_n=0`），不命中上一轮 KV 缓存；
    - `ignore_eos=true`：强制生成满 128 token，防止回答长短不一导致计时不可比；
    - `temperature=0`：贪心解码，消除采样随机性（注意：贪心只消除“抽样”随机，不消除浮点归约顺序变化导致的临界 token 翻转）。
  - `req2_<tag>_32.json`：早期 profile 抓 trace 用（32 token，缩短抓 trace 时间；第 1 次 `profile_breakdown.csv` 就是它抓的）。
  - `req2_<tag>_stream.json`：`n_predict=8, stream=true`，只用来测 TTFT。
- **执行位置与切档方式**：请求都在**手机内部**用 `curl http://127.0.0.1:8080/completion` 走回环地址发送，不受沙箱到手机 SSH/adb 隧道波动影响。`-c`（上下文大小）是启动参数，**换上下文长度必须重启 `llama-server`**；换库也必须杀掉旧进程、复制 `.so` 并校验 `md5sum` 后再启动。正式测量前每档先跑 1 次 **warmup**（日志 `rep=-1`）不计入统计。

---

<a id="metrics"></a>
## 2. 开关总表与指标公式速查

### 2.1 基线开关总表（`run_qwen4_server.sh` 固化了什么，哪些实验动了它）

下表“基线值”是第 1 次以及后续未特别说明时的默认状态。**粗体标出的改动行**就是老师问“你们打开了/关闭了哪个开关”时的答案。

| 类别 | 开关 / 参数 | 基线默认值 | 含义与在哪些实验里被改动 |
|---|---|---|---|
| 计算后端 | `--device HTP0`、`-ngl 99`、`GGML_HEXAGON_DEVICES=1`、`MTMD_BACKEND_DEVICE=HTP0` | 全程不变 | 算子和层全部 offload 到单颗 Hexagon NPU（HTP0），CPU 只跑图调度、采样和 MoE 槽位 IO |
| HTP 运行 | `GGML_HEXAGON_MBUF=256M,512M,4G`、`OPPOLL=1`、`MOE_HMX_PIPELINE=1`、`GRAPH_CACHE_ENTRIES=256` | 全程不变 | HTP 显存池、算子轮询、MoE HMX 流水与图缓存；所有实验一致 |
| 注意力 | `-fa on`（FlashAttention） | **全程开** | 所有 FA 实验都在 `-fa on` 前提下，对比的是 HTP FA 内部的稀疏/稠密路径，不是开关 `-fa` |
| 批与线程 | `-b 1024 -ub 1024 -t 4 -tb 4` | 全程不变 | prefill ubatch 1024 token；CPU 4 线程；`--no-warmup --cache-ram 0` |
| KV Cache 精度 | `-ctk $CTK -ctv $CTV` | 脚本默认 `f16`；**实际分两组** | **第 1 次基线**：1K/2K/4K/8K（`CTX_SIZE` 分别为 8192/8192/8192/8192）用 **F16 KV**，16K（`CTX_SIZE=32768`）和 32K（`CTX_SIZE=34048`）用 **Q8_0 KV**；**第 2–8 次所有 A/B 与 s6 六档**统一 **`CTK=q8_0 CTV=q8_0`**（为防超长序列显存不够） |
| KV 分页 | `LLAMA_KV_PAGED=1`、`LLAMA_KV_PAGED_BLOCK_SIZE=256` | `CTX_SIZE>4096` 时开 | 分页 KV 块大小 256；注意第 6 次 1K（`CTX=2048`）和 2K（`CTX=4096`）不满足 `>4096`，这两档 KV 分页关，4K/8K/16K/32K 开 |
| 采样 | `--temp 0`、`--reasoning off` | 全程不变 | 贪心解码、关闭思维链输出 |
| 投机模型 | `--spec-type draft-dflash --spec-draft-model Qwen4-35B-A3B-Dflash2-Q4_0.gguf --spec-draft-device HTP0 --spec-draft-ngl 99` | 全程默认 | DFlash2 草稿跑在同一个 HTP 上；只有第 8 次 `SPEC_OFF=1` 对照把它换成 `--spec-type none`（纯单 token decode） |
| 草稿宽度 | `SPEC_DRAFT_N_MAX` → `--spec-draft-n-max` | **5**（验证行数 = `n_max+1` = **6**） | 第 3 次扫过 `n_max = 3/4/5/6/8`；DDTree 主成果用 **`SPEC_DRAFT_N_MAX=8` + `EXTRA_ARGS="--spec-ddtree"`** |
| DDTree | `EXTRA_ARGS="--spec-ddtree"`（不传即链式） | 默认关（链式） | **成果①的核心开关**：`--spec-ddtree` 开树状验证；对照组不传该参数且 `SPEC_DRAFT_N_MAX=5` |
| 投机宽度自适应 1 | `LLAMA_SPEC_ADAPTIVE`（对应源码 `params.adaptive`） | `common.h` 里 **`false`**（CLI 默认关） | 按草稿接受率/置信度动态伸缩草稿长度。第 3 次实验组设 **`LLAMA_SPEC_ADAPTIVE=1`** 测试宽度自适应；严格 A/B 与 DDTree 主表显式设 `=0` 关掉 |
| 投机宽度自适应 2 | `LLAMA_SPEC_IO_ADAPTIVE` | **默认开（1）** | 按 MoE I/O miss 代价与吞吐收益在线调整草稿深度 `k`（源码注释注明 MoE decode 默认开；窗口上限保护 `win_cap` 只在 `W<112` 触发，基线 `W=236` 不触发）。严格 A/B 设 `LLAMA_SPEC_IO_ADAPTIVE=0` 一起关；`ab_adapt.py` 的“默认配置”行保留它为 1、`LLAMA_SPEC_ADAPTIVE` 未设 |
| MoE 专家窗口 | `LLAMA_MOE_DECODE_WINDOW=236`（`W`）、`LLAMA_MOE_DYNAMIC_WINDOW=1`、`LLAMA_MOE_CHUNK_SLOTS=60`、`LLAMA_MOE_CHUNK_BUDGET_CHUNKS=128` | 默认 `W=236` | 专家常驻窗口大小与动态窗口。第 4 次试过 **`W=252` + `CHUNK_SLOTS=64`**（miss 45.8→39.5 但 `pmgmt` 不降，端到端持平） |
| MoE 读盘 IO | `LLAMA_MOE_IO_POOL=1`、`LLAMA_MOE_IO_THREADS=8` | 默认 8 线程 pread | 第 4 次扫过 IO 线程数、`LLAMA_MOE_IO_ZEROCOPY_DIRECT=0`、`LLAMA_MOE_O_DIRECT=0`、`LLAMA_MOE_IO_CHUNK_STEAL=2`，均无稳定收益 |
| MoE 预读 lookahead | `LLAMA_MOE_LOOKAHEAD_PREFETCH=1`、`LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=4`（K=4）、`LLAMA_MOE_LOOKAHEAD_HORIZON=2` | **预取开、深度 4、自适应控制器开** | 当前步计算时提前把后续可能用到的专家读进预取池。第 4 次设 **`LLAMA_MOE_LOOKAHEAD_ADAPTIVE=0`** 强制深度恒为 4（+4.4% 32K），另试 `PREFETCH_DEPTH=8` 无增益；第 5 次成果②补丁**不改这个开关**，只改控制器内部“何时降到 0”的判据 |
| MoE 其它预填/重叠 | `PREFILL_WARM_ROWS=1024`、`PREFILL_PREFETCH=1`、`DECODE_SPLIT_OVERLAP`（auto） | 默认预热开 | 第 4 次强制 **`LLAMA_MOE_DECODE_SPLIT_OVERLAP=1`**：略慢且改变输出，放弃 |
| QSA 块级 top-k | `LLAMA_QSA_BLOCK_TOPK` | **源码默认 true**（env 不设即为 true） | 但第 1–7 次从未执行：入口被 `ubatch.is_pos_2d()` 挡住（Qwen4 `n_pos=4` 恒真）。第 8 次补丁改入口后才真正跑通；补丁下可用 **`LLAMA_QSA_BLOCK_TOPK=0`** 强制关掉做对照 |
| 图级按行拆 FA | `LLAMA_Q4_QSA_ROW_FA`（**我们补丁 C1 新增**） | 补丁未打时不存在；打了补丁默认 0 | 第 2 次实验设 **`LLAMA_Q4_QSA_ROW_FA=1`** 开启 6 行拆 6 次单行 FA；后续 A/B 明确设 `=0` 确保图结构为 stock |
| 热保护 | `thermal-guard`（Android 版默认开，源码 `tools/server/server-thermal-guard.h`） | **全程保持开启** | 触发条件：`AThermal` 状态 ≥ SEVERE(3) 且 prompt ≥ 8192 tokens；行为：每轮询周期暂停 `2s + 1s×(连续次数−1)`（上限 6s），约每 2048 prompt tokens 触发。本轮**没有关掉它跑数**，而是从日志 `[thermal-guard] … paused=…ms` 单独累加扣除 |
| 逐算子计时 | `GGML_HEXAGON_PROFILE=1` + `LLAMA_Q4_DSP_PROFILE_PATH=<文件>` | 关（只计时测量时开） | 在每个 HTP 算子前后读硬件 QTimer，写出 `算子名 | … | 维度 | 起止/耗时` trace。**开 profile 会增加调度开销**，所以算子 ms/步用于结构拆解，端到端速度以不开 profile 的请求为准 |
| 逐步 MoE 日志 | `LLAMA_MOE_LOG_EVERY_STEP=1` | 关（MoE 分析时开） | 每步输出 `miss / hit / pmgmt / install / pread_wall / pread_sum / pfread / pfpub / interval_ms` 等字段，用于读盘瓶颈分析 |

### 2.2 指标与公式（每个缩写都能解释给老师听）

所有 `predicted_*` / `draft_*` 数值直接来自 llama-server `/completion` 返回的 `timings` JSON：

| 指标 | 精确定义 / 公式 | 用真实数据算一遍（来自第 8 次 `ab_fa.jsonl`） | 易错点提醒 |
|---|---|---|---|
| **TTFT（首字延迟）** | 发出流式请求到收到首个**非空白 content token** 的时间 | 1K / 2K / 4K = **2.10 / 3.34 / 5.97 s** | 流式首块可能是 `\n\n`，不能只看第一个 chunk（v1 踩过坑） |
| **Prefill tok/s** | `prompt_per_second = prompt_n ÷ (prompt_ms/1000)` | 32K：33727 tokens，若 `prompt_ms` 含 26 s 热暂停则显示 **521 tok/s**，扣除暂停后约 **680–700 tok/s** | 32K 必须说明是否扣除了 thermal-guard 暂停 |
| **verify 步数 `steps`** | `predicted_n − draft_n_accepted`（每步验证出 1 个目标 token + 若干接受的草稿 token） | `128 − 96 = 32` 步 | 不要用 `predicted_n / n_max` 估算步数，接受多少草稿取决于模型 |
| **每步耗时 ms/步** | `predicted_ms ÷ steps` | `3308.1 ms ÷ 32 = 103.38 ms/步` | 它是“一个完整 verify 周期”的耗时（含目标模型前向、MoE 槽位读盘/安装、主机调度等），不是单算子耗时 |
| **每步产出 tokens/步** | `predicted_n ÷ steps` | `128 ÷ 32 = 4.00 tok/步` | fig4 里另画了一条蓝线 `1 + 5×p_acc`（如 `1+5×0.25≈2.25`），只是按链式理论公式的近似，与实测 `predicted_n/steps` 略有差异（链式前缀截断、末步草稿数不足 `n_max`） |
| **draft 接受率 `accept`** | `draft_n_accepted ÷ draft_n` | `96 ÷ 153 = 62.7%` | 分母 `draft_n` 是实际发出的草稿 token 数（末步可能少于 `n_max`），所以 `accept=62.7%` 时 `tokens/步` 是 4.00 |
| **Decode tok/s** | 服务端 `predicted_per_second = predicted_n ÷ (predicted_ms/1000)` | `128 ÷ 3.3081 = 38.69 tok/s`（也等于 `4.00 ÷ 0.10338 = 38.69`） | 当 tokens/步不变时，`tok/s` 与 `ms/步` 互为倒数：lookahead 32K 是 `81.94→79.32 ms/步`（步耗时 **−3.2%**），对应 `32.55→33.62 tok/s`（**+3.3%**），两个百分数都对，口径不同 |
| **`predicted_ms`** | 生成全部 128 token 的纯 decode 总耗时（不含 prompt） | s8 32K stock 均值 `3309.7 ms`，补丁 `3151.8 ms`（−158 ms） | `predicted_ms` 的变化 = **步数变化** + **每步耗时变化**两部分！s8 的 −158 ms 里约 −103 ms 来自少做 1 步验证（32→31 步），只有约 −55 ms 来自每步变快 |
| **`wall_s`（整请求墙钟）** | 客户端发请求到收完整响应的总时间 ≈ `prompt_ms + predicted_ms` + 少量开销 | s8 32K stock 均值 **89.15 s**，fa 均值 **96.28 s** | 给老师看“用户实际等多久”要看它或 TTFT，不能只看 decode ms/步 |
| **输出 md5 / `content_len`** | 128 token 解码后完整文本的 MD5 哈希与字符数 | lookahead：两边都 `004f6ce8…`；s8 16K：stock `a7527f34…` vs fa `9cfc7d15…` / `aeffdcd3…` | **md5 相同 = 输出逐 token 完全一致（无损）**；md5 不同 = 轨迹分叉，可能由贪心 logits 临界翻转（浮点累加顺序变）或选中的 KV 集合不同引起，需用关投机（`SPEC_OFF=1`）单 token 对照进一步区分 |

### 2.3 MoE 日志与注意力内核里的专有名词

| 名词 | 含义 | 在结果里怎么用它判断机制 |
|---|---|---|
| `miss` / `unique` | 每步路由命中的专家里不在内存窗口内的次数（同步 miss 会卡住计算）/ 窗口内去重后的专家数 | `miss` 越多，同步读盘越多；lookahead 补丁使 32K `miss` 从 27.3 → 17.4 |
| `pmgmt` | 一步中专家槽位管理（安装新专家进槽位）花费的总墙钟 ms | 第 4 次发现 `pmgmt ≈ install ≈ pread_wall`（约 21–22 ms/步），证明瓶颈是等闪存读盘而不是 CPU 装槽逻辑本身 |
| `pread_wall` / `pread_sum` / `io` | 8 个 IO 线程 `pread` 系统调用墙钟合计 / 各线程读耗时累加 / 等效 IO 吞吐（GB/s） | `pread_sum` 是 `pread_wall` 的约 4–5 倍 → 8 线程实际并发度只有约 4–5 |
| `pfread` / `pfpub` / `pf_hit` / `pf_used` | 预取读次数 / 预取发布到池里的专家数 / 预取命中率（发布的被用到比例）/ 窗口内预取命中次数 | 降档到 depth=0 后 `pfread` 从约 13–18 掉到 0.4，预取几乎停摆；补丁版 `pfread` 保持在 13.3 |
| `pf_share`（旧） | `pf_used / unique_experts`：预取命中占该层去重专家总数的比例 | 旧判据 `pf_share < 1.5%` 误杀预取，因为 K=4 预取器结构上限只有约 4/29=13.8%，实测 ~1% |
| `pf_saved`（新，补丁引入） | `pf_used / (pf_used + demand_misses)`：本来会 miss 的访问里，被预取真正省掉的比例 | 无量纲、不受 K 大小限制；新判据要求 `pf_saved < 3%` 才允许判“预取可省” |
| `Br` / `Bc` | HTP HMX FlashAttention 的 query 分块行数 / KV 分块列数 | decode verify 6 行 query 时 `Br=4`，所以拆成 **4 行块 + 2 行块** 两个稀疏子块执行 |
| `chunk` / `run`（block-4 run） | 压缩 mask 缓冲区里的一段连续描述符块 / 相邻被选中 block-4 列组成的一段连续行程（run） | mask 缓冲大小 = `4 × Br × Bc × 2B`，可用 chunk 数 = `max_chunks = 4×Br/sub_rows`；4 行子块只有 `4×4/4 = 4` 个 chunk，每 chunk 最多 80 个 run（DMA 描述符 255 个限制）→ 合计 ≤320 个 run |
| 稀疏路径 vs 稠密回退 | 压缩成功：只 gather/扫描压缩后的选中 KV 块；失败：回退为扫描完整 `n_kv`（mask 里未选位置是 `-inf`） | SM8975/v85（s6/s7）：32K 稀疏 **0.49 ms/次**、回退 **2.16 ms/次**、回退率 52.1%；SM8850/v81（s8）：快簇 0.59 ms、慢簇 1.36 ms、>1.2 ms 慢调用占 81.8%（阈值分法见 FAQ Q6） |

---

<a id="code"></a>
## 3. 我们改了哪些代码（与只调开关的实验严格区分）

**一句话原则**：全周期只有 **4 项性能源码改动**（C1 图级按行拆 FA、C2 内核逐行回退、C3 lookahead 预取判据补丁、C4 FA 对半重试）和 **1 项验证性源码改动**（C5 块级 top-k 修复），外加 **1 项构建配置裁剪**（C0）。**最大的正收益 DDTree 没有改任何一行代码**，只用引擎已有的 `--spec-ddtree` 开关。

### 3.1 代码改动总览表

| 编号 | 性质 | 修改的文件 | 编译后替换哪个 `.so` | 对应实验 | 最终结论 |
|---|---|---|---|---|---|
| **C0** | 构建配置（非性能逻辑） | `ggml/src/ggml-hexagon/CMakeLists.txt`（去掉 v73/v75 skel 编译行）+ cmake 参数 `-DGGML_OPENCL=OFF` | 只影响产物列表，不改算子代码 | 全程（首次编译） | 必要的环境适配；[patch](../experiments/v057_build_cmake.patch) |
| **C1** | 模型图构建改动（新增开关） | `src/models/qwen4exp.cpp`（新增 `qsa_row_fa_env_enabled()` 读取 `LLAMA_Q4_QSA_ROW_FA`；改 `build_attn_qsa`） | `libllama.so`（host 侧） | 第 2 次 `s2` | 算子 FA 降 32%，但多约 50 次 HTP 调用，端到端持平 → 放弃 |
| **C2** | HTP DSP 内核改动 | `ggml/src/ggml-hexagon/htp/flash-attn-ops.c`（`hmx_flash_attn_ext` 多行子块压缩失败分支，约 L3870 起 +32 行） | `libggml-htp-v85.so`（DSP skel 库） | 第 2、3 次 `s2/s3` | FA 15.5→8.63 ms/步，严格 A/B 端到端不显著，32K 有 1 token 差异 → 不作主路线（留档） |
| **C3** | **host MoE 策略补丁（PR 级）** | `src/llama-moe-adaptive-prefetch.h`、`src/llama-moe-slot.cpp`、`tests/test-moe-adaptive-prefetch.cpp`（合计 +92/−17；源码净逻辑约 10 行） | `libllama.so` + `libllama-common.so`（md5 见下） | 第 5 次 `s5` | **正收益：32K +3.3%、4K +2.4%，输出完全一致**；主机单测通过；尚未提上游 PR |
| **C4** | HTP DSP 内核改动（C2 改进版） | `ggml/src/ggml-hexagon/htp/flash-attn-ops.c`（同一失败分支改为按半重试，`+45/−0` 行，无新增开关） | `libggml-htp-v81.so`（SM8850 用，md5 `01fae3ee…`）；也编过 v85 版（md5 不同） | 第 8 次 `s8` | 32K 慢簇消除、FA −3.32 ms/步，端到端 −1.70%/步、输出一致；但 16K/4K 输出分叉且 16K 变慢 → 保留为实验方向，不建议默认开 |
| **C5** | 模型图构建改动（启用并修复现有功能） | `src/models/qwen4exp.cpp`（`qsa_can_use_block_topk` 入口 + `run_block_topk` 的 `ggml_get_rows` 形状，合计 +28/−3，2 个 commit） | `libllama.so`（md5 `b55eef08…`） | 第 8 次 `s8` | 修通两个上游 bug 后更慢且非无损 → **否决**（但多 token 形状修复本身可独立回馈上游） |

> **C1/C2 的完整源码 patch** 合并在 [`results/followup_2026-12-23/code_changes.patch`](../results/followup_2026-12-23/code_changes.patch)（外加 CMake 裁剪）；**C3 patch** 在 [`adaptive-lookahead-saved-share.patch`](../results/lookahead_pr_2026-12-23/adaptive-lookahead-saved-share.patch)；**C4 patch** 在 [`fa-sparse-halve-retry.patch`](../results/fa_retry_2026-12-24/fa-sparse-halve-retry.patch)；**C5 patch**（含形状修复两个 commit）在 [`qsa-block-topk-1d-pos.patch`](../results/fa_retry_2026-12-24/qsa-block-topk-1d-pos.patch)。

### 3.2 逐项说清代码逻辑（含真实代码片段）

#### C1：图级按行拆 FA（第 2 次）——改 `src/models/qwen4exp.cpp`

- **原逻辑**：`build_attn_qsa` 一次调用 `build_attn_mha` 算整个 6 行 query 块（`q` 形状含 6 个 query token），HTP 稀疏压缩看到的是 6 行选中 KV 的并集。
- **改后逻辑**：当环境变量 `LLAMA_Q4_QSA_ROW_FA=1` 且 query 行数 `1 < n_tps ≤ 8`（**刻意限制 ≤8，因为行数更大的 prefill 会触发内核问题**）且 `top_k->ne[3]==1`（seq0 单序列）时，用 `ggml_view_3d`/`ggml_view_2d` 切出第 `t` 行的 `q_row` 和 `mask_row`，循环 `t=0..n_tps-1` 各调一次 `build_attn_mha`，再用 `ggml_concat` 沿 query 维拼回去。
- **结果与教训**：单行 mask 稀疏压缩容易成功，FA 算子本身从 15.47 降到 10.52 ms/步；但计算图多出约 5 次 FA 节点和大量 `VIEW`/`CONCAT` 节点（约多 50 次主机↔HTP 往返），抵消了算子收益 → 转向“不拆图、只改 DSP 内核”的 C2。

#### C2：HTP 内核逐行回退（第 2、3 次）——改 `flash-attn-ops.c`

- **触发位置**：`hmx_flash_attn_ext` 里主稀疏尝试 `fa_scan_compact_sparse_runs(...)` 返回 `n_chunks == 0`（压缩失败）之后、落入稠密路径之前。
- **核心做法**：在 `sub_rows_q > 1 && sub_rows_q <= 8` 时，按单行 `rr = 0..sub_rows_q-1` 逐行调 `fa_scan_compact_sparse_runs`（每行子块拿满 `4×Br/1` 的 chunk 配额）和 `fa_hmx_run_sparse_subblock` 直接写 `dst` 对应行；若所有行都成功则 `q_start += sub_rows_q; continue;`；任何一行仍失败则跳出落入原有稠密分支——**稠密分支会重算并覆盖这个子块的全部 `dst` 行**，所以前面已写好的几行即使被丢弃也不会产生错误结果。
- **验证细节（第 3 次严格 A/B）**：固定 `n_max=5`、关两个自适应、Q8_0 KV，旧/新 v85 `.so` 交错各 2 次：旧 `94.3/95.4 ms/步`（md5 `004f…`），新 `101.5/88.9 ms/步`（md5 `b56f…`）→ 均值没有稳定优势；补做 **2K 对照**（不触发稀疏路径）新旧输出 md5 完全一致，证明差异来自稀疏路径 fp16 归约顺序，而不是内存写坏。

#### C3：lookahead 预取判据修复（第 5 次，核心成果）——3 个文件

**① `src/llama-moe-adaptive-prefetch.h`（+40/−2，约 30 行是注释，核心逻辑改动如下）**：

```cpp
// 新增配置项（struct adaptive_lookahead_config）：
double zero_pf_saved_cap_pct = 3.0;  // pf_used / (pf_used + misses), %

// 计算新指标（替换分母，衡量“预取省掉了本来会发生的 miss 的比例”）：
const double pf_saved_pct = (sum_pf_use + sum_misses) > 0
    ? 100.0 * (double) sum_pf_use / (double) (sum_pf_use + sum_misses)
    : 0.0;

// 判据改动（diff 原文）：
 const bool pf_dispensable = (sum_pf_pub == 0) ||
-                            (pf_hit_pct < cfg_.zero_pf_hit_cap_pct) ||
-                            (pf_share_pct < cfg_.zero_pf_share_cap_pct);
+                            (pf_saved_pct < cfg_.zero_pf_saved_cap_pct &&
+                             (pf_hit_pct < cfg_.zero_pf_hit_cap_pct ||
+                              pf_share_pct < cfg_.zero_pf_share_cap_pct));
```

- **逻辑怎么读**：
  - 旧规则用 `||` 连接三个“可关预取”条件：只要 `pf_hit < 35%` **或** `pf_share < 1.5%` 任一成立就关。而 `pf_share = pf_used/unique` 在 K=4、每层约 29 个 unique 专家下天生 ~1%，所以**不管 `pf_hit` 多高（实测 35–56%）都会被关**。
  - 新规则改成：要么预取根本没发布（`sum_pf_pub == 0`），要么**“预取省的 miss 很少（<3%）”并且“命中率低或份额低”同时成立**才关。这样真正在干活的预取器不会被关。
  - 触发 step-down 的完整前提不变：仍需满足 `residency_ok && self_hit_pct >= zero_self_hit_pct(93.5%)`，所以内存常驻率和非预取自命中率门槛都没动。

**② `src/llama-moe-slot.cpp`（+2/−2）**：只改 1 条 `moe_log("adaptive-lookahead: depth %d -> %d …")` 格式串和参数，加打 `pf_saved=%.1f%%`，方便真机日志核对。

**③ `tests/test-moe-adaptive-prefetch.cpp`（+50/−13）**：
- 新增回归测试 `test_useful_prefetch_not_disabled_by_small_unique_share`（复刻真机实测形态：`unique=1200, misses=42, pub=40, used=14`，断言 12 步内保持 depth=4 不降档）；
- 旧测试里有 5 个夹具专门测“低 `pf_share` 时降到 depth=0”，现在它们语义变了，改成把预取器真正置闲（`pf_used=0` → `pf_saved=0`）再断言降档，保证老测试测的仍是“空闲预取器该关就关”；另有 1 处 Q2_K 夹具改为“预取仍活跃则停在 depth 4”。
- 单测验证：`g++` 在 x86_64 主机直接编译运行，输出 `ALL test-moe-adaptive-prefetch checks PASSED`；并对干净 `9e44f47` 源码树 `git apply` 补丁后重跑单测也通过。

**阈值是怎么定的（很好的实验细节，老师可能会问）**：第一版试过 `zero_pf_saved_cap_pct = 10%`，真机 4K 实测降档点的 `pf_saved` 约 **9.3–9.7%**（接近 10% 阈值波动），4K 仍会误关；降到 **3%** 后，4K/32K/16K 全程深度转换次数为 **0**（stock 每次请求 3–5 次 `4→0→4` 抖动），而“空闲预取器”的 `pf_saved` 为 0–5%，3% 对“确实在干活”和“真空闲”有区分度。中间两版结果也归档在 `results/lookahead_pr_2026-12-23/ab_final_v1_10pct.jsonl` 与 `ab_final_v2_3pct.jsonl`。

**真机换库清单（C3 A/B 时脚本做的事）**：
- 基线 stock：`libllama.so` md5 `ab877b11651bc76288542346f7ad9938`，`libllama-common.so` md5 `40b769d5bc4bc04f5e3a78555c341f2a`（放在手机 `pkg/lib_orig/`）；
- 补丁 pr：`libllama.so` md5 `893d66df5178b6e4fa3d298e5c141be8`，`libllama-common.so` md5 `cc2066b5d439d3c3a2aeaeea0cb54042`（放在 `pkg/lib_pr/`）；
- **为什么换 `libllama-common.so`**：MoE 自适应控制器实现编进了 host 库，重编 `llama` 目标时两个共享库被重链；A/B 两组同时复制这两个库并核对 md5，防止设备重启或缓存覆盖造成“一半新一半旧”。
- 启动参数两组完全一致：`CTX_SIZE=34048`（32K）或 `8192`（4K）或 `16896`（16K），`CTK=q8_0 CTV=q8_0`，`SPEC_DRAFT_N_MAX=5`，`EXTRA_ARGS=""`（链式，不开 DDTree），`EXTRA_ENV='LLAMA_Q4_QSA_ROW_FA=0 LLAMA_MOE_LOG_EVERY_STEP=1'`。**注意 lookahead 自适应开关本身两边都是默认开启**，区别只在 `.so` 里的判据代码。

#### C4：FA 稀疏对半重试（第 8 次）——改 `flash-attn-ops.c`（基于 C2 思路改进）

- **与 C2 的区别**：C2 失败后直接拆成 6 个单行（6 次调用、6 份 run 扫描）；C4 先拆一半（4 行 → `2+2` 行，2 行块有 8 个 chunk 配额），如果 2 行还失败再对半拆成单行。代码里是一个 `while (rr < sub_rows_q)` 循环：当前组大小 `g` 先试压缩，成功就执行稀疏子块并把 `rr += g` 继续下一组；失败则 `g = (g+1)/2` 减半，直到 `g==1` 仍失败就 `retry_ok=false` 落入稠密（稠密重算并覆盖整个子块所有行）。
- **为什么没有加环境变量开关**：直接在 `fa_scan_compact_sparse_runs` 失败后插入重试分支。因此 A/B 切换方式就是**替换手机上的 `libggml-htp-v81.so` 文件**（stock md5 `72faebe5…` vs 补丁 md5 `01fae3ee…`）并重启服务；host 侧 `libllama.so` 保持 stock（md5 `ab877b11…`）不动。同一工具链编出的干净 v81 md5 与设备原配 stock 完全一致（`72faebe5…`），可证明性能差异只来自这 45 行代码。

#### C5：QSA 块级 top-k 修复（第 8 次，验证后否决）——改 `src/models/qwen4exp.cpp` 两处

- **背景**：源码里上游已经写好 `run_block_topk`（在 8512 个 block 上直接选 `k_blk=ceil(width/r)+1=514` 个块，再展开成精确 2051 个 cell，注释声称 “4x smaller … 100% lossless”），但两个原因让它跑不了：
- **改动 1（入口 `qsa_can_use_block_topk`）**：把 `if (n_blocks < k_blk || ubatch.is_pos_2d())` 改为 `if (n_blocks < k_blk || !qsa_ubatch_pos_is_1d(ubatch))`。`is_pos_2d()` 实现只是 `return n_pos >= 3;`，Qwen4 IMROPE 的 `n_pos=4`，所以纯文本也永远返回 true。`qsa_ubatch_pos_is_1d` 逐 token 比较 `ubatch.pos[j*n_tokens+i]` 与 `ubatch.pos[i]` 是否全等（纯文本全等 → 1D；图像 embedding 带不同 y/x 坐标 → 非 1D，退回 token 级），并加了 `ubatch.pos == nullptr` 的防御判断。
- **改动 2（`run_block_topk` 第三步 gather 形状崩溃）**：上游代码写 `ggml_get_rows(blk_cells_2d [r, n_blocks], top_blk_sorted [k_blk, s_len])`。ggml 的 `ggml_get_rows` 断言要求 `a->ne[2] == b->ne[1]`，这里 `a->ne[2]=1`、`b->ne[1]=s_len`——**只有 `s_len==1`（单 token decode）才成立**；一旦 `s_len>1`（投机验证 6 行，或预填充 ubatch），直接触发 `GGML_ASSERT(a->ne[2] == b->ne[1])` 崩溃。这就是当天另一会话留下的 `sm8850_prof_32k_btk_r0` 在预填 3072 token 处崩溃的同一原因。我们的修法是先把块 ID 张量压平成 1 维再 gather：
  ```cpp
  ggml_tensor * blk_cells_2d = ggml_reshape_2d(ctx0, inp->blk_cells, r, n_blocks);
  ggml_tensor * top_blk_flat = ggml_reshape_1d(ctx0, top_blk_sorted, k_blk * s_len);
  ggml_tensor * cand_cells   = ggml_get_rows(ctx0, blk_cells_2d, top_blk_flat);
  cand_cells = ggml_reshape_3d(ctx0, cand_cells, 1, k_blk * r, s_len);
  ```
  压平后 `b->ne[1]=1`，满足 `ne[2]=1` 的断言；`ggml` 内存连续、query 索引是最慢维，所以 `[r, k_blk*s_len]` 的元素顺序恰好等于原想要的 `[r, k_blk, s_len]`，reshape 回 `[1, k_blk*r, s_len]` 后布局不变（`set_input` 里 `pick_idx` 和 bias 本来就按 `n_tps` 填，也兼容多 token）。修完后 32K 预填充+decode 全程不再崩溃，**这个多 token 形状 bug 的修复本身即使功能否决也是成立的**。
- **跑通后的实测结论**：按正式请求 `predicted_ms ÷ 验证步数` 计，4K 每步 **84.99 → 116.86 ms**（慢 31.87 ms，+37.5%），32K 每步 **103.41 → 143.28 ms**（慢 39.87 ms，+38.5%；若看服务端日志末 30 步间隔中位数，两组对应数字分别是 82.9→116.1 与 103.1→150.4 ms，两种窗口口径结论完全一致）。`TOP_K+CONT` 虽然不见了，但多了 `ARGSORT`、1-D gather、块 ID 排序和 `pick_idx` 等一串节点，在 HTP 上反而更慢；更关键的是**关掉投机（`SPEC_OFF=1`）单 token decode 时输出也与 stock 不同**：stock 输出以 “The answer is: CAL-0001=92…” 开头（md5 `859b077d`，576 字符），块级 top-k 输出以 “The calibration constant CAL-0001…” 开头（md5 `0324dbb3`，622 字符）（原始文本已归档在 `results/fa_retry_2026-12-24/block_topk/`）——块级打分取块 ≠ token 级打分取 top-k，两者选出的 cell 集合并不相同，注释里的“100% lossless”在真实模型上不成立。因此判定**否决当前实现**。

---

<a id="matrix"></a>
## 4. 全部实验“场景 × 开关 × 代码”对照矩阵

下面这张表把 8 次记录里做过的**每一个对比实验**列全。看任何一行都能回答：在什么场景下、对照组和实验组各开了/关了什么、有没有换代码/库、结果如何。

### 4.1 瓶颈评估与稀疏 FA 路线（s1–s3、s6–s8）

| 实验 | 场景（设备 · CTX/KV） | 对照组开关/库 | 实验组开关/库 | 代码/换库 | 结果与判定 |
|---|---|---|---|---|---|
| 六档基线（s1） | SM8975；1K–32K；1K–8K F16 KV、16K/32K Q8_0 KV；`req2_*_128.json` | 不需要对照（基线本身） | `n_max=5` 链式，默认 io-adaptive 开，`-fa on`，贪心 | 无改代码（stock v0.5.7） | Prefill 783→521 tok/s，Decode 30.6→24.4 tok/s，ms/步 74.7→109.5（稳态 ~89） |
| QSA 块稀疏 KV 收益测算（s1 纸面+算子拆解） | 基于 s1 trace 拟合 | 现状：选 2048 但扫描全 KV | 设想：FA 只读选中的 2048 cell（21.2 MiB/步） | 未写代码（测算模型） | 估算 32K 每步省 ~12 ms（+16%），64K/128K 外推 +41%/+92% → 选它作为深入方向 |
| KV Cache 卸载到 UFS（s1 纸面评估） | 32K KV 仅 394.5 MiB（RAM 2.5%） | KV 驻留内存 | 设想：KV 放 UFS 按需读 | 未写代码 | 每步至少多读 21.2 MiB，UFS 3–4 GB/s 需 +5–7 ms/步 → **不划算，容量不是瓶颈** |
| 调低 QSA top-k 预算（2048→1024）评估（s1） | 同上 | top-k=2048 | top-k=1024 | 未改（评估） | 不改内核时 FA 仍扫全长，单独降预算几乎不省 FA 时间，还有检索质量风险 → 仅作二阶旋钮 |
| 图级按行拆 FA（s2） | SM8975；32K（`CTX=34048`）；Q8_0 KV | `LLAMA_Q4_QSA_ROW_FA=0`（stock 图） | **`LLAMA_Q4_QSA_ROW_FA=1`** | C1：改 `qwen4exp.cpp`，换 `libllama.so` | FA 15.47→10.52 ms/步（−32%），DSP 68.3→63.3 ms，端到端 95.3/112.5 → 98.4/106.8 ms/步（持平、噪声大） |
| 内核逐行回退初测（s2） | SM8975；32K；高负载 load≈48 | stock v85 skel | 新内核自动逐行重试（无 env 开关） | C2：改 `flash-attn-ops.c`，换 `libggml-htp-v85.so` | FA 15.47→8.63 ms/步（−44%），DSP 68.3→61.4 ms；端到端初测 91.3/90.8 但 md5 不稳、负载高 → 待严格 A/B |
| 稀疏 FA 严格 A/B（s3） | SM8975；32K；Q8_0 KV；`n_max=5` | 旧 v85 `.so`；`LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0` | 新 v85 `.so`；同两个自适应 `=0` | 只换 `libggml-htp-v85.so`，host 库不变；交错各 2 次 | 旧 94.3/95.4、新 101.5/88.9 ms/步；md5 不同（`004f…` vs `b56f…`，差 1 token）。2K 不触发稀疏时新旧 md5 一致 → **稀疏 FA 端到端无稳定收益** |
| 链式 `n_max` 扫描（s3） | SM8975；4K（`CTX=8192`）；Q8_0 KV；`LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0` | `SPEC_DRAFT_N_MAX=3` | `SPEC_DRAFT_N_MAX=4 / 5 / 6 / 8`（不传 `--spec-ddtree`） | 无改代码，只改启动 env | 每步 tokens 2.29/2.29/2.25/2.17/2.29；`n_max≤5`（≤6 行验证）步耗 75–86 ms，`n_max≥6` 步耗飙到 **154–197 ms** → 6 行是快路径上限 |
| DDTree 主实验（s3，成果①） | SM8975；32K（`CTX=34048`）/16K（`16896`）/4K（`8192`）；Q8_0 KV | `n_max=5` 链式；`LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0` | `EXTRA_ARGS="--spec-ddtree"` + `SPEC_DRAFT_N_MAX=8`；两个自适应 `=0` | **无代码改动**，只改启动参数与 env；同库；交错 3 轮（32K） | 32K 每步 tokens 2.67→4.00，Decode **29.7→41.0 tok/s（+38%）**；另测保留默认 io-adaptive 时 28.7→40.8（+42%）；16K 持平，4K 小幅提升；32K 输出不同（策略变化） |
| 接受率自适应宽度（s3） | SM8975；4K/32K；Q8_0 KV | 基线（`LLAMA_SPEC_ADAPTIVE` 默认 false） | **`LLAMA_SPEC_ADAPTIVE=1`**（可叠加 DDTree） | 无代码改动，只改 env | 4K 26.9→30.6 tok/s（+13.7%）；32K 28.6→29.6（+3.4%）；与 DDTree 叠加（`DDTree n8 + adaptive=1`）反而比纯 DDTree 低（32K 39.9 vs 41.0，4K 29.7 vs 30.6 中位附近）→ 被 DDTree 盖过 |
| 六档同构建精细 trace（s6） | SM8975；六档 `CTX=2048/4096/8192/8704/16896/34048`；全档 Q8_0 KV；`LLAMA_Q4_QSA_ROW_FA=0` | 不带 profile 的 fresh 请求（每档 2 次）+ 1K/32K 交替复测 | 开 `GGML_HEXAGON_PROFILE=1` 抓 trace（同参数 warmup+1 次） | stock 库（md5 `ab877b11…`），无改代码 | 分离目标 10 层 FA 与草稿 FA 后：DSP 51.37→67.27（+15.90 ms），目标 FA +12.32 ms（77%）、QSA ~+3.9 ms；FA 回退率 8K 7.4%、16K 20.7%、32K 52.1% |

### 4.2 MoE 读盘与 lookahead 预取路线（s4–s5）

| 实验 | 场景（设备 · CTX/KV） | 对照组开关/库 | 实验组开关/库 | 代码/换库 | 结果与判定 |
|---|---|---|---|---|---|
| 逐步 MoE 日志拆解（s4） | SM8975；4K/16K/32K；Q8_0 KV | 基线运行本身 | 开 `LLAMA_MOE_LOG_EVERY_STEP=1` 解析日志字段 | 无改代码 | 32K 每步约 41 miss，`pmgmt` 21–23 ms ≈ `install` ≈ `pread_wall`，`pread_sum` 是其 4–5 倍（8 线程实际并发 4–5） |
| 窗口与槽位扩容（s4） | 32K，同上 | `DECODE_WINDOW=236`、`CHUNK_SLOTS=60` | **`DECODE_WINDOW=252`、`CHUNK_SLOTS=64`** | 无代码，只改 env | miss 45.8→39.5，但 `pmgmt` 不降，端到端 110.0→110.8 ms/步（持平）→ 放弃 |
| decode 读写重叠（s4） | 32K，同上（W=236 下 auto 不启用，92% 常驻） | auto（不启用 split-overlap） | **`LLAMA_MOE_DECODE_SPLIT_OVERLAP=1`** 强制开 | 无代码，只改 env | 略慢且输出变化 → 放弃 |
| IO 参数 A/B（s4） | 32K，同上 | 基线 IO 参数 | `IO_THREADS`、`IO_ZEROCOPY_DIRECT=0`、`O_DIRECT=0`、`IO_CHUNK_STEAL=2` 分别调整 | 无代码，只改 env | 均无稳定收益 → 问题不在底层 IO 参数，而在预读策略 |
| **lookahead 自适应总开关对照**（s4，补丁前的启发实验） | SM8975；4K/16K/32K；Q8_0 KV；交错 2–3 轮 | 默认自适应开（`LLAMA_MOE_LOOKAHEAD_ADAPTIVE` 默认开） | **`LLAMA_MOE_LOOKAHEAD_ADAPTIVE=0`**（强制深度恒 4） | 无代码，只改 env | 32K 92.2→88.4 ms/步（**+4.4%**），4K 最高 **+17%**（91.9→78.5 ms），16K 在噪声内；`miss` 41→31、`pmgmt` 22.8→16.9 ms → 确认预取控制器是元凶 |
| lookahead 深度加到 8（s4） | 32K | 深度 K=4 | `PREFETCH_DEPTH=8` + `W=232` | 无代码，只改 env | 无额外增益 → 不是预读不够深，而是预读被误关 |
| lookahead 判据补丁 v1：阈值 10%（s5） | SM8975（新会话 `sa1146107`）；4K/32K | stock host 库 | 换 `pf_saved` 判据但阈值 `10%` 的库 | C3 中间版，换 `libllama.so`（+common） | 4K 触发点 `pf_saved≈9.3–9.7%`，仍会降档 → 阈值偏高 |
| **lookahead 判据补丁 v2：阈值 3%（s5，成果②）** | SM8975（`sa1146107`）；32K（`CTX=34048`）、4K（`8192`）各 3 轮，16K（`16896`）2 轮；Q8_0 KV；`n_max=5` 链式 | stock `libllama.so`（`ab877b11…`）+ `libllama-common.so`（`40b769d5…`） | 补丁 `libllama.so`（`893d66df…`）+ `libllama-common.so`（`cc2066b5…`）；两组 lookahead 自适应都开着 | **C3 源码补丁**，换两个 host `.so` 并核对 md5 | 32K **81.94→79.32 ms/步（+3.3%）**、4K **71.89→70.16 ms/步（+2.4%）**，3/3 配对全胜；md5、接受率、tokens/步全同；深度转换 0 次；16K 因输出分叉（md5 不同、接受率不同）仅参考。主机单测 PASS |

### 4.3 离线复盘方向的真机验证（s7 → s8）

| 实验 | 场景（设备 · CTX/KV） | 对照组开关/库 | 实验组开关/库 | 代码/换库 | 结果与判定 |
|---|---|---|---|---|---|
| FA 对半重试 A/B（s8） | **SM8850 / v81**；32K（`34048`）5 轮、16K（`16896`）3 轮、4K（`8192`）2 轮；Q8_0 KV；`n_max=5` | stock v81 skel（`72faebe5…`）+ stock `libllama.so`；lookahead 等参数同基线（`LLAMA_Q4_QSA_ROW_FA` 未开） | 补丁 v81 skel（`01fae3ee…`）+ 同一个 stock `libllama.so`；其余 env 完全相同 | **C4 只换 `libggml-htp-v81.so`**，md5 强校验 | 32K profile 慢簇 81.8%→0%、FA 12.22→8.90 ms/步；32K 端到端 **103.43→101.67 ms/步（−1.70%）**、输出 md5 5/5 同，但整请求 `wall_s` 89.15→96.28 s（因预填热暂停均值 24.82→31.83 s 且固定先 stock 后 fa 顺序）；16K 输出分叉、每步 92.02→111.03 ms；4K 输出分叉、每步 93.26→91.61 ms（噪声内）、总预测耗时更慢 |
| FA profile 统计（s8） | 同上（`GGML_HEXAGON_PROFILE=1`） | stock v81 | 补丁 v81 | 同上 | 32K 采样 60/58 个 decode-verify 图（600/580 次 256 维 FA 调用）；16K 只覆盖部分步数（1050/1140 次调用），全部在 0.38–0.86 ms 区间（5.43 vs 5.42 ms/步）→ 详见表注对覆盖范围的说明 |
| 块级 top-k 启用 + 修形状（s8） | **SM8850 / v81**；4K/32K；Q8_0 KV；`n_max=5` | stock `libllama.so`（`ab877b11…`）+ stock v81 | 补丁 `libllama.so`（`b55eef08…`），`LLAMA_QSA_BLOCK_TOPK` 默认 true（未额外设） | **C5 换 `libllama.so`**，HTP 库不动 | 先发现不修形状必崩（`ggml_get_rows` 断言）；修通后全请求 4K 84.99→116.86（+37.5%）、32K 103.41→143.28 ms/步（+38.5%）；末 30 步间隔中位口径为 82.9→116.1、103.1→150.4 |
| 块级 top-k 无损性检验（s8） | SM8850；4K（`8192`）；**关投机 `SPEC_OFF=1`（单 token decode，排除多行路径）** | stock `libllama.so`，单 token decode | 补丁 `libllama.so`，单 token decode | 换 host 库 + `SPEC_OFF=1` | 两边输出文本仍不同（stock `The answer is…` md5 `859b077d` vs 补丁 `The calibration constant…` md5 `0324dbb3`）且补丁 4K 预填慢约 15% → **块级 top-k 非无损，否决** |

---

<a id="figs"></a>
## 5. 逐图速查：每张图怎么指、怎么讲

网站上的图都嵌在各页面正文里并附有图注。这里是汇总版，方便你备课时一次看完。

| 图 | 所在页面 | 横纵轴与各颜色/子图是什么 | 一句话指图话术 | 别踩的坑 |
|---|---|---|---|---|
| **fig1** `fig1_baseline.png` | 首页、`s1`、报告 §2 | 左子图：横轴 1K–32K 六档；蓝实线圆点（左轴）= Prefill tok/s，紫方块虚线（右轴）= TTFT 秒（只测了 1K/2K/4K）。右子图：绿实线（左轴）= Decode tok/s，红三角虚线（右轴）= 每 verify 步 ms | “左边 Prefill 过了 4K 明显下滑，右边 Decode 的 tok/s 下降是因为红色虚线的每步耗时在往上抬。” | 1K–8K 是 F16 KV、16K/32K 是 Q8_0 KV；32K 的 Prefill 含 26 s 热暂停 |
| **fig2** `fig2_step_breakdown.png` | `s1`、报告 §3 | 堆叠柱状图，5 档（约 1K/2K/4K/16K/32K）每步 HTP DSP 算子耗时：灰蓝 MoE、浅蓝 Dense/HC/Norm、绿 GDN、橙 FA、红 QSA、紫 KV Hadamard；柱顶数字是 DSP 合计 ms/步（49.5 / 44.9 / 48.6 / 56.1 / 67.1） | “从下往上看，下面灰色、浅蓝、绿色的底座高度几乎不变；只有橙色 FA 和红色 QSA 这两层在 16K/32K 迅速变厚。” | 这是 **32-token profile 请求**（trace 步数 10–20 张图/档）的均值，且橙色桶包含部分草稿 FA 调用，与 s6 纯目标 10 层 FA 口径不同 |
| **fig3** `fig3_attention_scaling.png` | `s1`、报告 §3 | 横轴是 **FA 实际扫描的 KV 长度**（padded cells：1024/2048/4352/15872/33792），不是 prompt token 数本身；纵轴 ms/步。红线圆点 = FA，橙方 = QSA indexer/top-k/mask 合计 | “横轴越往右 KV 越长，FA 这条线斜率越来越陡，32K 处一下跳到 15.45 ms/步，而 QSA 选择本身只涨到 4.4 ms。” | 数据来自第 1 次 v1 提示的 trace（976/2024/4124/15834/33727 tokens），与 s6 用 v2 提示的 5.67/13.60 ms 属不同采集批次 |
| **fig4** `fig4_acceptance_vs_step.png` | `s1`、报告 §3 | 绿圆（左轴）实测 Decode tok/s；蓝菱（左轴）`1+5*p_acc` 理论近似 tokens/步；红三角虚线（右轴）实测每步 ms | “蓝线（每步产出）一直很平，基本在 2.2–2.7 token；Decode 变慢几乎全由红色步耗上升造成，不是草稿模型突然变笨。” | 蓝线是 `1+n_max*p_acc` 近似，链式实际每步产出还受前缀截断影响 |
| **fig5** `fig5_ddtree.png` | `s3`、`outcomes.html` | 左子图：Decode tok/s 对比（灰柱 chain n5 vs 蓝柱 DDTree n8，柱上标相对提升：32K +38%、16K +2%、4K +12%，**图中用的是中位数**）；右子图：每步输出 token 数（32K 2.67→4.00 标 +50%，4K 2.25→2.78 标 +24%） | “右图说明 DDTree 每步多吃进了多少草稿（2.67→4.00，+50%）；左图是最后换成用户能感知的速度，虽然每步变贵了一点，但 32K 净赚 38%。” | 表里 4K 写 +4~21% 是逐次区间、图上 +12% 是中位数之比（30.2/26.9）；16K 只有 2%（表中均值 22.4→22.8 约 +2%）且接受率没变，说“基本持平”最稳 |
| **fig6** `fig6_lookahead.png` | `s5`、`outcomes.html` | 三个面板（数据取每请求末尾 48 步 MoE 日志）：左 = 32K 和 4K 的每轮配对 ms/步（灰点 stock、蓝点补丁，两点间连线，横杠为均值）；中 = 每步专家 miss 次数；右 = 槽位安装等待 `pmgmt` ms | “左图每一根灰点都比蓝点高，说明 3 对配对全部更快；为什么快？看中图和右图——专家 miss 从 27 降到 17，等待安装时间从 11 ms 降到 7 ms，预取真正干起活来了。” | 图上 4K 标 +2.5%、正文写 +2.4% 是四舍五入（ms/步 −2.41%，tok/s +2.44%）；图中标题“last 48 steps”表示只统计 decode 末段稳态窗口 |
| **fig7** `fig7_context_scaling.png` | `s6`、`context-scaling`、`directions` | 左子图：相对 1K 的 DSP 增量堆叠（深蓝 = FA 稀疏份额，浅蓝斜纹 = FA 稠密回退带来的额外开销，橙 = QSA `TOP_K+CONT`，绿 = QSA 其余打分/mask 开销；柱顶 +0.0/+0.8/+3.5/+5.1/+7.0/+15.9 ms）。右子图：单次目标 FA 层调用（6 行）的耗时曲线：蓝圆稀疏路径、红方稠密回退、紫三角实测平均，红字标回退率 | “左图斜纹部分（回退惩罚）在 32K 占了 FA 增量大头；右图解释了原因——蓝色稀疏路径涨得很慢（0.13→0.49 ms），但红色稠密回退到 32K 要 2.16 ms，超过一半的调用掉进了红色那条线。” | 稀疏/回退分类来自耗时聚类分布，不是内核打印的标志位；统计含所有 decode 图（每档去掉前 2 张预热图） |
| **fig8** `fig8_directions.png` | `s7`、`directions` | (a) 每步 10 个 FA 层里回退稠密的层数曲线（红 32K 前 36 步 6–9 层，蓝 16K 较低且后段回落）；(b) 32K 每步预算横条：`now 79.5 ms` vs `no FA fallback` 估算 `70.8 ms`（浅蓝斜纹段 8.7 ms 为可省上限，黄点段 Host/sync ~12.2 ms）；(c) 32K 预填充 5 次请求总时长堆叠：蓝 = 纯计算（48–50 s），红斜纹 = thermal-guard 降温暂停（0–28 s），柱顶 50/69/69/74/76 s | “左图和中图说明 32K 的 FA 回退集中在请求前中段、修掉最多省 8.7 ms；右图提醒我们，32K 首字延迟里那一大块红色根本不是算力慢，而是手机热保护在睡觉。” | (b) 的 70.8 ms 是**离线投影上限**（基于 SM8975 79.5 ms 较快步耗），不是真机实测；到 s8 真机验证时收益远小于这个上限，要向老师把“预测上限”和“实测”区分讲 |
| **fig9（新增）** `fig9_fa_sm8850.png` | `s8`、`fa-retry-2026-12-24.html`（新增） | (a) SM8850 32K 目标 FA 单次调用耗时直方图（灰 stock，蓝补丁，红虚线 1.2 ms 慢簇分界）；(b) 32K 5 轮配对 ms/步散点连线（灰 stock、蓝补丁）；(c) 16K 3 轮配对 ms/步（灰 stock、红补丁） | “左图看补丁确实把 1.2 ms 右边的灰色慢簇全部搬到了中间蓝色簇；但中图只每步小赢 1.8 ms，右图 16K 反而每步慢 19 ms——原因是浮点顺序变化让生成的文字变了。” | (a) 是耗时分布（0 个调用 >1.2 ms），严格说“慢簇占比降到 0%”比“直接观测到内核零回退”更严谨（未插桩打印分支计数） |

---

<a id="faq"></a>
## 6. 老师高频追问与标准答案（FAQ）

**Q1：网站上 32K 的“每步 ms”有 109.5、89.7、81.94、79.5、103.43 好几个数，到底哪个是真的？**
> 都是在各自测量窗口里真实测到的，差别来自**设备/会话状态、KV 精度和投机自适应开关**：
> - **109.5 ms/步**（首页/s1 表）：第 1 次 `baseline_v2` 在 `sa1142216` 上测的 3 次请求中位数，当时 QDC 机架负载和温度高；同一批日志的稳态窗口约 89 ms/步（报告 §0 写作“稳态约 89”）。
> - **89.7 ms/步**（s3 DDTree 表的链式对照）：`sa1145106` 会话，Q8_0 KV，显式关了 `LLAMA_SPEC_ADAPTIVE=0` 和 `LLAMA_SPEC_IO_ADAPTIVE=0`。
> - **93.0 ms/步**（s3“默认配置”链式对照）：同会话，只保留默认 io-adaptive（`LLAMA_SPEC_IO_ADAPTIVE=1`、`LLAMA_SPEC_ADAPTIVE` 未设）。
> - **81.94 / 79.32 ms/步**（s5 lookahead A/B）：换了新的 QDC 会话 `sa1146107`（设备重开、模型重下，热/负载状态更好），Q8_0 KV、`n_max=5`、链式。3 轮配对本身极稳（81.47/82.01/82.34 vs 79.12/79.21/79.62）。
> - **79.5 ms/步**（s6 fresh 较快一次）：`sa1146107` 后段同配置 32K 复测为 79.5/82.3 ms/步，稳态约 80 ms，与 s5 的 81.9 ms 很接近。
> - **103.43 ms/步**（s8）：**另一台 SoC SM8850（HTP v81）** 上测的，这台机器上该提示的输出轨迹不同（DFlash2 接受率高达 62.7%，每步 4.0 token），且快/慢簇分布也不同。
> **一句话总结给老师**：“QDC 云手机不同会话的热和负载状态差异很大，所以我们所有优化结论**只认同会话、同配置、库文件 md5 锁死的交错 A/B 相对差**，从不跨会话直接减绝对值。”

**Q2：FA 的数字为什么也有 15.45、13.60、12.22 三种？**
> 三者口径不同：
> - **15.45 ms/步**（s1 `profile_breakdown.csv`，fig2 橙色桶）：第 1 次用 v1 提示、32-token profile 抓的 `FullAttn_FA` 聚合桶，`FA_op_count_per_step≈13.31`，**包含草稿模型的部分 FA 调用**，没单独剔除；
> - **13.60 ms/步**（s6 `scaling_buckets.csv`）：第 6 次用 v2 提示，**只统计目标模型 10 个 head_dim=256 的全注意力层**（l3/l7/…/l39），把 DFlash2 草稿模型（5 层 128 维 FA 加其他层，共 4.52 ms/步）单独放一桶，避免草稿干扰；
> - **12.22 ms/步**（s8 profile）：在 **SM8850（v81）** 上按同样“目标 10 层 256 维 FA”口径测的 stock 均值；这台机器单次慢簇均值 1.36 ms（SM8975 是 2.16 ms），所以 base 值不同。

**Q3：DDTree 输出文本和链式不一样，还能算优化成果吗？**
> 要分开两层说：从**系统与解码策略层面**它是有效成果——每一步仍在做完整、精确的目标模型验证（6–8 行 verify），数学上没有近似掉验证环节，只是每步探索了一棵候选树而不是一条链，因此接受率从 34.6% 提到 62.3%。从**逐 token 可复现性层面**它不是无损变换——换了分支就换了文本（526→551 字），而且不是每个上下文都赚（16K 这条提示上 2.03→2.00 token/步持平）。所以汇报口径是“**性能 +38% 可复现、解码策略改变、上线前需质量评测**”，不说它“无损”。

**Q4：lookahead 补丁为什么不直接把 `LLAMA_MOE_LOOKAHEAD_ADAPTIVE=0`（或 `depth=4` 写死）推荐上线，而要写那 10 行代码？**
> 第 4 次我们确实测过“一键关自适应”（32K +4.4%、4K 最高 +17%，收益更大），但那是粗暴地放弃整个自适应控制器：在内存紧张、窗口驻留率很低（W<192 等形状）或真不需要预读的场景，原有控制器关掉预读是为了省 IO 带宽和同步开销。我们的 C3 补丁只修判据里分母错了的那一项，保留其它所有保守保护逻辑（比如 `pub==0` 直接关、`self_hit≥93.5%` 前提、低驻留给的保守路径），因此是**可以提交上游 PR 的最小、安全的修复**，代价是 4K 平均收益只有 +2.4% 而不是最高 +17%。这点在汇报时主动讲，老师会觉得你理解工程权衡。

**Q5：lookahead 补丁里 `predicted_ms` 和 `ms/步` 哪个是 +3.3%？**
> 32K 两边都生成了 128 token，接受 token 数也相同（接受率 0.351），所以步数都是 **48 步**。`predicted_ms` 均值相应下降约 2.62 ms/步 × 48 ≈ 126 ms，`ms/步` 从 81.94 降到 79.32（−3.20%），Decode `predicted_per_second` 均值从 32.55 升到 33.62（+3.30%）。C3 的 commit message 里 4K 写的 `72.24 → 70.05` 是第 2 对配对数值，页面表格写的是 3 轮总均值 `71.89 → 70.16`——两者在 `ab_final_4k.jsonl` 里都能查到。

**Q6：你说 FA“稠密回退率”是 52.1% 或 81.8%，是直接读内核标志位统计的吗？**
> 不是，是通过 `GGML_HEXAGON_PROFILE` 记录的**每次 `FLASH_ATTN_EXT` 算子耗时分布**做双峰划分统计的（s7 按慢簇聚类，s8 用 1.2 ms 作快慢簇分界阈值），代码里没有额外插桩打印分支计数器。证据链是两条互相印证：① 1/4/6 行 query 图的耗时对比（4 行稠密约 1.92–1.95 ms、2 行稀疏约 0.2 ms，6 行回退约 2.16 ms ≈ 两者之和）与 `Br=4` 拆 `4+2` 的结构完全吻合；② 同一提示同一贪心输出下回退序列逐次完全一致（前 36 步回退多、末段少），确定性极强而非随机噪声。汇报时说“**按耗时分布识别的稠密回退慢簇占比**”最严谨。

**Q7：s6（SM8975）说 16K 有 20.7% 回退，s8（SM8850）又说 16K 全部 <0.86 ms、FA 5.43 ms/步，矛盾吗？**
> 不矛盾，是**两台不同 SoC、不同 HTP skel（v85 vs v81）和不同慢簇分布**。在 SM8850 的 16K profile 里，单次 256 维 FA 调用分布在 0.38–0.86 ms 之间（均值 0.543 ms），没有 SM8975 那种 1.02 ms 的慢簇（s8 用 1.2 ms 阈值看自然算 0% 慢簇）。但注意：0.6 ms 或 0.8 ms 的簇里也可能混有“2 行子块压缩失败后的快速稠密计算”（16K 扫 16128 格对少量行本身不贵），耗时阈值没法把它和稀疏快路径分开；而且 s8 的 16K profile 只记录到 105/114 个 6 行 decode 图（每个请求 46–63 张图，少于完整的 58–69 个 verify 步），不是每一步都在 trace 里。所以 s8 16K 出现了重试分支改计算路径、进而改变输出 md5 的现象。

**Q8：FA 对半重试在 32K 明明省了 3.3 ms/步的 FA 时间，为什么端到端每步只省 1.76 ms，整请求反而慢 7 秒？**
> 三个叠加原因：
> 1. **拆块本身有额外开销**：原来 4 行块失败花 1.36 ms 做稠密（SM8850 的稠密比 SM8975 快不少），补丁要先花一次失败扫描的时间，再拆成 2+2（或更碎的单行）多次跑稀疏子块和写 `dst`，每多一次子块调用就多一份 HMX/队列开销。因此 FA 12.22→8.90 ms 省的 3.32 ms 里，只有约 1.8 ms 变成了端到端净收益。
> 2. **步数变少的统计放大与缩小**：32K 下 stock 5 轮都是 32 步（accepted 96），补丁 5 轮都是 31 步（accepted 97，多蒙对 1 个草稿 token）。少 1 步让 `predicted_ms` 少算约 103 ms，而剩余 31 步每步省 1.76 ms 只省约 55 ms——两者相加才是 `predicted_ms` 少的 158 ms。所以每步 −1.7% 是真实小收益，`predicted_ms` −4.8% 里有一半是碰巧多接受了一个草稿 token。
> 3. **整请求被预填热暂停主导**：我们测的是“32K 预填充 + 128 decode”的完整请求，预填花了约 85–92 s，其中 thermal-guard 降温暂停 stock 平均 **24.82 s**、fa **31.83 s**（多停 7.01 s）。预填暂停多了 7 s，decode 只省 0.16 s，整请求 `wall_s` 自然从 89.15 变 96.28 s。而且我们的脚本固定每轮**先跑 stock、后跑 fa**，跑到 fa 时手机更热，不能把这 7 s 归因于补丁本身增加功耗——只能说明**在 32K 这种 80 秒级预填场景下，decode 优化 1.7% 根本左右不了用户等待时间**。

**Q9：16K 的 FA 都没变慢（5.43 vs 5.42 ms），为什么 16K 每步会慢 19 ms？**
> 直接原因在 MoE 专家 IO 而不是注意力：16K fa 版逐步日志里 `pmgmt`（槽位安装等待）中位数从约 13 ms 涨到约 37 ms（p90 从 17 涨到 72 ms），等效专家 IO 吞吐从约 2.2 GB/s 掉到约 0.45 GB/s。而它生成的文本与 stock 不同（stock 三轮固定 `a7527f34` 564 字；fa 一轮 642 字 `9cfc7d15`、两轮 617 字 `aeffdcd3`），不同文本激活的 MoE 专家集合与访问局部性不同，冷专家 miss 的读盘模式变差，同时验证步数也从 58 步变成 69 步（接受率下降）。至于**为什么 16K 会文本分叉**：补丁改变了部分子块走稀疏的路径和浮点累加顺序，在贪心 top-1 接近打平时触发了翻转（且 16K 3 次里第 1 次与后 2 次文本也不同，说明分叉后处于数值敏感区）。这条因果链中“IO 变差伴随文本分叉出现”是实测事实，“文本分叉由 FA 浮点顺序触发”是最合理推断，我们没有逐层 dump logits 做严格单步定位——汇报时照这个分寸讲就很严谨。

**Q10：块级 top-k 注释明明写着 “100% lossless”，为什么你们测出来输出不一样？**
> 两个原因都可能存在，但第二个是决定性的：
> 1. 上游注释说的“无损”有严格前提（代码注释自己列了：所有 cell 属于 seq0、attn/idx 位置唯一且已同步、`b_min` 前有至少 `k_blk` 个完整块、每个 query 的尾块无空洞），而且 Qwen4 线上**从来没真正跑过这条分支**（被 `is_pos_2d` 挡住），等于一段未经真机验证的死代码；
> 2. 块级 top-k 先按块打分选出 514 个块，再在这 `514×r` 个候选 cell 里挑 2051 个；token 级 top-k 是在全部 34048 个 cell 里直接挑前 2051 个。只要一个块里有少数高分 cell、块均分被拉低，块级路径就可能整个块没选进来，导致**选中的 cell 集合本身就和 token 级 top-k 不一样**（即便满分数学下也不是同一个集合，除非候选块完全覆盖 token top-k）。所以它在 `SPEC_OFF=1` 单 token decode 下也会选出不同 mask、生成不同文本，从机制上就不是无损近似。

**Q11：为什么 32K 首字延迟这么慢？是模型算力不行吗？**
> 纯计算其实没那么慢：32K（33727 token）纯预填充计算只要约 **48–50 秒**，折合 **673–705 tok/s**（相比 4K 的约 846–900 tok/s 慢约 20–24%，主要来自 FA 和 QSA 随位置变长）。QDC 机架上的手机长期处于 `AThermal = SEVERE(3)` 状态，Android 默认开启的 `thermal-guard` 会在 prompt ≥8192 时每隔约 2048 token 强制睡眠 2–6 s，单次 32K 预填累计睡 **0–28 s**（中位约 20–26 s），把表面 Prefill 速度从 ~690 tok/s 拉低到 521 tok/s。我们没有为了跑好看数字去关热保护，而是把暂停时长单独列出来报告。

**Q12：这些代码合进上游了吗？现在能交付什么？**
> - **DDTree**：无需合入代码，MobiInfer v0.5.7 原生支持 `--spec-ddtree` 开关，我们已经给出复现脚本 `experiments/ab_ddtree.py` 与参数配置。
> - **lookahead 判据补丁（C3）**：源码 patch（3 文件，含单测更新）、主机单测通过记录、PR 标题与完整描述（`PR_DESCRIPTION.md`）、以及编好的基线/补丁两套 `.so` 都已放在成果仓库 `results/lookahead_pr_2026-12-23/`。**尚未向上游 `IPADS-SAI/Mobiinfer-Android` 正式发起 Pull Request**（工作流内没有配置上游 fork 分支推送凭据；账号下 fork 分支当前为空），但 patch 在干净 `9e44f47` 树上 `git apply` 和单测均已验证通过，随时可提交。
> - **FA 对半重试（C4）与块级 top-k（C5）**：patch 和交叉编译好的 **v81 `.so`**（`libggml-htp-v81-fa-halve.so`）都在 `results/fa_retry_2026-12-24/`（v85 库未随仓库归档，C5 换的 host `libllama.so` 因含模型相关构建路径也未作为通用二进制归档，可用对应 patch 复现）。C4 建议只作为“在确有回退形状（32K、≥4 行 verify）下开启”的候选实验方向；C5 整体否决，但其中的**多 token `ggml_get_rows` 形状断言修复**是独立正确的上游 bugfix，如果未来上游启用块级 top-k 会用到。
