# 实验方法与原理

**项目**：MobiInfer Android v0.5.7（versionCode 25）真机长上下文 Decode 性能实验  
**设备**：QDC 远程手机，Qualcomm SM8975（Snapdragon 8 Elite Extreme Gen 6），16 GB RAM，Android 17，Hexagon v85（root）  
**模型**：Qwen4-35B-A3B Q2_K（主 GGUF 13.22 GB）+ 40 层外置 HTP 专家包（10.57 GB）+ DFlash2 Q4_0 草稿（328 MB）  
**文档范围**：记录实验的完整步骤、每个数据的来源、测量方案的实现细节与计时原理；结论汇总见 `REPORT.md` / `report.html`。

---

## 0. 任务要求与完成情况

| 任务要求 | 对应实验 | 完成情况 |
|---|---|---|
| 1. 选取约 1K、2K、4K 等输入长度，分别记录首字延迟、Prefill、Decode 速度 | E4–E6 | 测了 945 / 1991 / 4090 / 7937 / 15983 / 33727 tokens 六档；TTFT 对 1K/2K/4K 做了流式实测；Prefill/Decode 六档全测 |
| 2. 用计时埋点拆解 Decode 阶段，检查 QSA、KV Cache 访问、MoE 专家计算等，量化随上下文增长的新增开销 | E7–E8 | 用 HTP 逐算子硬件计时把每步拆成 MoE / Dense / GDN / Full-Attn / QSA / Hadamard；用 MoE 运行时日志拆出 UFS 读专家权重和槽位管理 |
| 3. 根据实测瓶颈选一项深入评估 | E10 | 选定 QSA 块稀疏 KV 访问，给出 16K/32K/64K/128K 收益测算；同时定量评估了投机解码接受率/草稿成本和 KV 卸载方案 |

---

## 1. 固定条件：哪些量绝对不能变

1. **同一台手机**：整轮实验都在一次 QDC 交互式会话的同一台 SM8975 设备上完成，模型缓存在该会话的 `/data/local/tmp/mobiinfer/qwen4-q2k`。
2. **同一份引擎**：`Mobiinfer-Android` tag `v0.5.7`，commit `9e44f47`。没有修改任何算子源码；所有计时都使用仓库自带的日志/开关。
3. **同一份模型与后端**：Qwen4-35B-A3B Q2_K + 外置专家包 + DFlash2 草稿，单一 HTP 会话 `HTP0`，`-ngl 99`，`-fa on`，`--temp 0`。
4. **同一套运行配置**：由 `../experiments/run_qwen4_server.sh` 固化；MoE 槽位池/窗口/预取/IO 线程、KV 分页、投机采样参数每次启动一致（上下文长度和 KV 量化类型除外，见 E3）。
5. **同一套测量口径**：请求参数、重复次数、统计量（中位数）、分段边界、步数计算方式在六档长度上完全一致。

---

## 2. 访问路径与文件布局

- 真机通过 QDC 交互式会话暴露 adb：本机经 SSH 隧道把远端 adb 端口映射到本地，再通过 adb（或封装脚本）执行 shell 命令。
- 手机端目录：

```
/data/local/tmp/mobiinfer/
├── pkg/                      # 交叉编译产物：bin/llama-server 等 + lib/lib*.so
├── qwen4-q2k/                # 模型缓存
│   ├── models/qwen4-les-hexagon.gguf
│   ├── models/Qwen4-35B-A3B-Dflash2-Q4_0.gguf
│   ├── experts-htp-tiled/layer_000.bin ... layer_039.bin
│   └── experts-htp-tiled/manifest.json
├── run_qwen4_server.sh       # 启动脚本
├── req2_<tag>_128.json       # v2 基线请求
├── req2_<tag>_32.json        # v2 profile 请求
├── req2_<tag>_stream.json    # v2 TTFT 流式请求
└── server*.log               # 服务日志
```

**请求执行位置**：所有请求都在手机内部用 `adb shell "curl http://127.0.0.1:8080/..."` 发到本机回环地址。这样服务端计时不受 SSH 隧道/沙箱网络影响；沙箱只负责发起命令和接收返回的 JSON/日志。

---

## 3. 实验步骤（按实际执行顺序）

### E1. 在 x86_64 上交叉编译 Android/Hexagon 引擎

**目的**：得到手机上可运行的 `llama-server`、`llama-cli`、`llama-tokenize` 和 Hexagon v85 DSP skel。

**关键事实与踩坑**：
- 骁龙构建要求在 x86_64 主机上使用 Hexagon SDK；官方容器 `ghcr.io/snapdragon-toolchain/arm64-android:v0.7` 内含 SDK 6.6.0.0，编译 v85 时因缺少 HVX intrinsic（如 `Q6_Vw_equals_Vsf`）和 HAP 新字段失败；升级到 `v0.8`（SDK 6.7.0.0 / tools 21.0.04 / NDK r29）后成功。
- `CMakeUserPresets.json` 从 `docs/backend/snapdragon/` 复制到仓库根目录。
- v0.5.7 的 `ggml-opencl.cpp` 与 NDK r29 接口不匹配；Qwen4 走 HTP，不影响实验，直接用 `-DGGML_OPENCL=OFF` 关闭。
- 只编译需要的 DSP skel：删掉 v73/v75，保留 v79/v81/v85（补丁 `../experiments/v057_build_cmake.patch`）。
- 需要 `-DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_ANDROID_SERVER=ON` 才能生成 Android 版 `llama-server`。
- 构建容器需设置 `LANG=C.UTF-8 LC_ALL=C.UTF-8`，避免源码中的非 ASCII 字符导致编译错误。

实际使用的构建命令（核心部分）：

```bash
docker run --rm -e LANG=C.UTF-8 -e LC_ALL=C.UTF-8 \
  -v "$PWD:/workspace" -w /workspace --platform linux/amd64 \
  ghcr.io/snapdragon-toolchain/arm64-android:v0.8 \
  bash -c "cmake --preset arm64-android-snapdragon-release -B /workspace/build-snapdragon \
    -DGGML_OPENCL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_ANDROID_SERVER=ON && \
    cmake --build /workspace/build-snapdragon -j 16 --target llama-cli llama-server llama-tokenize llama-completion"
```

**产物**：`ggml/src/ggml-hexagon/libggml-htp-v{79,81,85}.so`、`libllama.so`、`libggml*.so`、`llama-server` 等，打包推到手机 `/data/local/tmp/mobiinfer/pkg`，`llama-server --version` 在手机上冒烟通过。

---

### E2. 手机端准备模型并做完整性校验

**目的**：会话重启会导致手机数据清空，必须把模型放在本次会话内并确认没有下载损坏。

**做法**：
- 在手机里写一个 shell 循环，对 `manifest.json`、DFlash2 草稿、40 个 `layer_XXX.bin` 逐个 `curl -L --retry 5 -C -` 下载到 `/data/local/tmp/mobiinfer/qwen4-q2k`；主模型 13.2 GB 单独 `curl -C -` 续传。文件大小固定（每层专家 264,241,152 B），可据此检查完整性。
- 下载完成后手机端执行 `sha256sum models/*.gguf experts-htp-tiled/*.bin experts-htp-tiled/manifest.json`，与 ModelScope 仓库的 `SHA256SUMS` 比对，**44/44 一致**。
- 记录在 `../results/integrity/sha256_phone.txt`、`../results/integrity/SHA256SUMS`。

**为什么重要**：13 GB 主模型若中间少几个字节，可能会加载失败或输出异常；完整性校验是后续性能数据可信的前提。

---

### E3. 启动 `llama-server` 并固定运行配置

**代码**：`../experiments/run_qwen4_server.sh`（手机端同路径）。

**脚本内容分四块**：

1. **动态库与设备**：
   - `LD_LIBRARY_PATH`、`ADSP_LIBRARY_PATH` 指向 `pkg/lib`，CPU 侧和 DSP 侧都从本地找库；
   - `GGML_HEXAGON_DEVICES=1`、`MTMD_BACKEND_DEVICE=HTP0`、命令行 `--device HTP0`：只用一张 HTP；
   - `GGML_HEXAGON_MBUF=256M,512M,4G`、`GGML_HEXAGON_OPPOLL=1`、`GGML_HEXAGON_GRAPH_CACHE_ENTRIES=256`、`GGML_HEXAGON_MOE_HMX_PIPELINE=1`。

2. **MoE 专家运行时**（App Qwen4 16GB 文本配置）：
   - `LLAMA_MOE_HTP_PACKED_DIR` 指向 `experts-htp-tiled`；命令行 `--moe-experts ... --moe-slot-bank 256`；
   - 打开 `LLAMA_MOE_DYNAMIC_WINDOW`、`LLAMA_MOE_CHUNK_PAGING`、`LLAMA_MOE_SHARED_PF_DEC_POOL`、`LLAMA_MOE_CHUNK_SLOTS=60`、`LLAMA_MOE_CHUNK_BUDGET_CHUNKS=128`、`LLAMA_MOE_DECODE_WINDOW=236`；
   - `LLAMA_MOE_LOOKAHEAD_PREFETCH=1`、深度 4、视野 2；`LLAMA_MOE_IO_THREADS=8`；prefill 双 bank、预取、排序读；每层非均匀窗口 `LLAMA_MOE_CHUNK_EVICT_WEIGHTS="0:236,...,39:216"`。
   - 这些变量决定 10.5 GB 专家权重如何按 UFS 分页、哪些常驻内存槽位；它们必须固定，否则 decode 步长会变。

3. **投机采样**：
   - `--spec-type draft-dflash --spec-draft-model ... --spec-draft-n-max 5 --spec-draft-ngl 99 --spec-draft-device HTP0`；
   - `LLAMA_QWEN4_RS=5`、`LLAMA_Q4_DFLASH_SYNC_SCOPE=7`、`LLAMA_Q4_FUSED_RS_VERIFY=2`、`LLAMA_Q4_RS_HOST_BUFFER=1`、`LLAMA_Q4_TARGET_SYNC_SCOPE=3`。

4. **KV 与上下文**：
   - 脚本参数 `CTX_SIZE` 决定 `-c`；`CTK/CTV` 决定 KV 量化类型（默认 `f16`）；
   - 当 `CTX_SIZE > 4096` 时打开 `LLAMA_KV_PAGED=1`、`LLAMA_KV_PAGED_BLOCK_SIZE=256`；
   - 因此最终运行：1K–8K 用 `CTX_SIZE=8192` + F16 KV（paging 已开）；16K 用 `CTX_SIZE=32768 CTK=q8_0 CTV=q8_0`；32K 用 `CTX_SIZE=34048 CTK=q8_0 CTV=q8_0`（留出 128 token 生成余量）。
   - 还有一个可选透传：设置 `GGML_HEXAGON_PROFILE=1`、`LLAMA_Q4_DSP_PROFILE_PATH=...` 会启动带逐算子 profile 的服务（见 E7）。

**主命令参数**：

```text
llama-server --model qwen4-les-hexagon.gguf --alias qwen4-35b-a3b \
  --moe-experts experts-htp-tiled --moe-slot-bank 256 \
  --host 127.0.0.1 --port 8080 \
  -c $CTX_SIZE -b 1024 -ub 1024 -t 4 -tb 4 --poll 0 --poll-batch 0 \
  -fa on -ctk $CTK -ctv $CTV --temp 0 \
  --ctx-checkpoints 1 --no-context-shift -np 1 -fit off -ngl 99 \
  --device HTP0 --no-warmup --cache-ram 0 --reasoning off -lv 3 \
  --spec-type draft-dflash --spec-draft-model Qwen4-35B-A3B-Dflash2-Q4_0.gguf \
  --spec-draft-n-max 5 ... (其余投机参数)
```

**上下文切换需要重启服务**：`-c` 是启动参数，因此 1K–8K、16K、32K 在不同时间各启动一次服务，每次重新加载模型（约十几秒到几十秒），实验脚本没有把加载时间计入请求耗时。

**启动后的检查**：`ps -A | grep llama-server`、日志尾行、`free -m`、请求短提示确认能返回；发送第一枪前会先跑一条同长度请求预热。

---

### E4. 构造提示词集：v1 失败与 v2 定稿

**目的**：六个长度之间只有“上下文长度”一个变量。Decode 使用 DFlash2 投机采样，表面 `tok/s` 同时取决于“每步耗时”和“草稿接受率”；后者主要由生成内容决定，必须控制。

**v1（放弃）**：
- 用上游 `bench/kv_first_pressure_bench.py` 的 `build_long_prompt(target_tokens, tag)` 按词数拼接技术文本，得到 976 / 2024 / 4124 / 15834 tokens 等提示。
- 实测发现问题：
  - 不同长度文本内容不同，结尾问题也不同，DFlash2 接受率在 33%–52% 之间大幅变化；例如 4K 接受率 52%、Decode 44.5 tok/s，2K 接受率 43.5%、Decode 35.7 tok/s（早期记录，未随仓库分发），长短差异被内容效应掩盖；
  - 流式首块有时只是 `"\n\n"`，用“首个非空 content”判断首字会把换行算成首字（早期记录中首块为换行）。
- 所以 v1 数据保留作调试记录，不进入最终报告。

**v2（最终）**：
- 固定开头指令：`You are given a technical specification archive...`；
- 中间由 N 个同风格段落组成（段落文本取自上游 `SECTION_PARAS`，每段带唯一编号 `CAL-0001...`，内容有差异但长度/风格可控）；
- 固定结尾问题：`In no more than 4 short sentences, state the exact calibration constant CAL-0001 ... Answer concisely.`；
- 段落数 5 / 11 / 23 / 45 / 91 / 192 分别对应六档；
- 在手机上用 `llama-tokenize -m qwen4-les-hexagon.gguf -f prompt2_<tag>.txt --show-count` 实测 token 数：
  **945 / 1991 / 4090 / 7937 / 15983 / 33727**。

**请求 JSON**：每个长度三份，均由 `../experiments/make_prompts_v2.py` 生成到 `../results/prompts/`：
- `req2_<tag>_128.json`：`n_predict=128, temperature=0, seed=42, cache_prompt=false, ignore_eos=true, stream=false`（基线）；
- `req2_<tag>_32.json`：同样参数，`n_predict=32`（profile，缩短单次实验时间）；
- `req2_<tag>_stream.json`：`n_predict=8, stream=true`（TTFT，只关心首字）。

`cache_prompt=false` 保证每次请求都完整重算 prompt（返回 `cache_n=0`），不命中服务端上一轮 KV 缓存；`ignore_eos=true` 保证 128/32 个 token 一定生成满，不受答案长度影响。

---

### E5. 基线测量（Prompt / Prefill / Decode / 接受率）

**代码**：`../experiments/bench_v2.py`。

**流程**：
1. 对每个 tag 用 `adb shell curl` 发 `req2_<tag>_128.json` 到本机 8080；
2. 解析返回 JSON 中的 `timings`；
3. 计算衍生字段：
   - `steps = predicted_n − draft_n_accepted`；
   - `ms_per_step = predicted_ms / steps`；
   - `draft_accept = draft_n_accepted / draft_n`；
4. 写 JSONL，字段：`tag, rep, wall_s, prompt_n, cache_n, prompt_ms, prefill_tps, predicted_n, predicted_ms, decode_tps, draft_n, draft_n_accepted, draft_accept, steps, ms_per_step, output_head`。

**重复策略**：
- 1K/2K/4K：先发 1 次 `rep=-1` 预热（不计入汇总），随后 3 个 measured rep 交错运行（1k→2k→4k 循环），避免单个长度连续运行造成温度/缓存偏置；
- 8K/16K/32K：每个长度 2 次；
- `analyze_v2.py` 只取 `rep>=0` 的行，逐字段取**中位数**。原始文件共 18 行：12 行（1K–4K 各 4 次含预热）+ 6 行（8K/16K/32K 各 2 次）。

**`steps = predicted_n − draft_n_accepted` 的推导**：
投机解码中，目标模型每个 verify step 一次并行前向，处理“1 个目标位置 + k 个草稿位置”，输出 1 个必定正确 token，并接受 a 个草稿 token，因此该步向最终序列贡献 `1+a` 个 token。整条请求：
```
predicted_n = steps + Σ a_i = steps + draft_n_accepted
=> steps = predicted_n − draft_n_accepted
```
所以 `predicted_ms / steps` 是“每做一次目标模型 verify 的平均墙钟”，包含该步的草稿生成、目标验证、MoE 读盘/槽位切换、采样等全部开销。1K 实测 `predicted_n=128, accepted≈72, steps≈56, predicted_ms≈4183`，即 74.7 ms/step。

**关键数据**（`../results/summary_baseline_v2.csv` 中位数）：

| tag | prompt_n | TTFT(s) | prompt_ms | Prefill tok/s | Decode tok/s | p_acc | steps 平均 ms/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1k | 945 | 2.10 | 1206.6 | 783.2 | 30.60 | 26.3% | 74.7 |
| 2k | 1991 | 3.34 | 2396.7 | 830.7 | 31.98 | 30.0% | 77.0 |
| 4k | 4090 | 5.97 | 4835.7 | 845.8 | 27.48 | 25.0% | 80.3 |
| 8k | 7937 | — | 9884.2 | 803.9 | 29.56 | 27.0% | 79.0 |
| 16k | 15983 | — | 22379.8 | 714.2 | 24.56 | 23.6% | 88.2 |
| 32k | 33727 | — | 66481.9 | 520.6 | 24.36 | 35.1% | 109.5 |

1K 的一个 measured rep 出现 22.7 tok/s 的离群（开启服务后状态未稳），中位数用 74.7 ms/step 排除了它；这也是用中位数而非均值的原因。

![基线](../results/figures/fig1_baseline.png)

---

### E6. 首字延迟（TTFT）

**代码**：`../experiments/measure_ttft_v2.py`。

**为什么单独测**：服务端 `timings` 只有 `prompt_ms`（prefill 总时间），没有“第一个 token 到达客户端”的时间。TTFT 还包含第一个 decode step 以及接口/流式输出开销，必须用流式接口从外部掐表。

**步骤与原理**：
1. `subprocess.Popen` 启动 `adb shell "curl -sN .../completion -d @req2_<tag>_stream.json"`；`-N` 禁用输出缓冲，SSE 行一到达就能读到；
2. Python 逐行读 `stdout`；
3. 对每行 `data: {...}` 解析 JSON，取 `content`（或 `choices[0].text`）；第一个非空 content 到达时记录 `t_first = time.time()`；
4. `ttft_s = t_first − t0`，其中 `t0` 是 Popen 之前的时间。

**注意事项**：
- 计时包含 `adb shell` 进程启动与管道传输约 0.1–0.2 s，所以 TTFT 比“手机内部纯网络时间”略大；三档同一口径，不影响相对比较；
- v2 的 `first_text` 均为 `"The"`，说明首块不是换行，避免了 v1 的首字判定伪影；
- 1K/2K/4K 各测 2 次，写 `../results/ttft_v2.jsonl`，分析脚本取平均。结果 **2.10 / 3.34 / 5.97 s**；
- TTFT 比 `prompt_ms` 多约 0.9–1.1 s，对应每次请求第一次 decode 的固定开销（日志 `decode #1 pmgmt≈0.9–1.0 s`，prefill 专家池切到 decode 窗口），不是 prefill 时间。

---

### E7. Decode 阶段逐算子计时（核心拆解）

**目的**：把每步约 50–67 ms 的 HTP DSP 执行时间按功能类别拆开，找出哪部分随上下文增长。

#### E7.1 埋点开关与代码路径

启动服务时额外设置：

```bash
GGML_HEXAGON_PROFILE=1
LLAMA_Q4_DSP_PROFILE_PATH=/data/local/tmp/mobiinfer/prof_<tag>.txt
```

- `GGML_HEXAGON_PROFILE=1` 让 Hexagon 后端给每个算子创建 profiling 记录；
- `LLAMA_Q4_DSP_PROFILE_PATH` 是主机侧 dump 文件路径。

**DSP 侧实际计时位置**（`ggml/src/ggml-hexagon/htp/main.c`）：

```c
profile_start(ctx->profiler, &prof);        // 读 QTimer 计数 + CPU cycle
op_status = proc_op_req(octx, ...);         // 在 DSP 上执行这个算子
profile_stop(ctx->profiler, &prof);         // 再读 QTimer，差值换算为 usec
pds[i].usecs = prof.usecs;                  // 通过响应返回主机
```

- **QTimer**：Hexagon 上的自由运行硬件计时器；`HAP_perf_get_qtimer_count()` 取计数值，`HAP_perf_qtimer_count_to_us(diff)` 换算成微秒；
- 计时包在“算子执行函数”的外面、DSP 内部，因此测的是**这个算子在 DSP 上的执行时间**，包括算子内部的 KV 读取、VTCM 搬运、QK/softmax/PV、矩阵乘等；不包括主机 CPU 的图调度、UFS 读权重、HTTP、采样。
- 主机侧 `ggml-hexagon.cpp::ggml_hexagon_dump_op_prof()` 把 `usecs` 加上主机时间戳和算子描述写入文件。

**一行记录的真实格式**：

```text
1797918720596<TAB>623<TAB>REPEAT|model.input_embed (reshaped) -> hc_init|2048:1:976:1 -> 2048:4:976:1|f32 -> f32|...
```

- 第 1 列：主机写记录时的 Unix 毫秒时间戳；
- 第 2 列：算子 DSP 执行时间，微秒；
- 第 3 列：`算子名|输入输出名|形状|dtype|...`，多个字段用 `|` 分隔。

例如 `prof_32k.txt` 中的 `FLASH_ATTN_EXT` 行会带维度 `256:6:16:1 x 256:33792:2:1 x 256:33792:2:1 x 33792:6 -> 256:16:6:1`：`33792` 是 KV 位置数，`6` 是本步 verify 的 query 行数，`2` 是 KV head 数，`256` 是 head 维。

#### E7.2 一次 profile 实验的流程

1. 停止普通服务，用 `GGML_HEXAGON_PROFILE=1 LLAMA_Q4_DSP_PROFILE_PATH=/data/local/tmp/mobiinfer/prof_<tag>.txt` 启动同一配置的服务；
2. 发 `req2_<tag>_32.json`（`n_predict=32`，减少 trace 体积与实验时间）；
3. 从返回 JSON 记录该次请求的 `prompt_n / prompt_ms / predicted_n / draft_n_accepted`；步数 = `predicted_n − draft_n_accepted`；
4. 拉回 `prof_<tag>.txt`。

五次 profile 的元数据（也是 `analyze_v2.py` 中硬编码的切分依据）：

| tag | profile 文件 | 当次 prompt tokens | 当次 prompt_ms（切点用） | verify 步数 | KV 类型 | 实际 n_kv 维度 |
|---|---|---:|---:|---:|---|---:|
| 1k | `prof_1k.txt` | 976 | 2482.3 | 17 | F16 | 1024 |
| 2k | `prof_2k.txt` | 2024 | 3623.2 | 10 | F16 | 2048 |
| 4k | `prof_4k.txt` | 4124 | 6585.5 | 13 | F16 | 4352 |
| 16k | `prof_16k.txt` | 15834 | 22016.5 | 20 | Q8_0 | 15872 |
| 32k | `prof_32k.txt` | 33727 | 83894.8 | 16 | Q8_0 | 33792 |

> 细节：1K–16K 的 profile 请求是在 v2 提示词定稿前抓的（token 数 976/2024/4124/15834，对应 v1 提示；32K 是 v2 的 33727）。逐算子耗时主要取决于 `n_kv` 和 verify batch 行数，不取决于提示词语义；但 verify 行数随草稿接受率变化，会给 MoE/Dense 类带来约 ±10–15% 的波动。分析时在报告里已注明，关键结论是 Attention/QSA 的单调增长，不受这个噪声影响。

#### E7.3 如何从整条 trace 切出“Decode 段”

每次请求的 trace 时间顺序是：**prefill 的大 batch（token 维=976 等）→ 若干 decode verify 步（token 维=6，每步几百个算子）→ 结束**。

切分算法：
1. 取 trace 第一行时间戳 `t0`；
2. 取该次请求服务端返回的 `prompt_ms`（例如 1K 2482.3 ms），令 `cut = t0 + prompt_ms`；
3. 时间戳 ≥ `cut` 的算子归为 decode，之前的归为 prefill；
4. decode 段所有算子 `usecs` 按算子名分组求和，再除以 verify 步数，得到“每步每算子 ms”。

**边界为什么可信**：切开后逐行检查，切点后的算子 token 维确实是 6（1 个目标位置+5 个草稿位置），切点前的 token 维是完整 prompt 长度；`FLASH_ATTN_EXT` 的个数每步稳定在 10 个 full-attn 层对应的数量；每步算子次数为整数，说明没有 prefill 算子混入。

**profile 的代价**：每算子写文件+同步使墙钟明显变慢（1K profile 下 decode 约 14 tok/s，非 profile 30 tok/s），所以 **绝对速度用未 profile 的 E5 基线**，E7 只用 DSP 微秒值做阶段占比分解。

#### E7.4 阶段归类表

`analyze_v2.py` 的 `CATS` 把算子名映射为六类：

- **MoE_expert**：`MUL_MAT_ID_SLAB_NX`、`SWIGLU+MUL_MAT_ID_SLAB_N`、`MUL_MAT_ID_CHUNKS...` 等；
- **FullAttn_FA**：`FLASH_ATTN_EXT`；
- **QSA_indexer_topk_mask**：`TOP_K+CONT`、`TOP_K_MASK`、`ADD+GET_ROWS+...`、`ADD+CONT+MUL_MAT+RELU+...`、`SOFT_MAX+TOP_K+GET_ROWS...`、`TOP_K`；
- **GDN_linear_attn**：`GATED_DELTA_NET...`、`CONCAT+SSM_CONV+SILU...`、`GDN_GATE_PREP`；
- **KV_Q8_hadamard**：`MUL_MAT_HADAMARD`；
- **Dense_HC_norm_misc** = 该步 DSP 总时间 − 上面五类之和（投影、HC、RMSNorm 等）。

**结果**（`../results/profile_breakdown.csv`，单位 ms/verify step）：

| 上下文 | MoE 专家 | Dense/HC/Norm | GDN | `FLASH_ATTN_EXT` | QSA | Hadamard | DSP 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1K | 13.60 | 29.17 | 4.66 | 1.51 | 0.55 | 0 | 49.49 |
| 2K | 11.92 | 25.96 | 4.03 | 2.31 | 0.67 | 0 | 44.88 |
| 4K | 12.08 | 27.39 | 4.13 | 2.81 | 2.19 | 0 | 48.59 |
| 16K | 13.81 | 29.38 | 4.57 | 5.05 | 3.07 | 0.27 | 56.14 |
| 32K | 13.73 | 28.71 | 4.49 | 15.45 | 4.42 | 0.27 | 67.07 |

![每步拆解](../results/figures/fig2_step_breakdown.png)

**从算子维度看 QSA 机制**：
- ≤2K 时 `n_kv ≤ 2048`，QSA 不触发 top-k 选择，只有少量 indexer 融合算子（0.55–0.67 ms）；
- ≥4K 时 `TOP_K+CONT` 的输入是完整 n_kv（`4352:5`、`15872:6`、`33792:6`），输出约 2048（`2051`，含补齐/哨兵），`TOP_K_MASK` 生成掩码；该路径时间随 n_kv 增长（0 → 1.32 → 1.95 → 3.01 ms 的 `TOP_K+CONT`）；
- **但 `FLASH_ATTN_EXT` 的 K/V 形状仍是 `256:33792:2:1`**——即 top-k 只体现在 `-inf` mask，内核仍扫描全部 KV。这是后面 E10 改进评估的直接依据。

#### E7.5 每步 KV 读写量与带宽的计算

模型结构（从 GGUF 元数据和 profile 维度确认）：40 层中每 4 层一个 Full-Attention，共 10 层；GQA 2 个 KV head，K/V 各 256 维。

- 每 token 每层 KV 元素数 = 2 × (256 + 256) = 1024；
- F16（2 B）：10 × 1024 × 2 = **20,480 B/token**；
- Q8_0（每 32 个值 34 B 块）：10 × 1024 / 32 × 34 = **10,880 B/token**；
- QSA indexer side-cache 另加约 F16 2,560 B/token、Q8 1,360 B/token（`attention_scaling.csv` 的 `kv_cache_MiB_at_request` 为 KV+indexer 总量：32K×12,240 B ≈ 394.5 MiB）。

每步 `FLASH_ATTN_EXT` 等效读取量 = `n_kv × 每 token KV 字节`：
- 32K：33,792 × 10,880 = 367,607,040 B ≈ **350.6 MiB/步**；
- 除以 15.45 ms 得等效 23.8 GB/s；16K 是 164.7 MiB / 5.05 ms = 34.2 GB/s。32K 长度是 16K 的 2.13 倍，时间 3.06 倍且等效带宽下降，说明触及内存/缓存带宽上限，而非单纯线性计算。

![注意力扩展](../results/figures/fig3_attention_scaling.png)

**DSP 合计与墙钟差值**：非 profile 稳态步长约 75–89 ms，DSP 合计 49–67 ms，差约 22–26 ms。这部分包含主机侧专家读盘/槽位管理、CPU 图调度、QSA mask 准备、采样、HTP 提交/排队等待等，不属于 DSP 算子计时；其中 MoE 部分由 E8 补测。

---

### E8. MoE 专家 I/O 与槽位管理计时

**来源**：引擎 `src/llama-moe-slot.cpp` 自带日志，不需要额外埋点。

**日志字段/原理**：
- 每层 MoE 在 CPU 侧执行专家权重的 `pread`（从 UFS 读到内存），代码用 `timing.wall_ns` 记录这次读取实际阻塞墙钟、`timing.bytes` 累计字节数；
- 一个 ubatch 全部 MoE 层结束后，`flush_ubatch()` 汇总：
  - `pread_wall`：本窗口所有层等待读盘的墙钟（ms）；
  - `bytes`：读盘 MiB；
  - `pmgmt`：槽位管理耗时（`process_ns` 增量，含 install/evict/LRU/lock 等；子项 `install`、`readids`、`writeids`、`pmgmt_other`）；
  - `interval_ms`：上一条日志到这一条的墙钟；
  - `span`：这两条日志之间覆盖了多少个 ubatch；`interval_ms / span` 才是每步墙钟，`pread_wall / span`、`pmgmt / span` 同理；
- **命名陷阱**：代码按 `n_tokens <= 1 ? "decode" : "prefill"` 给日志打标签。Decode 的投机 verify 一步处理 `1 + 5 = 6` 个 token，`n_tokens=6 > 1`，因此 verify 步被打印成 **`prefill #... tok=6 ...`**。看日志时必须认 `tok=6`，不能按字面把 `prefill #` 当成 prefill。

**提取方式**（以 `server_v2_32k.log` 为例）：

```bash
grep -E 'prefill #[0-9]+ tok=' /data/local/tmp/mobiinfer/server_v2_32k.log
```

对每条日志用正则取 `span / interval_ms / pread_wall / pmgmt / bytes / miss`，求和时以 `span` 加权归一化；对稳态分析只取 `span=8` 的窗口（日志每 8 步 flush 一次）。

**观察结果**：
- 稳态下 `pread_wall≈1–3 ms/步`、`pmgmt≈9–15 ms/步`，读盘只有几 MiB/步（专家池/bank 命中率高）；16K/32K 的读盘/槽位时间不比 1K 多；
- 每次请求第一次 decode 有 `decode #1 ... pmgmt≈0.9–1.0 s`（prefill bank 切到 decode 窗口 + 初始槽位安装），与上下文无关，解释了 TTFT−prompt_ms 的固定约 1 s 差值；
- 32K 请求平均 109.5 ms/步偏高是因为前约 20 步缓存预热（118→88.6 ms），稳态约 89 ms。

---

### E9. 交叉校验

1. **与 v0.5.7 release note 对照**：4K Prefill 845.8 tok/s vs 发布说明 767.8 tok/s，同量级且略高，说明构建与配置没有异常；
2. **换聊天接口复测**：用 `/v1/chat/completions` + 聊天模板在 1K 复测，prompt 968 tokens，Decode 31.2 tok/s，接受率 37.8%，与 raw `/completion` 的 30.6 tok/s、26.3% 同量级；说明低接受率不是 raw 接口/采样格式造成的伪影；
3. **功耗与温度**：过程中查看 `/sys/class/thermal/thermal_zone*/temp`（32–42 °C）和 CPU 频率，未观察到热降频；但未逐请求存温度日志；
4. **32K 冷热差异**：32K 冷启动 Prefill 77.1 s、热态 55.8 s，报告取中位并注明；32K 额外做了一次热态基线复测；
5. **重复与中位数**：每个基线点取多次中位数，抗单次抖动（例如 1K 的一次冷态离群）。

---

### E10. 改进方向：为什么选 QSA 稀疏 FA，怎么测算

**候选比较**：
- **QSA 稀疏 FA**：实测唯一随上下文增长的是 Full-Attn 与 QSA。机制上已选 2048 个 KV cell，但 FA 仍扫全长；若只算选中 cell，32K 每步 KV 读量从 350.6 MiB 降到 21.2 MiB（−94%），直接命中瓶颈；
- **KV 卸载到 UFS**：32K KV+indexer 仅 394.5 MiB（16 GB 的 2.5%），卸载省内存有限，却每步至少多读 21.2 MiB 的 UFS（3–4 GB/s → 5–7 ms/步），不划算；
- **投机解码**：草稿模型 5 层 2048 hidden，每步只占约 5–7 ms（日志 `proc` 观测），接受率随内容在 19%–35% 波动、不随长度系统性下降；32K 反而因一次 KV 扫描摊到 2–4 个 token 上更有价值。所以它不是掉速根因，但可与稀疏 FA 叠加。

![接受率与步长](../results/figures/fig4_acceptance_vs_step.png)

**QSA 改进测算模型**（`../experiments/project_qsa.py` → `improvement_qsa_projection.csv`）：
1. 选中 KV 读量 = 2048 cells × 10,880 B/token（Q8_0，10 层）= **21.2 MiB/步**；
2. 优化后 FA 时间下界：取 2K 实测 `FLASH_ATTN_EXT`（n_kv=2048，全部参与、无 top-k）**2.31 ms** 作为 2048-cell 密集注意力下界（还是 F16，Q8 应更低，偏保守），再加约 **1 ms** 的 gather/索引/启动开销 → **3.3 ms**；
3. 32K 稳态步长 89 ms：节省 `15.45 − 3.3 = 12.1 ms`，新步长 76.9 ms，**提速 15.7%**；
4. 16K 节省 1.7 ms，提速 2.2%；
5. 64K/128K 用 16K→32K 实测斜率 `(15.45−5.05)/(33792−15872)×1000 = 0.581 ms / 1K tokens` 外推 FA 时间，假设非注意力稳态底噪 74 ms，得到 64K +41.1%、128K +91.8%（均带 `*`，未实测）；
6. 该测算只优化 FA；QSA top-k 自身仍随 n_kv 增长（32K 4.42 ms、64K/128K 8.8/17.7 ms 外推），报告里明确写了这是下一步可继续优化的部分。

---

## 4. 数据文件来源全表

| 文件 | 产生方式 | 目的/作用 | 对应任务 |
|---|---|---|---|
| `../results/prompts/prompt2_*.txt`、`req2_*_*.json` | E4，`make_prompts_v2.py`；手机 `llama-tokenize` 校验 | 六档固定问题的输入与请求 | 1,2 |
| `../results/baseline_v2.jsonl` | E5，`bench_v2.py` 发 18 次 `/completion` | 每条请求原始 `timings`、steps、接受率 | 1 |
| `../results/ttft_v2.jsonl` | E6，`measure_ttft_v2.py` 流式 1K/2K/4K 各 2 次 | 首字延迟原始记录 | 1 |
| `../results/summary_baseline_v2.csv` | `analyze_v2.py` 汇总（中位数 + TTFT 平均） | 报告基线表/图 1 | 1 |
| `../results/preliminary/baseline_v1.jsonl`、`baseline_spec.jsonl` | v1 提示 + 初版脚本 | 第一轮预实验，接受率受内容干扰；**最终报告不用** | — |
| `../results/preliminary/ttft.jsonl` | v1 提示 + 初版脚本 | 第一轮 TTFT，首块为换行，**最终报告不用** | — |
| `../results/traces/prof_1k/2k/4k/16k/32k.txt.gz` | E7，`GGML_HEXAGON_PROFILE=1` + `LLAMA_Q4_DSP_PROFILE_PATH`，`req2_*_32.json` | 逐 HTP 算子原始 trace（压缩后约 4.4 MB） | 2 |
| `../results/profile_breakdown.csv` | `analyze_v2.py` 切 decode 段、按算子名聚合 | 每步六类耗时、FA 维度样本 | 2 |
| `../results/attention_scaling.csv` | `analyze_v2.py` + 模型几何常量 | n_kv/KV 缓存量/读取量/等效带宽/QSA 时间 | 2,3 |
| `../results/improvement_qsa_projection.csv` | E10，`project_qsa.py` | 稀疏 FA 收益测算 | 3 |
| `../results/logs/server_v2_*.log` | E5 各长度运行日志 | MoE `pread_wall/pmgmt/bytes/interval_ms/span`、首步开销、草稿统计 | 2,3 |
| `../results/logs/server_prof*.log` | E7 profile 服务日志 | 对应 profile 请求的 MoE 统计与核对 | 2 |
| `../results/logs/server_spec.log`、`server_8k.log`、`server_16k.log`、`server_v2_32k.log` | v1/中间版本与 32K 冷态服务 | 历史对照，未进入最终汇总表 | — |
| `../results/fig1..4_*.png` | `analyze_v2.py` matplotlib | 基线/每步拆解/注意力扩展/接受率图 | 1,2,3 |
| `../results/integrity/sha256_phone.txt`、`SHA256SUMS` | E2 手机 `sha256sum` + 官方清单 | 证明模型文件完整 | 前提 |
| `REPORT.md`、`report.html` | 结论汇总 | 最终报告 | 全部 |

---

## 5. 代码文件逐个作用

| 文件 | 作用与关键逻辑 |
|---|---|
| `../experiments/run_qwen4_server.sh` | 实验控制脚本：导出固定 MoE/投机/KV 环境变量并按 `CTX_SIZE/CTK/CTV` 启动 `llama-server`；`SPEC_OFF=1` 关闭投机做对照；profile 变量透传；`EXTRA_ENV` 可临时覆盖参数。不测时间，只保证配置一致。 |
| `../experiments/bench_v2.py` | 基线测量：经 `adb shell curl` 发 `req2_<tag>_128.json`，解析服务端 `timings`，算 `steps = predicted_n − draft_n_accepted`、`ms_per_step`，写 JSONL；1 次预热 + 3 次交错重复。 |
| `../experiments/bench_baseline.py` | v1 基线脚本，逻辑类似但字段少 steps/ms_per_step；最终数据不用它。 |
| `../experiments/measure_ttft_v2.py` | 流式 TTFT：`Popen` 起手机内 `curl -sN`，逐行读 SSE，首个非空 content 打时间戳；2 次重复写 `ttft_v2.jsonl`。 |
| `../experiments/measure_ttft.py` | v1 TTFT 脚本，首块判定问题导致 `"\n\n"` 被计入；已弃用。 |
| `../experiments/analyze_v2.py` | ① 基线汇总：读 `baseline_v2.jsonl` 与 `ttft_v2.jsonl`，中位数出 `summary_baseline_v2.csv`；② profile 分析：用硬编码的 `(prompt_ms, steps)` 将 trace 在 `t0+prompt_ms` 处切分，按 `CATS` 归类求和，算每步 ms 与 KV 几何，写 `profile_breakdown.csv`/`attention_scaling.csv`；③ 画 fig1–4。换一次 profile 需同步改 `PROF` 字典。 |
| `../experiments/make_prompts_v2.py` | 复现 v2 六档提示与三种请求 JSON（依赖上游 `bench/kv_first_pressure_bench.py` 的 `SECTION_PARAS`）。 |
| `../experiments/project_qsa.py` | 计算稀疏 FA 的 KV 读量、3.3 ms 下界、16K/32K 提速与 64K/128K 外推，生成 `improvement_qsa_projection.csv`。 |
| `../experiments/v057_build_cmake.patch` | 仅移除 v73/v75 skel 以缩短构建；`-DGGML_OPENCL=OFF` 等在命令行传入。 |

---

## 6. 测量原理速查

| 测什么 | 怎么测 | 计时边界 | 局限 |
|---|---|---|---|
| Prefill 时间 | `llama-server` 在 prompt 前向前后打墙钟，返回 `prompt_ms` | 服务端进程内；含 tokenize 后的模型 prefill、MoE 读盘、DSP 执行 | 只给出总时间，不分解 |
| Decode 时间 | `llama-server` 在生成循环前后打墙钟，返回 `predicted_ms`；除以 `predicted_n − accepted` 得每 verify 步 | 含草稿生成 + 目标验证 + MoE I/O + 采样 | 总时间；首请求含专家池切换的约 1 s |
| TTFT | 手机内 `curl -N` 流式，Python 记录首个非空 content 到达时间减 `t0` | 沙箱到手机接口全过程 | 含 adb 启动 0.1–0.2 s；只测 1K–4K |
| DSP 算子耗时 | HTP 在 `proc_op_req` 前后读 QTimer，微秒差值返回主机写入文件 | DSP 算子执行内部 | 不含 host/UFS/队列；profile 会拖慢整体 |
| 阶段归因 | 按算子名归类求和（MoE/FA/QSA/GDN/Hadamard/Dense） | decode 段（`t0+prompt_ms` 之后）除以 verify 步数 | 边界约 ±ms；verify 宽度变化给 MoE/Dense 带来 ±10–15% 波动 |
| MoE 读盘/槽位 | 运行时日志的 `pread_wall/pmgmt/bytes/interval_ms/span` | CPU 侧每层 `pread` 与 `process_ns` | verify 步在日志中标记为 `prefill #... tok=6`；按 `span` 归一 |

---

## 7. 复现命令速参

```bash
# 1) 手机上启动基线服务（1K-8K）
CTX_SIZE=8192 sh /data/local/tmp/mobiinfer/run_qwen4_server.sh

# 2) 发请求（在手机内核执行）
adb shell "curl -s --max-time 300 http://127.0.0.1:8080/completion \
  -H 'Content-Type: application/json' \
  -d @/data/local/tmp/mobiinfer/req2_4k_128.json"

# 3) 采 TTFT
python3 ../experiments/measure_ttft_v2.py 1k 2k 4k

# 4) 起 profile 服务并抓 trace
CTX_SIZE=8192 GGML_HEXAGON_PROFILE=1 \
  LLAMA_Q4_DSP_PROFILE_PATH=/data/local/tmp/mobiinfer/prof_4k.txt \
  sh /data/local/tmp/mobiinfer/run_qwen4_server.sh
adb shell "curl -s ... -d @/data/local/tmp/mobiinfer/req2_4k_32.json"
adb pull /data/local/tmp/mobiinfer/prof_4k.txt ../results/

# 5) 分析
python3 ../experiments/analyze_v2.py
python3 ../experiments/project_qsa.py
```

---

## 8. 已知局限与注意事项

1. **单设备单会话**：只在一台 SM8975 上测，绝对 tok/s 会随温度/系统负载波动；用多次中位数和交错重复缓解，未做跨设备验证。
2. **Profile 与基线口径不同**：profile 会拖慢墙钟，绝对值不能与基线混用；DSP 时间是相对拆解，且 1K–16K 的 profile 请求是 v1 提示（token 数 976/2024/4124/15834），32K 是 v2（33727）；注意 `analyze_v2.py` 的 `PROF` 与 `dims` 需按实际请求改。
3. **DSP 时间 ≠ 墙钟**：DSP 合计比稳态步长少约 22–26 ms，是 host 侧专家 I/O、槽位管理、CPU 调度、采样、队列等待；MoE 部分用日志补到了 `pread_wall/pmgmt` 级，但没有 CPU 函数级火焰图。
4. **KV 类型不同**：1K–8K 用 F16，16K/32K 用 Q8_0（App 在 >8K 的策略）。Q8 已把 KV 字节减半；若 F16 跑 32K，Attention 时间会更大。跨长度看 `ms/step` 的变化含量化差异，这里只保证与 App 行为一致。
5. **TTFT 只测 1K/2K/4K**：任务要求的三档；8K 以上只有 `prompt_ms`（约 9.9/22.4/66.5 s），没有外部流式 TTFT。
6. **改进收益是测算而非实现**：32K 的 12.1 ms/步、+15.7% 基于“2K 实测 2.31 ms + 1 ms gather”的保守下界；64K/128K 是线性外推，未计入更高压力下带宽进一步下降与 QSA top-k 自身增长，实际需实现稀疏 FA 后用相同方法复测。
7. **首步专家池切换**：每个请求第一次 decode 约有 0.9–1.0 s 的 `pmgmt`，长请求中它被步数摊薄，短请求/TTFT 中占比明显；这不是上下文增长导致的掉速。

---

## E11–E14 后续实验（2026-12-23）：稀疏 FA 严格 A/B 与投机验证策略

> 本章记录第二轮 QDC 会话（新开手机、重新推送 24 GB 模型，SHA256 44/44 一致）上的补充实验。
> 原始数据：`../results/followup_2026-12-23/`；脚本：`../experiments/`（`ab_kernel.py`、`spec_sweep.py`、`ab_ddtree.py`、`ab_adapt.py`、`check_text.py`）。

### E11 稀疏 FA 内核的固定宽度 A/B

- **目的**：验证上一轮“FA 算子 15.5→8.6 ms”的收益能否在端到端稳定兑现，并排除自适应草稿宽度与设备负载的干扰。
- **方法**：同一 host 二进制；只替换手机上的 `libggml-htp-v85.so`：旧版（基线）/ 新版（HMX FA 多行 mask 稀疏压缩失败时内核内逐行重试，≤8 行）。
  启动参数固定：`CTX_SIZE=34048 CTK=q8_0 CTV=q8_0`，`LLAMA_Q4_QSA_ROW_FA=0`（图不改），并显式关闭自适应：`LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0`、`SPEC_DRAFT_N_MAX=5`，使每步验证固定为 6 行。
  旧/新交错 2 轮；每轮先 1 次预热，再发 1 次 128-token 请求记录 timings 与输出 md5；同时记录 `/proc/loadavg`。
- **2K 对照**：同一 A/B 在 2K 输入（`n_kv<2048`，QSA 不触发 top-k 稀疏）跑一遍，验证两版内核在该路径上输出是否逐字节一致。
- **结果**：
  - 32K：旧 94.3 / 95.4 ms/步；新 101.5 / 88.9 ms/步，差异在噪声内；设备 load≈48，prefill 波动于 370–640 tok/s。
  - 输出：旧始终 md5 `004f…`（521 字符，draft_n=228）；新始终 `b56f…`（526 字符，draft_n=231）；首个分歧在第 400 字符（"two themes" vs "two recurring texts"）。
  - 2K：新旧输出 md5 完全一致。→ 差异只在稀疏路径，是浮点归约顺序被 greedy 放大的单 token 翻转，不是数据损坏。
- **结论**：机制有效但端到端收益不显著；不再作为主改进方向。此实验也说明：仅凭算子级 profile 的改善不能直接推断端到端提速。

### E12 投机解码宽度 `n_max` 扫描（4K）

- **目的**：验证“加大链式草稿宽度能否提高每步产出”。
- **方法**：`LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0`，`SPEC_DRAFT_N_MAX` 取 3/4/5/6/8；每档 1 次预热 + 2 次 128-token 请求；记录 `steps = predicted_n − accepted`、`tokens_per_step = 128/steps`、`ms_per_step = predicted_ms/steps`。
- **结果**：每步产出 2.17–2.29（几乎不随 n_max 增加），而每步耗时在 n_max≥6 后由 ~83 ms 跳到 154 / 197 ms（验证行数超过 6 后 HTP 快路径失效/窗口规划改变）。
- **结论**：链式宽度不能超过 5；要靠每步产出提升必须改变验证形状（树状验证）。

### E13 DDTree 树状验证对照（4K / 16K / 32K）

- **目的**：在相同 6–8 个验证行预算下，把链式草稿改为“多分支树”，测试能否提高每步接受的草稿数。
- **方法**：引擎已有 `--spec-ddtree`（`LLAMA_SPEC_DDTREE=1`），本轮通过 `EXTRA_ARGS="--spec-ddtree"` 与 `SPEC_DRAFT_N_MAX=8` 启用；自适应关闭；链式 n5 为对照。
  - 4K：DDTree n5 / n8 各 1 次预热 + 2 次重复。
  - 16K 与 32K：交错 A/B，每轮依次跑链式 n5、DDTree n8，各 1 次预热 + 1 次测量，重复 2–3 轮。
  - 32K App 默认（`LLAMA_SPEC_ADAPTIVE` 不设、IO 自适应默认）：重复 2 轮对照。
  - 日志记录：`ddtree calls / chain_fastpath / tree_steps / avg_nodes / branch_wins` 与 `draft acceptance`。
- **结果**（每步 tokens / 接受率 / 每步 ms / Decode tok/s，取中位数或区间）：
  - 4K：链式 2.25 / 25% / 84 ms / 26.9；DDTree n8 2.78 / 37% / 86–99 ms / 28–32。
  - 16K：链式 2.03 / 21% / 91 ms / 22.4；DDTree n8 2.00 / 21% / 88 ms / 22.8（持平）。
  - 32K 自适应关：链式 2.67 / 35% / 89.7 ms / 29.7（三轮 30.9、29.7、23.2）；DDTree n8 **4.00 / 62% / 97.6 ms / 41.0**（三轮 40.7、41.0、41.4）。
  - 32K App 默认（仅 io-adaptive）：链式 93.0 ms / 28.7；DDTree 98.1 ms / **40.8**。
  - 32K DDTree 日志：`ddtree calls=62, chain_fastpath=40 (64.5%), tree_steps=22, branch_wins=6`，接受 96/154。
- **结论**：32K 上 DDTree 用少量额外步耗把每步产出从 2.67 提到 4.0，Decode 提升约 38–42%，且在关闭/默认 io-adaptive 下都成立；16K 无收益，4K 小幅收益。DDTree 改变生成序列（探索不同分支），需在应用层视为解码策略变化并做质量评测。

### E14 数据归档

- `../results/followup_2026-12-23/ab_kernel_results.jsonl`：E11 的 32K/2K 原始行；
- `../results/followup_2026-12-23/sweep_4k_ddtree.jsonl`：E13 的 4K DDTree 行；
- `../results/followup_2026-12-23/ab_ddtree_32k.jsonl`、`ab_ddtree_16k.jsonl`、`ab_adapt_32k.jsonl`：E13 的 16K/32K 交错 A/B 原始行；
- `../results/followup_2026-12-23/ddtree_summary.csv`：E12/E13 汇总表；
- `../results/integrity/sha256_session3.txt`：第二轮会话手机端 44 个文件 SHA256 校验；
- `../results/followup_2026-12-23/PROGRESS.md`：本轮实验记录与命令。
- 运行脚本变更：`../experiments/run_qwen4_server.sh` 末尾支持 `${EXTRA_ARGS:-}` 透传（用于 `--spec-ddtree`），默认无影响。

### E14b 补测：接受率自适应草稿宽度（`LLAMA_SPEC_ADAPTIVE=1`）

- **目的**：补上 §7.2 中缺失的“真正按接受率收缩/扩张草稿宽度”的对照。§7.2 的“App 默认”只开 io-adaptive；`params.adaptive` 默认为 false，需 `LLAMA_SPEC_ADAPTIVE=1` 才启用。
- **方法**：`ab_adaptwidth.py` 固定 `n_max=5`，四种配置交错各 2 轮，32K（`CTX_SIZE=34048`）与 4K（8192）各跑一遍：
  - `chain_n5_io`：io-adaptive 默认、宽度自适应关（对照）；
  - `chain_n5_adw`：`LLAMA_SPEC_ADAPTIVE=1`（io-adaptive 仍默认开）；
  - `chain_n5_adw_ioff`：`LLAMA_SPEC_ADAPTIVE=1 LLAMA_SPEC_IO_ADAPTIVE=0`；
  - `ddtree_n8_adw`：`n_max=8 --spec-ddtree LLAMA_SPEC_ADAPTIVE=1`。
- **日志确认**：`chain_n5_adw` 启动日志出现 `adaptive spec enabled: n_min=3, n_base=5, n_max_cap=5, p_min_base=0.00, p_min_low=0.25, p_min_ext=0.40`；`io-adaptive plans=51 avg_k=3.61` 说明 32K 下平均草稿数 3.6、步数 53（对照 47），即确实在收缩。
- **结果**（2 轮中位）：
  - 32K：`chain_n5_io` 2.72 tok/step / 36.0% / 95.4 ms / **28.6 tok/s**；`chain_n5_adw` 2.42 / 45.5% / **81.6 ms** / **29.6 tok/s**（+3.4%）；`adw_ioff` 2.51 / 46.1% / 105.0 ms / 25.1（两轮 82.4 与 127.6 波动大）；`ddtree_n8_adw` 4.00 / 62.3% / 100.3 ms / **39.9 tok/s**（相对 28.6 为 +39%）。
  - 4K：`chain_n5_io` 2.27 / 26.4% / 84.3 ms / 26.9；`chain_n5_adw` 2.25 / 38.6% / **73.6 ms** / **30.6 tok/s**（+13.7%）；`adw_ioff` 2.13 / 35.2% / 85.6 ms / 24.9；`ddtree_n8_adw` 2.33 / 37.8% / 78.5 ms / 29.7（与宽度自适应单独开持平）。
- **解释**：宽度自适应在低接受率时把每步草稿从 5 收缩到 3–4，接受率提高但每步产出不增；省的是验证行成本（32K 每步 −14 ms 左右，具体受负载波动），在 4K 上效果更明显（+13.7%），32K 受 Attention 固定成本摊薄只剩小收益；与 DDTree 正交，但 DDTree 收益更大。
- **数据**：`../results/followup_2026-12-23/ab_adaptwidth_32k.jsonl`、`ab_adaptwidth_4k.jsonl`、`adaptwidth_summary.csv`；脚本 `../experiments/ab_adaptwidth.py`。
