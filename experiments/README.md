# 复现说明

本仓库的测量脚本通过 `adb shell curl` 在手机内部访问 `http://127.0.0.1:8080`，因此需要：

- 一台已 root、可执行 adb 的 Android 手机（实验设备为 SM8975，16 GB RAM，Android 17，Hexagon v85）；
- 已编译的 MobiInfer v0.5.7 `llama-server` / `llama-tokenize` 与 Hexagon v85 DSP 库；
- 手机上的模型与专家包（不随仓库分发，校验清单见 `results/integrity/`）。

## 1. 构建（x86_64 交叉编译）

```bash
git clone https://github.com/IPADS-SAI/Mobiinfer-Android.git
cd Mobiinfer-Android && git checkout v0.5.7   # versionCode 25, commit 9e44f47
cp docs/backend/snapdragon/CMakeUserPresets.json .
git apply /path/to/v057_build_cmake.patch      # 只构建 v79/v81/v85（省时间）

docker run --rm -e LANG=C.UTF-8 -e LC_ALL=C.UTF-8 \
  -v "$PWD:/workspace" -w /workspace --platform linux/amd64 \
  ghcr.io/snapdragon-toolchain/arm64-android:v0.8 \
  bash -c "cmake --preset arm64-android-snapdragon-release -B /workspace/build-snapdragon \
    -DGGML_OPENCL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_ANDROID_SERVER=ON && \
    cmake --build /workspace/build-snapdragon -j 16 --target llama-cli llama-server llama-tokenize llama-completion"
```

要点：
- 工具链必须用 v0.8（Hexagon SDK 6.7），v0.7（SDK 6.6）无法编译 v85 的 HVX intrinsic；
- 关闭 OpenCL（v0.5.7 的 OpenCL 源与 NDK r29 不兼容，且 Qwen4 走 HTP）；
- 本实验未修改引擎源码，全部计时来自引擎自带 profiling 与 MoE 日志。

把 `build-snapdragon/bin/{llama-cli,llama-server,llama-tokenize,llama-completion}`、`build-snapdragon/bin/lib*.so` 及 `build-snapdragon/ggml/src/ggml-hexagon/libggml-htp-v{79,81,85}.so` 放到手机 `/data/local/tmp/mobiinfer/pkg/{bin,lib}`，并确保 `bin/` 与 `lib/` 可执行权限。

## 2. 模型准备

模型来源：ModelScope `fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q2k`。需要的文件：

```text
models/qwen4-les-hexagon.gguf                    13,217,573,408 B
models/Qwen4-35B-A3B-Dflash2-Q4_0.gguf             328,298,720 B
models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf      489,748,896 B
experts-htp-tiled/layer_000.bin ... layer_039.bin  40 × 264,241,152 B
experts-htp-tiled/manifest.json                     310,690 B
```

放到手机 `/data/local/tmp/mobiinfer/qwen4-q2k/`，可用 `sha256sum` 对照 `results/integrity/SHA256SUMS` 验证（44/44 一致）。

## 3. 启动服务与推送请求

```bash
# 手机端启动脚本（可从本仓库 experiments/run_qwen4_server.sh 复制到手机）
cp experiments/run_qwen4_server.sh /data/local/tmp/mobiinfer/
# 1K-8K：-c 8192 + F16 KV
CTX_SIZE=8192 sh /data/local/tmp/mobiinfer/run_qwen4_server.sh
# 16K：-c 32768 + Q8_0 KV
CTX_SIZE=32768 CTK=q8_0 CTV=q8_0 sh /data/local/tmp/mobiinfer/run_qwen4_server.sh
# 32K：-c 34048 + Q8_0 KV
CTX_SIZE=34048 CTK=q8_0 CTV=q8_0 sh /data/local/tmp/mobiinfer/run_qwen4_server.sh
```

把 `results/prompts/req2_*.json` 推到手机 `/data/local/tmp/mobiinfer/`（脚本默认远端目录，可用 `DEVICE_DIR` 覆盖）。

## 4. 基准与首字延迟

```bash
# 如果使用 SSH 隧道转发的 adb，可把 QADB 设成完整的 adb 命令
export QADB="adb -H 127.0.0.1 -P 5037"       # 或自己的 adb 封装路径
python3 experiments/bench_v2.py 1k 2k 4k 8k 16k 32k
python3 experiments/measure_ttft_v2.py 1k 2k 4k
```

- `bench_v2.py` 每个 tag 先发一次 `rep=-1` 预热（不计入汇总），再多次重复；`REPS` 环境变量可改重复次数（默认 3）。
- 结果追加写入 `results/baseline_v2.jsonl` 和 `results/ttft_v2.jsonl`；如果重复实验，先备份或清空旧输出。

## 5. 逐算子 profile

对应 `experiments/run_qwen4_server.sh` 的 profile 模式：

```bash
CTX_SIZE=8192 GGML_HEXAGON_PROFILE=1 \
  LLAMA_Q4_DSP_PROFILE_PATH=/data/local/tmp/mobiinfer/prof_4k.txt \
  sh /data/local/tmp/mobiinfer/run_qwen4_server.sh
adb shell "curl -s --max-time 300 http://127.0.0.1:8080/completion \
  -H 'Content-Type: application/json' -d @/data/local/tmp/mobiinfer/req2_4k_32.json"
adb pull /data/local/tmp/mobiinfer/prof_4k.txt results/traces/
```

五档 profile 请求（与 `analyze_v2.py` 中 `PROF` 字典对应）：

| tag | prompt tokens | prompt_ms（切点） | verify 步数 | KV 类型 | n_kv |
|---|---:|---:|---:|---|---:|
| 1k | 976 | 2482.3 | 17 | F16 | 1024 |
| 2k | 2024 | 3623.2 | 10 | F16 | 2048 |
| 4k | 4124 | 6585.5 | 13 | F16 | 4352 |
| 16k | 15834 | 22016.5 | 20 | Q8_0 | 15872 |
| 32k | 33727 | 83894.8 | 16 | Q8_0 | 33792 |

> 1k–16k profile 使用的是 v1 提示长度（976/2024/4124/15834 tokens），32k 是 v2 的 33727 tokens。若换请求重跑，需同步更新 `PROF` 字典与 `dims`。

## 6. 分析

```bash
python3 experiments/analyze_v2.py     # 生成 summary/profile/attention CSV 与 results/figures/*.png
python3 experiments/project_qsa.py    # 生成 improvement_qsa_projection.csv
```

`analyze_v2.py` 会读取 `results/prof_*.txt`，若只有压缩版则自动读取同目录下的 `.txt.gz`。生成的 CSV 与图会覆盖 `results/` 下同名文件。

## 依赖

```bash
pip install -r experiments/requirements.txt
```

- Python 3.9+
- `matplotlib`（分析和画图）
- `adb`（Android platform-tools）

## 7. 后续实验脚本（2026-12-23）

以下脚本均使用环境变量 `QADB`（adb 命令，如 `adb -H 127.0.0.1 -P 5037`）、`DEVICE_DIR`（默认 `/data/local/tmp/mobiinfer`）、`RESULTS_DIR`（默认 `results/followup_2026-12-23`），以及 `run_qwen4_server.sh` 的 `EXTRA_ARGS` 透传（如 `--spec-ddtree`）。

- `spec_sweep.py <ctx_tag> <ctx_size> <reps> nmax|ddtree|adapt`：链式宽度扫描与 DDTree 对照；`nmax` 用法 `python3 experiments/spec_sweep.py 4k 8192 2 nmax`。
- `ab_ddtree.py <ctx_tag> <ctx_size> <reps>`：链式 n5 与 DDTree n8 交错 A/B（自适应关闭）。
- `ab_adapt.py <reps>`：32K 下 App 默认自适应模式（开）的链式 n5 vs DDTree n8 对照。
- `ab_kernel.py <ctx_tag> <ctx_size> <reps>`：旧/新 v85 内核对 A/B；需环境变量 `OLD_SKEL`、`NEW_SKEL` 指向两份 `libggml-htp-v85.so`。
- `check_text.py`：抓取 32K 下新旧内核的输出文本并保存，用于定位分歧字符。

数据：`results/followup_2026-12-23/`（原始 jsonl、`ddtree_summary.csv`、`PROGRESS.md`）。
- `ab_adaptwidth.py <ctx_tag> <ctx_size> <reps>`：`LLAMA_SPEC_ADAPTIVE=1` 宽度自适应 vs io-only 对照（4 组配置交错）；数据 `results/followup_2026-12-23/adaptwidth_summary.csv`。
