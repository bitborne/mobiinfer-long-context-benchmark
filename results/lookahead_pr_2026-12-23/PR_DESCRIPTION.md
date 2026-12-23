# PR: moe: do not disable lookahead prefetch on a small unique-share

## 一句话

自适应 lookahead 控制器用 `pf_used / unique_experts < 1.5%` 判断“预取可省”，但深度 K 的预取器结构上最多只能覆盖 `K / unique_per_layer` 的 unique 专家（Qwen4 Q2_K W=236/K=4 约 29 unique/层 → 上限 ~13.8%，实测 ~1%），于是它在预取命中率 35–56% 的情况下把深度 4→0，此后大多不再恢复。本 PR 引入 `pf_saved_pct = pf_used / (pf_used + demand_misses)` 作为“预取实际替掉的 miss 占比”，并把它作为关闭预取的前置条件。

## 改动位置

- `src/llama-moe-adaptive-prefetch.h`
  - 新增 `zero_pf_saved_cap_pct = 3.0` 配置项（`pf_used / (pf_used + demand_misses)`，%）；
  - 计算 `pf_saved_pct`，并存入 `adaptive_lookahead_decision::win_pf_saved_pct`；
  - `pf_dispensable` 从
    `pub == 0 || pf_hit < 35 || pf_share < 1.5`
    改为
    `pub == 0 || (pf_saved_pct < 3 && (pf_hit < 35 || pf_share < 1.5))`
- `src/llama-moe-slot.cpp`
  - 降档日志加打印 `pf_saved=%.1f%%`，便于真机核对判据。
- `tests/test-moe-adaptive-prefetch.cpp`
  - 新增回归测试 `test_useful_prefetch_not_disabled_by_small_unique_share`（设备实测形态：unique=1200, misses=42, pub=40, used=14，要求 12 步内保持 depth=4 且不降档）；
  - 把原先把“低 pf_share 但高 pf_hit”样本断言降到 0 的夹具，改成真正空闲的预取器（`pf_used=0`，saved=0）后再断言 4→0，语义不变。

## 为什么改

### 判据的结构性问题

深度 4 的预取器每层只占 4 个槽位，每层约 29 个 unique 专家，所以 `pf_used/unique` 的结构上限约 4/29≈13.8%，实测只有 ~1%，`< 1.5%` 的分支几乎必然触发，与预取是否有用无关。设备日志（Qwen4-35B-A3B Q2_K，SM8975，W=236/K=4，40 层，n_max=5，`LLAMA_MOE_LOG_EVERY_STEP=1`）里的降档点（每次都是 `reason=warm_self_sufficient`）：

```
32K: hit=95.2% self=94.2% pf_hit=55.6% res=75.0%  → depth 4→0   (窗口内 pf_saved ≈ 17.7%)
16K: hit=94.8% self=93.5% pf_hit=53.1% res=75.0%  → depth 4→0   (≈ 20.0%)
4K : hit=95.2% self=94.3% pf_hit=55.8% res=75.0%  → depth 4→0   (≈ 17.0%)
```

降档后 `pfread/pfpub` 掉到接近 0（32K 每步 0.4 次），专家 miss 全部退回同步读取；由于降档后 miss 率长期低于 `up_from_zero_miss_pct=8`，控制器基本不再回升。补丁版在同样条件下保持 depth 4，32K 每步 `pfread=13.3`，miss 27.3→17.4，`pmgmt`（槽位安装等待）11.1→7.3 ms。

### 修完的真机 A/B（stock v0.5.7 vs 本补丁的 libllama.so）

同一台设备、同一提示词、`n_max=5` 链式投机、`LLAMA_Q4_QSA_ROW_FA=0`，stock 与补丁库交错各跑 3 组（4K/32K）、2 组（16K），每次先 warmup 再测：

| 上下文 | 版本 | ms/步 | decode tok/s | 步数 | 输出 md5 |
|---|---:|---:|---:|---:|---|
| 32K | stock | 81.94 (81.47/82.01/82.34) | 32.55 | 48 | `004f6ce8…` |
| 32K | 本补丁 | **79.32** (79.12/79.21/79.62) | **33.62** (+3.3%) | 48 | `004f6ce8…` |
| 4K | stock | 71.89 (70.77/72.24/72.67) | 32.38 | 55 | `72901548…` |
| 4K | 本补丁 | **70.16** (70.35/70.05/70.09) | **33.17** (+2.4%) | 55 | `72901548…` |
| 16K | stock | 78.77 (78.69/78.84) | — | 54–62 | 两次不同 |
| 16K | 本补丁 | 74.61 (74.15/75.06) | — | 57 | `8f813fb4…` |

- 32K 与 4K 的 3 组配对全部是补丁版更快，且**接受率、每步 token 数、输出 md5 完全一致**（投机行为未受影响）。
- 16K 两次测试接受率不同（0.285 vs 0.262），ms/步 仍更快但不可直接归因，仅供参考。
- 补丁版日志中 `adaptive-lookahead: depth` 转换次数：32K/4K/16K 全部 0 次（深度 4 全程保持）；stock 版每次 3–5 次（4→0→4→0）。
- 32K 每步 MoE 日志对比（末尾 48 步均值）：miss 27.3→17.4，pmgmt 11.1→7.3 ms；4K：miss 27.5→23.0，pmgmt 11.0→9.7 ms。

补丁版降档逻辑验证：中间版本用 10% 阈值时 4K 仍会在 `pf_saved≈9.3%` 处降档，所以最终把 `zero_pf_saved_cap_pct` 定为 3%（空闲预取器的实测值为 0–5%）。

## 验证

- 主机单测：`g++ -std=c++17 -O1 -I src -I ggml/include -I include -I common -I . tests/test-moe-adaptive-prefetch.cpp -o /tmp/t -lpthread && /tmp/t` → `ALL test-moe-adaptive-prefetch checks PASSED`。
- Android 交叉编译（`ghcr.io/snapdragon-toolchain/arm64-android:v0.8`，Hexagon SDK 6.7）：`cmake --build build-pr --target llama-server` 成功；真机 A/B 用的就是这两个产物的 md5（`libllama.so 893d66df…`，`libllama-common.so cc2066b5…`）。

## 说明 / 可选保守方案

- 改动的是默认策略（`LLAMA_MOE_LOOKAHEAD_ADAPTIVE` 默认 true 不变）。若维护者希望保守，可把 `zero_pf_saved_cap_pct` 读 env 并默认 10.0，或默认 0 关闭该分支。
- 测试文件里 `test_phase_b_demand_gate_concurrency_and_unwind` 有一个既有的时序敏感断言，多次运行偶发失败，与本次改动无关。

## 复现命令

```bash
# 构建（v0.8 镜像，Hexagon SDK 6.7）
docker run --rm -v <repo>:/workspace -w /workspace --platform linux/amd64 \
  ghcr.io/snapdragon-toolchain/arm64-android:v0.8 \
  bash -c "cmake --preset arm64-android-snapdragon-release -B build-pr \
    -DGGML_OPENCL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_ANDROID_SERVER=ON && \
    cmake --build build-pr -j16 --target llama-server"
# 主机单测
g++ -std=c++17 -O1 -I src -I ggml/include -I include -I common -I . \
  tests/test-moe-adaptive-prefetch.cpp -o /tmp/t -lpthread && /tmp/t
# 真机 A/B：把带补丁的 libllama.so / libllama-common.so 交替拷入 pkg/lib，
# 每次重启 llama-server，发 req2_{4k,32k}_128.json，比较 predicted_ms/steps、
# decode_tps、draft acceptance 与 content md5，并 grep "adaptive-lookahead: depth"。
```

## 附件

同目录下：`adaptive-lookahead-saved-share.patch`（`git format-patch` 格式，单个 commit）、`libllama.so` / `libllama-common.so`（带补丁的 Android arm64 产物）、`ab_data/`（`ab_final_{4k,32k,16k}.jsonl`、`ab_final_v2.jsonl` 及 `sw_fin_*.log`）。
