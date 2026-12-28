# 第 12 次记录：PR #736 — `ub<=1024` `block_topk` 融合恢复与 DDR 直读索引（SM8850 / `dev e2557ef1`）

- **上游 PR**：<https://github.com/IPADS-SAI/Mobiinfer-Android/pull/736>
- **上游基线**：`IPADS-SAI/Mobiinfer-Android` `dev` @ `e2557ef1`（`v0.5.13`）
- **真机环境**：Qualcomm **SM8850**（`64cbf771`，HTP **v81**，7.5 MiB VTCM），Qwen4-35B-A3B Q2_K + `DFlash2`（`n_max=5`），`q8_0` KV，默认 `ub=1024`
- **构建选项**：`arm64-android-snapdragon-release` + `-DGGML_OPENCL=OFF -DLLAMA_BUILD_ANDROID_SERVER=ON`（`dev e2557ef1` 上 `ggml-opencl.cpp:7784` 存在既有未声明符号编译错误）

## 1. 根因

1. `src/models/qwen4exp-qsa.cpp` 中 `k_blk_topk_max_rows = 512` 在默认 `ub=1024` 时会沿 batch 维切片并插入 `CONCAT`，阻断 `HTP_TOP_K_MASK_BLOCK_PICK` 融合。
2. 仅把 `k_blk_topk_max_rows` 提高到 `1024`（v1 补丁）仍不够：第 5 个算子 `GET_ROWS(cand_cells, pick_idx)` 的 `src1 = [2051, 1024]` I32（`8,400,896 B ≈ 8.01 MiB`）超过 SM8850 的 `7.5 MiB` VTCM，`htp_kparams_solve_repeat_get_rows` 返回失败后被 `ggml-backend-sched` 踢回 CPU，依然拆断融合。

## 2. 补丁演进（`patch/`）

| 版本 | 文件 | 说明 |
|---|---|---|
| `block-pick-ub1024.patch` (v1) | 3 文件 | `k_blk_topk_max_rows: 512 → 1024` + `off_scratch` 移至偏移 `0` + 融合单测；真机验证仍因 `pick_idx` 超 VTCM 退回 CPU |
| `block-pick-ub1024-v2.patch` (v2) | 5 文件 | 在 `htp-kparams-attn.cpp` + `get-rows-ops.c` 增加连续非 extended `SAMETYPE` `GET_ROWS` 的 DDR 直读索引（`vtcm_size = 0`）；**本轮 SM8850 ABBA 与五架构 ELF 审计基于 v2** |
| `block-pick-ub1024-v3.patch` (v3) | 4 文件 (`+36/-13`) | 回退与本优化无直接关系的 `top-k-mask-ops.h` `off_scratch` 3 行重排（SM8850 原生 `cd0cd3ca` `ub=512` 已实测 `off_scratch` 在 `2.004–2.742 MiB` 跑 1,890 次零 `0x26` 故障） |
| `block-pick-ub1024-v4.patch` (v4) | 5 文件 (`+242/-13`) | 将 `vtcm_size = 0` DDR 直读条件收紧到 `qsa_block_pick_idx` + `I32` + `ne00=1` + `HTP_FUSE_TOP_K_MASK` 开启，并补齐 9 组 host 契约测试与五架构 `A4d` `hexagon-sim` 测试 |
| `pr736-followup-tighten-and-tests.patch` | 3 文件 | v3 → v4 增量补丁（用于直接合入 PR #736） |

## 3. SM8850 真机结果（冷却协议，零 `[thermal-guard]` 非 0 暂停）

详见 `device/ab_e2557ef_summary.csv` 与 `device/logs/`：

| 上下文 | `stock` `prompt_ms` | `ours (v2)` `prompt_ms` | 净变化 | 加速比 | 备注 |
|---|---:|---:|---:|---:|---|
| 4K (4,090 tok) | 7,243.5 ms (564.6 t/s) | 6,743.4 ms (606.5 t/s) | −500.1 ms (−6.90%) | 1.074× | `pread` 6,634 vs 6,800 ms |
| 16K (15,983 tok) | 29,313.9 ms (545.2 t/s) | 22,977.1 ms (695.6 t/s) | −6,336.8 ms (−21.62%) | 1.276× | `pread` 8,104 vs 7,207 ms |
| 32K ABBA r0 (33,727 tok) | 66,846.8 ms (504.5 t/s) | 54,370.5 ms (620.3 t/s) | −12,476.3 ms (−18.66%) | 1.229× | `temp` 29.7→58.7 / 30.8→62.9°C，`pread` 7,220 vs 7,144 ms |
| 32K ABBA r1 (33,727 tok) | 67,270.2 ms (501.4 t/s) | 54,481.2 ms (619.1 t/s) | −12,789.0 ms (−19.01%) | 1.235× | `temp` 32.0→61.4 / 31.6→62.9°C |
| **32K ABBA 均值** | **67,058.5 ms** | **54,425.8 ms** | **−12,632.7 ms (−18.84%)** | **1.232×** | `wall_s` 72.94 → 59.77 s；`ms_per_step` 92.7–97.6 ms |

- 32K 两组重复各自输出 `md5` 稳定（`stock`: `855ca2367ef4`，`ours`: `fe17ca5c8ed0`）；`ours` 准确召回 `CAL-0001 = 92` 及主题摘要。
- 4K/16K/32K 上 `stock` 与 `ours` 输出 `md5` 不同，同会话 `ub=512` 原生 `cd0cd3ca` 开关 `HTP_TOP_K_MASK_BLOCK_PICK` 时也出现同类 `md5` 差异（`sw_ub512_notkm.log` vs `sw_ub512_fused.log`），指向既有 `BLOCK_PICK` 融合与未融合 `ARGSORT` 的 tie-break/顺序差异。
- `sw_ab_e255_4k_stock_r0.log` 为 0 字节（首轮启动竞态），已补跑 `sw_ab_e255_4k_stock_r1.log` 并纳入汇总。

## 4. 测试与审计（`sim/`）

- `top_k_mask_fusion_v4.log`（`devcloud0` host，`-Wall -Wextra -Werror`）：**`test-top-k-mask-fusion: PASS (0 failure(s))`**（含 `bp_prefill_m1024_32k_f16_rows` 与全部 9 组 `ddr_src1_*` 契约用例）。
- `top_k_mask_sim_v3.log`（`hexagon-sim -mv81`，回退 `top-k-mask-ops.h` 后重跑）：**`test-top-k-mask-sim: PASS (0 failure(s))`**（18/18）。
- `get_rows_transpose_sim_v4_5arch.log`（`v73/v75/v79/v81/v85`）：**5/5 架构全部 `PASS`**（含 `A4d` 全部 8 组 `sametype_ddr_src1` 用例）。
- 五架构 `libggml-htp-v*.so` ELF 安全审计（v2 构建）：`0 ERROR(s), 0 WARN(s)`。

## 5. 后续方向

- 32K 尾部 `compact_mask` ubatch（`n_tps=959`, `s_len=224`）及 64K–256K 预填充仍受 `s_step <= 16` + `CONCAT` 阻断 `BLOCK_PICK` 融合影响（约余 1.31 s at 32K）。
- `get_rows_thread_bulk4` 在 `ne11 < n_hvx` 时退化为低线程/单线程且标量直读未缓存 VTCM。
- 实机日志 `[moe-ssd] adaptive-lookahead-summary` 验证 `#592` 缺陷：`pf_pub=1546 pf_used=887 pf_wasted=583 (pf_hit=57.4%)`，全程 `down=0`。
