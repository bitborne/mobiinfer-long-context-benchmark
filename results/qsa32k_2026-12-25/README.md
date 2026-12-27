# 第 9 次实验：QSA 32K+ 整 mask 常驻（PR #567，2026-12-25，SM8850 / HTP v81）

本轮把「QSA 稀疏 attention mask 在 32K+ 下的多段（multi-stripe）压缩」改成「整张 mask 一次 DMA 常驻 stripe scratch，扫描后按单 stripe 走 HVX `vgather` 快路径」，并在仿真器（v75/v79/v81/v85）与 SM8850 真机（v81）上验证。上游 PR **#567 已被 squash-merge 进 `dev`**（合并提交 `75f69856`，2026-12-26 11:37 UTC）；维护者在 Nubia P0110（SM8750 / HTP v79）上补测 33,792 KV 场景约 **−12%**。

- 代码基线：上游 `IPADS-SAI/Mobiinfer-Android` `dev` `fd1041a1`（2026-12-25）；PR base `18010b3`；分支 `perf/qsa-32k-mask-retention`，提交 `3034dd73`（主改动）+ `d195cb26`（review 跟进）；上游合并前又合入 `dev` 并补了测试（`b006a990`、`918da58a`），最终 squash 为 `75f69856`。
- 本仓库归档补丁：
  - [`qsa-retain-mask-32k.patch`](qsa-retain-mask-32k.patch)：PR 分支完整 diff（3 files，+352/−7；`flash-attn-ops.c` +44/−6、`test-fa-sparse-dma-sim.c` +307、`run-fa-sparse-dma-sim-test.sh` +1/−1）。
  - [`qsa-retain-mask.patch`](qsa-retain-mask.patch)：12-25 14:21 初版（仅 `flash-attn-ops.c`，用于本轮真机 A/B 与 profile 的 v81 库）。
  - 上游 PR 说明：[`PR_DESCRIPTION.md`](PR_DESCRIPTION.md)。
- 本轮结论：机制成立（v81 仿真 32K mask 扫描+压缩 **154,032 vs 710,517 pcycles，约 4.6×**；真机目标 FA **4.06→3.77 ms/步，−7.1%**，输出 md5 18/18 一致）；因为上游 `dev` 的 FA 已降到约 4 ms/步（总步约 98 ms），端到端可解释上限约 **0.3 ms/步（0.3%）**，9 轮配对点估计 −5.2% 但 95% CI 跨 0，不能声称已测出 >1% 的端到端提速。

## 一、设备、开关与换库总表

| 项目 | 本轮设置 |
|---|---|
| 设备 / DSP skel | Qualcomm **SM8850**（16 GB），Hexagon **v81**；QDC 会话 `sa1149708` |
| 模型 | Qwen4-35B-A3B Q2_K（同前 44 文件包）+ DFlash2 Q4_0 草稿 |
| 服务器环境变量 | `CTX_SIZE=34048 CTK=q8_0 CTV=q8_0 SPEC_DRAFT_N_MAX=5 LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0` |
| 固定 6 行 verify 的原因 | `dev` 上 io-adaptive 会按置信度/IO 改变 verify batch 形状，同一请求文本不保证一致；关掉后每步恒为 6 行、贪心输出可复现 |
| 请求 | `req2_32k_128.json`（33,727 prompt token，128 输出，temp 0，seed 42）；16K/4K 对照用 `req2_16k_128.json` / `req2_4k_128.json` |
| host 库 | 未换（stock `libllama.so`） |
| DSP 库（32K A/B 与 profile） | stock `libggml-htp-v81.so` md5 `90ae52c3…` vs 初版补丁库 md5 `3e4a1217…`（`libggml-htp-v81-patched.so`） |
| 轮次 | 32K **9 轮**交错（r0–r6、r8、r9；r7 试 governor 时中止并排除）；16K/4K 各 1 轮 sanity；profile 另跑 1 次 32K（4K warmup） |
| 代码改动 | `hmx_flash_attn_ext()` 传给 mask 扫描的 scratch 仍为 `k_tile_bytes * (pipeline ? 2 : 1)`；`fa_scan_compact_sparse_runs()` 新增 `full_row_stride = align128(nek1*2)`，当 `nek1 > max_stripe_cols`、stride 不超 2-D DMA 行上限且 `full_row_stride <= stripe_scratch_bytes / n_rows_q`（除法避免 32 位 `size_t` 乘法回绕）时：整张 mask 一次 DMA 并等待，按 stripe 原地扫描，Pass 2 视作单 stripe 交给 `vgather`；稠密 bailout 的块分类延迟到 `fa_emit_dense_blocks_from_stripe()` 一次完成；`defer_single_stripe_dense` 也覆盖 `retain_full_mask`。无 VTCM layout、ABI、选中位置或数学变化；放不下时退回原多段路径 |

> **版本说明**：真机 A/B 与 profile 用的是 14:21 初版库（`3e4a1217…`，+37/−5）；review 后的最终版（23:50 重编，v81 md5 `7f893d83…`）多了 Pass 1 仅 bitmap `vmax` 快路径、bailout 延迟分类与 `size_t` 除法检查，并补齐回归测试；下文「回归测试」表的 pcycles 是最终版。

## 二、Hexagon 仿真

### 2.1 最终版回归测试（`test-fa-sparse-dma-sim.c` 第 [4] 段，Qwen4 M=6 / D=256 layout）

`FA_SIM_MODE=parity`，`multistripe_mask_retention()` 覆盖单 stripe 边界、多 stripe 边界、32K 保留、奇数宽度、稠密 bailout、强制 legacy（300,000 B scratch），并对全部压缩结果逐元素比对（活跃 mask 用位置相关有限 fp16 bias，不用二元 `{0, -inf}`）。全部 `mism=0`、retained 路径 `mask_dma_descs==1`。

| 用例 | nek1（v81/v85 / v75/v79） | mask DMA（B） | v75 pcycles | v79 pcycles | v81 pcycles | v85 pcycles |
|---|---:|---:|---:|---:|---:|---:|
| single-stripe-edge | 32000 / 32448 | 384,000 / 389,376 | 149,772 | 199,696 | 149,229 | 149,457 |
| multi-stripe-edge | 32064 / 32512 | 384,768 / 390,144 | 150,948 | 201,264 | 148,746 | 148,980 |
| 32K-33792-retain | 33792 | 405,504 | 154,437 | 205,916 | **154,032** | 154,272 |
| 32K-34048-retain | 34048 | 408,576 | 155,745 | 207,660 | 155,337 | 155,580 |
| 32K-33793-odd | 33793 | 405,516 | 152,439 | 203,252 | 152,265 | 152,526 |
| 32K-33792-dense | 33792（全列活跃 bailout） | 405,504 | 84,801 | 113,068 | 80,001 | 80,226 |
| 32K-33792-legacy | 33792（强制 300 KB） | 811,008 | 711,279 | 948,372 | **710,517** | 725,337 |

> 表注：pcycles 覆盖整个 `fa_scan_compact_sparse_runs()` 调用（含仿真 stub 的 DMA copy 模型）。retained 路径 v81 约 154k vs legacy 约 711k（**4.6×**）；32K 时 mask DMA 从 811,008 B（两遍）降到 405,504 B（一遍）。完整输出见 [`sim/sim_parity_v75_v79_v81_v85.log`](sim/sim_parity_v75_v79_v81_v85.log)、[`sim/sim_compact_v81.log`](sim/sim_compact_v81.log) 与 [`sim/sim_parity.rc`](sim/sim_parity.rc)。

### 2.2 独立仿真原型（合并前，D=256、M=6、Bc=1600，约 710 runs 的真实 QSA mask 分布）

| KV | 上游 mask pass cycles（v81） | 保留 + vgather（v81） | 变化 |
|---:|---:|---:|---:|
| 16128 | 98,820 | 97,434 | −1.4%（走原路径） |
| 32000 | 148,107 | 146,034 | −1.4% |
| 32064 | 682,998 | 210,624 | **−69.2%** |
| 33792 | 721,779 | 219,312 | **−69.6%** |
| 34048 | 728,682 | 221,097 | **−69.7%** |
| 65536 | 926,010 | 348,429 | −62.4% |

> 表注：原型在 34048 时 mask DMA 从 817,152 B / 4 descriptors 降到 408,576 B / 2 descriptors，300+ 个 mask word 逐位一致。这张表说明机制上限；最终入库版本的回归数据以 §2.1 为准。

## 三、真机 32K 交错 A/B（9 轮）

协议：每轮重启 server 换 stock / 补丁库（先后交替），同提示；每臂 1 次 warmup（`rep=-1`）再 1 次 128-token 正式请求。`ms_per_step = predicted_ms / (predicted_n − draft_n_accepted)`，全部 32 步、接受 96/150、输出 `content_md5 = c59a5a0c…`（18/18 次请求一致）。

| 轮次 | stock ms/步 | 补丁 ms/步 | 差值 |
|---|---:|---:|---:|
| r0 | 97.64 | 100.52 | +2.88 |
| r1 | 110.16 | 86.80 | −23.36 |
| r2 | 111.81 | 107.28 | −4.53 |
| r3 | 97.17 | 94.86 | −2.31 |
| r4 | 113.23 | 95.41 | −17.82 |
| r5 | 101.90 | 97.15 | −4.75 |
| r6 | 88.01 | 87.35 | −0.66 |
| r8 | 98.23 | 98.16 | −0.07 |
| r9 | 98.27 | 100.90 | +2.63 |

- 均值 stock **101.82** → 补丁 **96.49 ms/步**；配对均值 **−5.33 ms（−5.24%）**，中位数 −2.31 ms，**7/9 轮更快**。
- 配对 sd 9.16 ms，se 3.05 ms，95% CI **[−12.37, +1.71]**，t=−1.75：设备时钟/热波动（88–113 ms）下**不显著**；结合 profile 的 −0.29 ms/步，不能把 −5.2% 当作已证明的端到端收益。
- **r7 说明**：尝试 `performance` governor + max DDR/LLCC，预填因热保护暂停涨到 127–161 s，只跑完一臂就中止；该轮不计入统计，governor 已恢复 `walt`（日志仍保留在 `logs/sw_qsa_32k_{stock,ours}_r7.log`）。
- **cache_prompt 诊断（`ab_cache.jsonl`，12-25 14:53–15:10，共 12 行）**：试探请求开 `cache_prompt` 复用 32K prefill 缓存时，warmup 后第一轮只重算 1024 token（`prompt_n=1024`），测量口径与正式 A/B 不同；15:10 手动终止，**未用于任何结论**。日志 `logs/sw_qc_32k_{stock,ours}_r0.log` 与记录原样保留。

### 16K / 4K sanity（各 1 轮，确认未触碰单 stripe 路径）

| 上下文 | stock ms/步 | 补丁 ms/步 | 步数 / 接受 | 输出 md5 |
|---|---:|---:|---|---|
| 16K（`CTX=16896`） | 86.92 | 86.98 | 64 / 64 | 两侧均 `6e3e1655…` |
| 4K（`CTX=8192`） | 84.41 | 85.42 | 59 / 69 | 两侧均 `77e07d9b…` |

## 四、真机 32K profile（`GGML_HEXAGON_PROFILE=1`，机制核对）

30 个 decode 图 × 10 个 256 维目标 `FLASH_ATTN_EXT` 层 = 300 次调用：

| 指标 | stock | 补丁 | 变化 |
|---|---:|---:|---:|
| 单次 FA 均值 | 0.406 ms | 0.377 ms | −7.1% |
| 单次 FA 中位数 | 0.410 ms | 0.380 ms | −7.3% |
| 10 层目标 FA 合计 / 步 | **4.06 ms** | **3.77 ms** | **−0.29 ms（−7.1%）** |
| 全图 DSP 时间 / 步 | 66.8 ms | 66.9 ms | 不变 |
| 目标 FA 占全图 | 6.08% | 5.63% | −7.4% |

> 表注：prefill 目标 FA 290 次调用合计 7.1 s vs 7.2 s——预填每子块 1024 行，不满足保留条件，路径不变。profile 文件：[`prof_prof9_stock.txt.gz`](prof_prof9_stock.txt.gz)、[`prof_prof9_ours.txt.gz`](prof_prof9_ours.txt.gz)（`ours` 的 gzip trailer 拉取时被截断，需容错解压；内容仍含 126 图 / 300 次大 decode FA 调用，覆盖度与 stock 相同）。

## 五、五架构编译与 ELF 审计（最终 PR 版本）

容器 `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`，preset `arm64-android-snapdragon-release`，`-DGGML_OPENCL=OFF`：

| skel | md5 |
|---|---|
| `libggml-htp-v73.so` | `f0819fbe9be39ffaa84a394e3dda33b6` |
| `libggml-htp-v75.so` | `2a0bee22c0a62b280149a5e0a8d07c74` |
| `libggml-htp-v79.so` | `465d42b9503ffe6724bde9da953b419a` |
| `libggml-htp-v81.so` | `7f893d831a041ca541e4b568324cea17` |
| `libggml-htp-v85.so` | `5749c61edb14d44976a3ade71c16990d` |

- `audit-htp-safety.py --src-dir ggml/src/ggml-hexagon`：**0 ERROR**，`flash-attn-ops.c` 无 finding（日志 [`sim/audit_src.log`](sim/audit_src.log)）。
- `audit-htp-safety.py --elf` 五个 `.so`：各架构 1192–1195 个函数，**0 ERROR(s), 0 WARN(s)**（[`sim/audit_elf.log`](sim/audit_elf.log)）。
- 构建日志与 md5：[`sim/build_htp5_v2.log`](sim/build_htp5_v2.log)、[`sim/build_cfg5.log`](sim/build_cfg5.log)、[`sim/md5_5arch.txt`](sim/md5_5arch.txt)。

## 六、上游 PR 结果与维护者验证

- #567 合并前维护者 review 肯定了核心逻辑与“只报算子级、不夸大端到端”的口径，提了 4 条小建议（Pass 1 fastpath、32 位 `size_t` 溢出检查、活 key/奇数/dense 用例、v75 `-mhmx`），已在 `d195cb26` 全部落实。
- 合并前维护者将分支 rebase/merge 到最新 `dev`（`b006a990`），按 dev 改过的 stripe 上限判定（只有 `nek1 > max_stripe_cols` 才把上限下对齐到 `Bc` 倍数，边界为精确 32768/32769）补了测试（`918da58a`），然后 squash-merge 为 **`75f69856`**（4 commits、3 files、+377/−7）。
- 维护者另在 **Nubia P0110（SM8750 / HTP v79）** 用 host 程序对比 dev vs PR DSP 库：A/B/B/A 与 B/A/A/B 各 105 个 shape/mask 输出哈希一致，最大误差 0.000122；33,792 KV、6 query、2048 selected 合成场景单次运行中位数 **696.4→613.9 µs / 692.3→612.3 µs（约 −12%）**；32,768 变化 <1%。

## 七、文件清单

| 文件 | 说明 |
|---|---|
| [`README.md`](README.md) | 本说明 |
| [`PR_DESCRIPTION.md`](PR_DESCRIPTION.md) | 上游 PR 正文（英文模板） |
| [`qsa-retain-mask-32k.patch`](qsa-retain-mask-32k.patch) | 最终 PR 分支补丁（3 files，+352/−7） |
| [`upstream-merged-pr567.patch`](upstream-merged-pr567.patch) | 上游 squash-merge 后的提交 `75f69856` 完整 diff（含维护者按新 dev 补的测试，最终 3 files +377/−7） |
| [`qsa-retain-mask.patch`](qsa-retain-mask.patch) | 初版补丁（真机 A/B 使用） |
| [`ab_qsa.jsonl`](ab_qsa.jsonl) | 32K/16K/4K A/B 全部行（含 warmup `rep=-1`） |
| [`ab_summary.csv`](ab_summary.csv) | 由 `analyze_ab.py` 生成的汇总与配对统计 |
| [`ab_cache.jsonl`](ab_cache.jsonl) | cache_prompt 诊断（中止，未用于结论） |
| [`logs/`](logs/) | 29 份服务端日志：32K 全部轮（含 r7）、16K/4K、qc 诊断、smoke4k、det4k、prof9 |
| [`requests/`](requests/) | cache_prompt 诊断用的三份 `req2_*_cache.json` 请求 |
| [`prof_prof9_stock.txt.gz`](prof_prof9_stock.txt.gz) / [`prof_prof9_ours.txt.gz`](prof_prof9_ours.txt.gz) | 32K 算子 profile |
| [`libggml-htp-v81-stock.so`](libggml-htp-v81-stock.so) / [`libggml-htp-v81-patched.so`](libggml-htp-v81-patched.so) | 真机 A/B 用的 v81 库 |
| [`libs_meta.json`](libs_meta.json) | 上述两库 md5 |
| [`ab_qsa.py`](ab_qsa.py) / [`ab_cache.py`](ab_cache.py) / [`lib9.py`](lib9.py) / [`prof9.py`](prof9.py) | A/B、cache 诊断、设备控制与 profile 采集脚本 |
| [`run_qwen4_server.sh`](run_qwen4_server.sh) | 本轮启服务脚本 |
| [`analyze_ab.py`](analyze_ab.py) | 复核 A/B 统计 |
| [`sim/`](sim/) | 四架构仿真日志与 CSV（`sim_results.csv`、`parse_sim.py`）、初版/最终五架构构建日志、ELF 审计与 md5 |

## 八、说明与局限

- **不跨设备比绝对值**：本轮是 SM8850/v81，与之前 SM8975/v85 的绝对 ms/步不可直接比较；结论只来自同会话交错 A/B 与同图 profile。
- **端到端幅度**：目标 FA 只占全图约 6%，单步理论收益约 0.3%；9 轮 A/B 点估计 −5.2% 受时钟/热噪声主导（CI 含 0），只能表述为“方向一致、机制确认、幅度未显著”。
- **r7 与 cache 诊断**都不是正式结果，但原始记录完整保留，避免遗漏实验尝试。
- **补丁版本差异**：真机数据对应初版（+37/−5）；review 后最终版的额外改动（Pass 1 fastpath / 溢出检查 / bailout 延迟分类）只有仿真与五架构构建证据，未再上真机；维护者的 v79 验证针对合并后的最终版。
