# QSA Group-B mask retention 原型：真机验证（2026-12-28，SM8850 / HTP v81）

对应实验记录第 11 次（2026-12-28，QDC `sa1154857`，SM8850 / 16 GB / Hexagon v81）。
基线：上游 `dev` `cd0cd3ca`（2026-12-27 01:08 +0800），已含 #567（`75f69856`）。
原型源码补丁见 [`patch/qsa-groupb-retention-v2.patch`](patch/qsa-groupb-retention-v2.patch)
（前一天的 sim 原型见 [`../qsa64k_2026-12-27/`](../qsa64k_2026-12-27/)）。

## 结论摘要（TL;DR）

- **数值一致性已修好**：第一版原型（v1）在真机上把 `max_stripe_cols` 从 28,672 推到 32,256，
  改变了 prefill 的 run/chunk 划分和浮点累加顺序，32K 输出 md5 与 stock 不同（`550551b0` vs `f6f72ba3`，
  SPEC_OFF；开草稿时 `c59a5a0c` vs `855ca236`）。v2 把「保留窗口容量」与「stripe 列上限」拆成两个参数，
  恢复与 stock 相同的 chunk 网格后，**32K 输出 md5 与 stock 完全一致**（SPEC_OFF 与开草稿两套都一致），
  4K / 16K 也一致。
- **真机端到端收益 ≈ 0**：冷却后 32K prefill 两轮交替配对为 `66,622.7 vs 67,044.6 ms`（−0.63%）与
  `66,984.6 vs 66,961.4 ms`（−0.03%），平均 −223 ms（−0.33%），在噪声量级；16K 为 −0.6%（同样噪声），
  4K 为 +2%（噪声）。**op 级 profile 也显示 32K prefill 的 FA 总时间无变化**（5.96 s，+0.36%）。
- **原因**：sim 里 8× 的 mask 扫描+压实其实主要来自 sim 的 DMA copy 模型（按字节计周期），
  真机上 32K prefill 的 mask 段在 FA 总时间（5.96 s / 73.5 s）中占比本来就极小，
  retain + vgather 省下的时间测不出来。
- **建议**：不建议按「性能优化」提 PR；若要提交，只能是 2 MiB `vgather` 寻址守卫作为防御性修复
  （当前 dev 的最大地址 1.83 MiB 未触发；只有扩窗到 Group-B 后 49K+ 才会踩到）。

## 设备与构建

- 设备：QDC `sa1154857`（SM8850，serial `64cbf771`，Android / Hexagon v81，VTCM 7.5 MiB）
- 模型与配置同第 9 次（SM8850 QSA 32K 验证）：Qwen4-35B-A3B Q2_K + DFlash 草稿，
  `req2_32k_128.json`（33,727 prompt tokens，128 输出），`CTX_SIZE=34048 CTK=q8_0 CTV=q8_0
  SPEC_DRAFT_N_MAX=5`，`LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0`；热保护保持默认开启。
- 构建（`cd0cd3ca`，`arm64-android-snapdragon-release`）：
  - `llama-server` md5 `4c2cddec102372d50681ceccf3520359`
  - stock `libggml-htp-v81.so` md5 `4e5ee226903f0156231a6014b17f1112`
  - v1 原型（弃用）`libggml-htp-v81.so` md5 `e221bcbb8930d9631af011bf7a61b1f3`
  - v2 原型（final）`libggml-htp-v81.so` md5 `f7474d31f6f9ac19e2679cc15ee20e98`

## 代码改动（v1 → v2）

v2 在 v1 基础上仅多一个参数拆分（`flash-attn-ops.c` +28/−2，sim 测试 +106）：

- `fa_scan_compact_sparse_runs()` 新增 `stripe_cols_cap_bytes`：`max_stripe_cols` 仍由历史
  `2*k_tile` 上限推导（`scan_scratch_default`），保证与 stock 的 stripe/run/chunk 划分一致；
  只有 `retain_full_mask` 容量判定与 `use_vgather` 的可用字节上限用扩大的
  `scan_scratch_bytes = max(2*k_tile, off_k_fp16[0] - off_k_tiles[0])`。
- `vg_in_window` 2 MiB 守卫不变（v81 实测 `Q6_vgather_ARMVw` 只能寻址低 2 MiB）。

## 真机实验过程

### 1. 首次尝试（v1）：发现 32K 输出与 stock 不一致

| 设置 | stock | ours (v1) |
|---|---|---|
| SPEC_OFF=1 32K | `f6f72ba3`（604 chars） | `550551b0`（501 chars） |
| 开草稿 32K | `855ca236`（73/258 接受） | `c59a5a0c`（97/148 接受） |

4K 时两臂一致（`77e07d9b`），差异只在 32K prefill（`nek1 >= 24576` 的 QSA sparse 子块路径）。
定位：v1 把 `max_stripe_cols` 从 28,672 变到 32,256（`(4,612,096/16)/2` 推导后按 `Bc=896` 对齐），
stripe 边界改了 → 跨边界 run 切法、`gap_bridge` 邻接与 chunk 累积不同 → 浮点累加顺序变化 → 贪心 token 翻转。
**修复（v2）后 32K 两套设置的 md5 都与 stock 完全一致**（`f6f72ba3` / `855ca236`，接受数也相同 73/258），
说明 retain + vgather 压实本身在真机上是 bit-exact 的（与 sim 一致）。

### 2. 热保护干扰与冷却协议

默认开启的 `[thermal-guard]` 在连续 32K 请求下会触发 `status=3 (SEVERE)` 暂停
（每个 1024-token 检查点 2–4 s，最多累计 28 s），直接污染 `prompt_ms`；
首次 5 轮连跑（`ab2_*`）即因此作废（`paused` 分别 9.0/9.0/28.0/14.0 s）。
后续改为「每臂一次请求 + 臂间 120–150 s 静置冷却」，并逐条核对日志无 `thermal-guard` 暂停。

### 3. 冷却后的干净对照（v2）

| 上下文 | stock `prompt_ms` | ours v2 `prompt_ms` | 差 | md5 |
|---|---:|---:|---:|---|
| 32K 配对 1（ours先→stock后） | 67,044.6 | 66,622.7 | −421.9 ms（−0.63%） | 一致 `855ca236` |
| 32K 配对 2（stock先→ours后） | 66,984.6 | 66,961.4 | −23.2 ms（−0.03%） | 一致 `855ca236` |
| 32K SPEC_OFF（单点，09:05/09:10） | 68,177.1 | 66,537.2 | −1,639.9 ms | 一致 `f6f72ba3` |
| 16K | 29,583.0 | 29,396.2 | −186.8 ms（−0.63%） | 一致 `6e3e1655` |
| 4K | 7,120.1 | 7,275.9 | +155.8 ms（+2.2%） | 一致 `77e07d9b` |

16K/4K 不经过 QSA sparse 子块（`nek1 < 24576`，16K 走 `fa_scan_active_blocks` 的 dense 路径），
两处 ±0.6–2% 的差异即测量噪声，也说明 32K 的 −0.3% 在噪声内。
更早的非冷却 data（stock 68.1–69.0 s、v1 之前 68.3/69.0 s）与 v2 的 66.5–67.0 s 之间有约 −1.5% 的系统差，
但无法与温度漂移区分，故不作为结论。

### 4. 32K prefill profile（`GGML_HEXAGON_PROFILE=1`，4K warmup + 32K 请求）

两个 profile 共 184k / 183k 行（ours 文件尾部截断 ~700 行，容错解压后 prefill 部分完整）。
`FLASH_ATTN_EXT`（256/128 维）按 prefill 的 1024-token ubatch 汇总：

| 区间 | stock | ours | 差 |
|---|---:|---:|---:|
| 32K prefill FA，`kv < 24576`（对比区） | 3,123.1 ms | 3,135.7 ms | +0.40% |
| 32K prefill FA，`kv >= 24576`（sparse 区） | 2,837.9 ms | 2,848.1 ms | +0.36% |
| decode FA（kv 33792/34048，q=6） | 84.6 / 85.9 ms | 85.0 / 85.0 ms | 持平 |
| 32K 请求 FA 总计 / 总时长 | 7.63 s / 73.5 s | 7.65 s / 73.7 s | 持平 |

per-kv-batch 曲线两条几乎重合（逐点差 ±4 ms，正负交替），**没有可归因于 retain+vgather 的下降**。
这与「mask 扫描+压实」在真机 FA 中占比极小（sim 的 8× 主要被 DMA stub 模型放大）一致。

## 仿真与构建回归（v2）

- 四架构 sim（`FA_SIM_MODE=parity`，v75/v79/v81/v85）全部 PASS，[5] 段 `mism=0`：
  - 33792：v75 2,011,236→246,825（8.15×，vg）、v79 2,681,648→329,100（8.15×）、
    v81 2,003,319→246,906（8.11×）、v85 2,055,198→247,833（8.29×）
  - 49152：v75/v79 7.47×（vg）、v81/v85 1.13×（L1）；57344–98304 1.15–1.23×（L1）
- 五架构 skel 编译（`build5`，v73/v75/v79/v81/v85）通过；`audit-htp-safety.py`
  `--src-dir` 0 ERROR、`--elf` 0 ERROR / 0 WARN；md5 见 [`sim/md5_5arch.txt`](sim/md5_5arch.txt)。

## 文件清单

| 路径 | 内容 |
|---|---|
| [`patch/qsa-groupb-retention-v2.patch`](patch/qsa-groupb-retention-v2.patch) | 最终补丁（相对 `cd0cd3ca`，2 files +134/−11，含 sim [5] 段） |
| [`patch/qsa-groupb-retention-v1.patch`](patch/qsa-groupb-retention-v1.patch) | 首版原型（仅存档，真机 32K 数值不一致） |
| [`device/ab_groupb.jsonl`](device/ab_groupb.jsonl) | 全部真机请求记录（4K/16K/32K、v1/v2、热污染轮、冷却对照） |
| [`device/ab_summary.csv`](device/ab_summary.csv) | 汇总表：prompt_ms、thermal paused、有效时间、md5、接受数 |
| [`device/logs/`](device/logs/) | 20 份服务端日志（含 `[thermal-guard]` 暂停记录） |
| [`device/prof_prof2_stock.txt.gz`](device/prof_prof2_stock.txt.gz) · [`prof_prof2_ours.txt.gz`](device/prof_prof2_ours.txt.gz) | 32K prefill profile（ours 尾部截断） |
| [`device/ana_prof2.py`](device/ana_prof2.py) · [`device/analyze2.py`](device/analyze2.py) | profile / A/B 分析脚本 |
| [`device/scripts/`](device/scripts/) | 真机脚本（`lib64.py`、`one64.py`、`ab64.py`、`ab2.py`、`diag64.py`、`prof2.py`） |
| [`sim/`](sim/) | v2 四架构 parity 日志、五架构 build5 配置/构建日志、audit 日志、md5 |

## 结论

1. 原型的正确性与数值 bit-exact 已闭环（v2）；sim 的四架构 8× 也成立。
2. 但**真机 32K prefill 未测到收益**（端到端 −0.3% 噪声、op 级 FA 时间持平）。
   原因：32K prefill 中 mask 扫描+压实占比极小（sim 的 DMA stub 把它放大了）。
3. 建议不做性能 PR；如需向上游反馈，可单独提 2 MiB `vgather` 寻址守卫的防御性修复
   （附带实测：`Q6_vgather_ARMVw` 目标 ≥2 MiB 写零、源 ≥2 MiB 触发 VMEM 0x26）。
