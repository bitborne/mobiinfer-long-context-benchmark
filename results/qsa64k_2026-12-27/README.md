# 第 10 次探索：QSA 64K+ prefill 深化（Group-B 暂存 + vgather 2 MiB 守卫，2026-12-26/27，仿真）

本轮是 PR #567 合并后的离线深化探索（`hexagon-sim`，未连真机）。目标：在 #567 的基础上扩大 mask 暂存窗口，评估 32K–128K prefill / 长 decode 的收益；过程中定位了 v81 `vgather` 的 2 MiB VTCM 地址限制，并在原型中加了守卫。

- 基线：上游 `dev` `cd0cd3ca`（2026-12-27 01:08）；#567 合并提交 `75f69856`。
- 原型补丁：[`qsa-groupb-retention.patch`](qsa-groupb-retention.patch)（`flash-attn-ops.c` +19/−1，`test-fa-sparse-dma-sim.c` +91/−2）。
- 详细探索笔记：[`qsa64k_followup_notes.md`](qsa64k_followup_notes.md)；2 MiB 根因证据：[`vgather_2mib_evidence.md`](vgather_2mib_evidence.md)。
- **状态：仅仿真；未做五架构编译/ELF 审计，未上真机。**

## 1. #567 的覆盖范围（为什么还有空间）

`hmx_flash_attn_ext()` 传给 `fa_scan_compact_sparse_runs()` 的仍是 `scan_scratch_bytes = k_tile_bytes * (pipeline ? 2 : 1)`；`retain_full_mask` 要求 `align128(2*nek1) ≤ scan_scratch_bytes / n_rows_q`。Qwen4（D=256, G=8, Hkv=2）布局：

| 路径 | 架构 | Br / Bc | k_tile | 当前 scratch | 当前可保留最大 nek1 |
|---|---|---:|---:|---:|---:|
| decode M=6 | v81/v85（7.5 MiB） | 8 / 1600 | 819,200 | 1,638,400 | ~136K（128K 可，256K 不可） |
| decode M=6 | v79/v75（4 MiB） | 8 / 832 | 425,984 | 851,968 | ~70K（64K 可，128K 不可） |
| prefill M=16 | v81/v85 | 48 / 896（6 HVX）或 64 / 768（8 HVX） | 458,752 | 917,504 | **~28K（32K+ 未命中）** |
| prefill M=16 | v79/v75 | 32 / 576 | 294,912 | 589,824 | **~18K（24K+ 未命中）** |

> prefill 的 Br/Bc 是 host（`htp-kparams.cpp`，64 位 `size_t`）按 `qo_len=提示长度` 选的。在 32 位 DSP 上对大 `qo_len` 直接调 `hmx_fa_find_chunk_size()` 会因成本模型 32 位溢出选出 `Br=16896/Bc=3328`，测试里改为镜像 host 的取值（可作为小 bug 反馈上游）。

## 2. 方案：Group-B 暂存 + 2 MiB 守卫

Pass 1 扫描 + Pass 2 压实期间 Group-B（`k_tiles[0/1]`、`v_tiles[0/1]`、`s_tiles`、`p_tiles`、`row_bufs`，以及重叠的 Group-C `q_dma`）尚未使用，Group-A 保持不动：

```c
start = factx.vtcm_k_tiles[0];
len   = L.off_k_fp16[0] - L.off_k_tiles[0];
```

| 路径 | 架构 | 当前 scratch | Group-B 窗口 |
|---|---|---:|---:|
| decode M=6 | v81/v85 | 1,638,400 | 4,136,448 |
| decode M=6 | v79/v75 | 851,968 | 2,144,768 |
| prefill M=16 | v81/v85 | 917,504 | 4,612,096 |
| prefill M=16 | v79/v75 | 589,824 | 2,371,584 |

补丁改动（2 处）：

1. `hmx_flash_attn_ext()`：`scan_scratch_bytes = max(2*k_tile_bytes, L.off_k_fp16[0] - L.off_k_tiles[0])`。
2. `fa_scan_compact_sparse_runs()`：给 `use_vgather` 增加 2 MiB 守卫
   `vg_in_window = (stripe_used_bytes + gather_scratch_bytes) <= vg_window`，其中
   `vg_window = ((vtcm_stripe_scratch & ~0x1FFFFF) + 0x200000) - vtcm_stripe_scratch`。
   越界时仍保留单遍 DMA 的整 mask，但压实走单段 L1；不会静默出错。

## 3. 根因：v81 `vgather` 只能寻址 VTCM 低 2 MiB

四组对照（v81，`M=16`，`D=256, G=8, Hkv=2`，上游 `dev` `da024ac1`；原始输出见 [`sim/vgather_2mib_probe_excerpts.txt`](sim/vgather_2mib_probe_excerpts.txt)）：

| 实验 | 结果 |
|---|---|
| 边界扫描（sbase=0） | 57344/61440/64512 正确；65408 `mism=74,112`、65535 `164,016`、65536 `166,848`；131072 抛 `VMEM address error 0x26`；同 mask 强制 L1 单段全 `mism=0` |
| scratch 平移（nek1=64512） | 偏移 0/8K/16K/24K 正确；偏移 32K 时首个 gather 目标槽 = `2,097,152`，`mism=165,120`；≥64K 抛 0x26 |
| 源/目标解耦 | 65536 且活跃仅在低半段（源 <2 MiB、目标 ≥2 MiB）仍 `mism=78,848`；64512 且仅高半段活跃（目标 <2 MiB）正确 ⇒ 目标越界即可致错 |
| 直接调 `fa_compact_mask_vgather_worker()` | `src 0, dst 4 KiB` 正常；`src≈2.2 MiB`（dst 4 KiB 或同 2 MiB 页）均抛 0x26；8×`PAGE_1M` 映射结果不变；`__rdcfg(__tcm_size)` = 8 MiB |

结论：**`Q6_vgather_ARMVw` 只能访问 VTCM `[0, 0x200000)`**；目标槽 ≥2 MiB 静默写零（错误掩码），源 ≥2 MiB 抛 0x26。这是指令/模型地址约束，不是算法、`Mu`/stride 或线程分块问题。

现有 #567 不会触发：其最大地址 `sbase + used + gather` 在 v81/v85 为 **≤1.83 MiB**、v79 为 **≤0.97 MiB**（见探索笔记 §6.2 的地址核算）。生产偏移 `sbase=221,184` 下，扩容后 vgather 上限约 **58,240** 列（`sbase + 16*stride + n_hvx*16*128 ≤ 2 MiB`）。

## 4. 生产 prefill layout 下的保留上限

| 架构 | 旧 `2*k_tile` 上限 | sbase | Group-B | 2 MiB vg 窗口 | 新 vgather 上限 | 新 L1 上限 |
|---|---:|---:|---:|---:|---:|---:|
| v81/v85 | 28,672 | 663,552 | 4,612,096 | 1,433,600 | **44,800** | 144,128 |
| v79/v75 | 18,432 | 442,368 | 2,371,584 | 1,654,784 | **51,712** | 74,112 |

> 旧窗口下 32K prefill（33,792）在 v81/v85 与 v79/v75 上都未 retained；新窗口下 v81/v85 32K 进 vgather，v79/v75 32K 与 48K 都进 vgather。

## 5. 结果（`FA_SIM_MODE=parity`，全部 PASS、`mism=0`）

pcycles 覆盖整个 `fa_scan_compact_sparse_runs()`，含仿真 stub DMA copy 模型：

| nek1 | v81 旧 → 新 | v85 旧 → 新 | v79 旧 → 新 | v75 旧 → 新 |
|---:|---|---|---|---|
| 33792 | 2,002,836 → **246,441（8.13×，vg）** | 2,054,682 → 247,113（8.31×） | 2,680,896 → **328,620（8.16×，vg）** | 2,010,672 → **246,465（8.16×，vg）** |
| 49152 | 2,315,853 → 2,050,317（1.13×，L1） | 1.13×（L1） | 3,117,836 → **416,404（7.49×，vg）** | 2,338,377 → **312,303（7.49×，vg）** |
| 57344 | 2,506,530 → 2,175,210（1.15×，L1） | 1.15×（L1） | 3,374,176 → 2,904,912（1.16×，L1） | 2,530,632 → 2,178,684（1.16×，L1） |
| 65536 | 2,618,544 → 2,252,712（1.16×，L1） | 1.16×（L1） | 3,510,236 → 3,006,880（1.17×，L1） | 2,632,677 → 2,255,160（1.17×，L1） |
| 98304 | 3,031,710 → 2,465,991（1.23×，L1） | 1.22×（L1） | 4,064,468 → 4,046,720（未保留） | 3,048,351 → 3,035,040（未保留） |

- 完整日志：[`sim/sim_parity_v75_v79_v81_v85.log`](sim/sim_parity_v75_v79_v81_v85.log)，CSV：[`sim/sim_results.csv`](sim/sim_results.csv)（由 `sim/parse_sim.py` 生成）。
- **守卫反向验证**：去掉 `vg_in_window` 后 `[5]` 在 `prefill-65536` 以 `Coprocessor VMEM address error 0x26` 中止（49152/57344 仍通过）。

## 6. 结论与未完成项

- 真正的新收益是 **32K prefill**（#567 漏掉的主场景）：v81/v85 8.1–8.3×、v79/v75 8.2×；v79/v75 48K 还有 7.5×。
- 49K+ 多数只能拿单遍 DMA + L1 单段的 1.1–1.2×；64K+ 的 8× 预期被 2 MiB 边界否决。
- 守卫本身是有价值的正确性兜底；可附带反馈上游“2 MiB 约束未文档化”与 DSP 32 位 `find_chunk_size` 溢出。
- **未完成**：五架构 skel 构建 + `audit-htp-safety.py`（src/ELF）；SM8850/SM8975 真机 prefill 32K/64K op 级 A/B；提交上游前需按最新 `dev` rebase。
- **后续（第 11 次，2026-12-28）**：已在 SM8850 真机完成验证（含 v2 数值修复、五架构构建/审计、四架构 sim 复跑与 profile）——真机 32K prefill 无实测收益，详见 [`../qsa64k_dev_2026-12-28/`](../qsa64k_dev_2026-12-28/)。

## 7. 文件

| 文件 | 说明 |
|---|---|
| [`README.md`](README.md) | 本说明 |
| [`qsa64k_followup_notes.md`](qsa64k_followup_notes.md) | 12-26/27 探索笔记（覆盖分析、2 MiB 根因、原型与修正） |
| [`qsa-groupb-retention.patch`](qsa-groupb-retention.patch) | 最终仿真原型补丁（基线 `cd0cd3ca`） |
| [`vgather_2mib_evidence.md`](vgather_2mib_evidence.md) | 2 MiB 限制证据整理（四组对照 + 生产偏移量化） |
| [`sim/sim_parity_v75_v79_v81_v85.log`](sim/sim_parity_v75_v79_v81_v85.log) | 四架构 parity 全量日志（本次重跑） |
| [`sim/vgather_2mib_probe_excerpts.txt`](sim/vgather_2mib_probe_excerpts.txt) | 12-26/27 探针原始输出摘录（从工作会话恢复） |
| [`sim/sim_results.csv`](sim/sim_results.csv) / [`sim/parse_sim.py`](sim/parse_sim.py) | 解析后的四架构五长度结果与解析脚本 |
