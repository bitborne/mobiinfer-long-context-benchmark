# QSA 64K+ prefill 深化探索：Group-B 暂存与 vgather 2 MiB 限制（2026-12-26/27，离线仿真）

本页对应实验记录的[第 10 次](sessions.html#s10)，是 PR #567 合并后的离线深化探索（**仅 hexagon-sim，未连真机**）。**核心结论：v81 的 `Q6_vgather_ARMVw` 只能访问 VTCM 最低 2 MiB——目标槽越界会静默写零、源越界抛 `VMEM address error 0x26`；这解释了 64K+ 异常，也是 #567 未触发的潜在约束。把 mask 暂存窗口从 `2*k_tile` 扩到闲置 Group-B 并加 2 MiB 守卫后，生产 prefill layout 下 32K prefill（33,792）mask 扫描+压实 2,002,836→246,441 pcycles（8.13×，v81），v79 49K 仍有 7.49×；但 49K+ 多数只有 1.1–1.2×（单遍 DMA + L1 单段压实），64K+ 的 8× 预期被 2 MiB 边界否决。原型只在仿真验证，尚未做五架构构建、ELF 审计与真机 A/B。**

## 一、#567 当前覆盖范围（为什么还有空间）

合并后的 #567 仍只把 `2*k_tile_bytes` 作为 mask 暂存窗口（`scan_scratch_bytes = factx.k_tile_bytes * (factx.pipeline ? 2 : 1)`）；`retain_full_mask` 要求 `align128(2*nek1) ≤ scan_scratch_bytes / n_rows_q`。按 Qwen4（`D=256, G=8, Hkv=2`）实际布局：

| 路径 | 架构 | Br / Bc | k_tile | 当前 scratch | 当前可保留最大 nek1 |
|---|---|---:|---:|---:|---:|
| decode M=6 | v81 / v85（7.5 MiB） | 8 / 1600 | 819,200 | 1,638,400 | ~136K（128K 可，256K 不可） |
| decode M=6 | v79 / v75（4 MiB） | 8 / 832 | 425,984 | 851,968 | ~70K（64K 可，128K 不可） |
| prefill 子块 M=16 | v81 / v85 | **48 / 896（6 HVX）或 64 / 768（8 HVX）** | 458,752 | 917,504 | **~28K（32K+ prefill 未命中）** |
| prefill 子块 M=16 | v79 / v75 | **32 / 576** | 294,912 | 589,824 | **~18K（24K+ prefill 未命中）** |

> 表注：prefill 的 Br/Bc 是 host 侧（`htp-kparams.cpp`，64 位 `size_t`）按 `qo_len = 提示长度` 选出的；在 32 位 DSP 上直接调 `hmx_fa_find_chunk_size()` 对大 `qo_len` 会因成本模型 32 位溢出选出 `Br=16896/Bc=3328`——原型测试镜像 host 的取值，不直接调该函数。这也是一个可反馈上游的小坑。

## 二、可扩大的暂存区：闲置 Group-B VTCM

在 Pass 1 扫描 + Pass 2 压实期间，Group-B 计算 scratch（`k_tiles[0/1]`、`v_tiles[0/1]`、`s_tiles`、`p_tiles`、`row_bufs`，以及重叠的 Group-C `q_dma`）尚未使用；Group-A（q/o/d tiles、`k_fp16`/`v_fp16` DMA staging、mask buffer、slopes/sinks、HMX scales）保持不动。取窗口：

```c
start = factx.vtcm_k_tiles[0];
len   = L.off_k_fp16[0] - L.off_k_tiles[0];   /* Group-B 结束处，Group-A2 不动 */
```

| 路径 | 架构 | 当前 scratch | Group-B 窗口 | 倍率 |
|---|---|---:|---:|---:|
| decode M=6 | v81 / v85 | 1,638,400 | 4,136,448 | 2.5× → 可保留 ~344K 列 |
| decode M=6 | v79 / v75 | 851,968 | 2,144,768 | 2.5× → 可保留 ~179K 列 |
| prefill M=16 | v81 / v85 | 917,504 | 4,612,096 | 5.0× → 可保留 ~144K 列 |
| prefill M=16 | v79 / v75 | 589,824 | 2,371,584 | 4.0× → 可保留 ~74K 列 |

无 VTCM layout、wire ABI 或数学变化。初版原型（`sbase=0`）在 48K/56K 上给出约 8.3× 总周期 / 11× HVX 周期，但 64K/128K 出现错掩码与 VMEM 异常，于是进入下一步定位。

## 三、根因：v81 `vgather` 只能访问 VTCM 最低 2 MiB

复现条件：上游 `dev` `da024ac1`（`flash-attn-ops.c` 与之后 `cd0cd3ca` 相同），仿真 v81，`M=16, D=256, G=8, Hkv=2, Bc=1408, sbase=221,184`（生产 layout）。四组对照互相印证（原始输出摘录见 [`sim/vgather_2mib_probe_excerpts.txt`](../results/qsa64k_2026-12-27/sim/vgather_2mib_probe_excerpts.txt)，完整推导见 [`results/qsa64k_2026-12-27/vgather_2mib_evidence.md`](../results/qsa64k_2026-12-27/vgather_2mib_evidence.md)）：

1. **边界扫描（sbase=0）**：nek1 57344/61440/64512 正常；65408 起 `mism=74,112`，65536 `mism=166,848`（= 行数×16，整表错）；131072 抛 `VMEM address error 0x26`。同一 mask 强制走「常驻 + L1 单段压实」则全部 `mism=0`。
2. **平移扫描（nek1=64512）**：scratch 起始地址平移 0/8K/16K/24K 正常；平移 32K 时第一个 gather 目标槽恰好落在 `2,097,152`，立即 `mism=165,120`；更大平移抛 0x26。
3. **源/目标解耦（nek1=65536，活跃列限定低半段）**：所有 gather 源 <2 MiB、仅目标槽 ≥2 MiB，仍 `mism=78,848` ⇒ **目标越界即可致错**；反向高半段活跃（源接近 2 MiB、目标 <2 MiB）正常。
4. **直接调用 `fa_compact_mask_vgather_worker()`**：`src=0,dst=4 KiB` 正常；`src≈2.2 MiB`（无论 dst 在 4 KiB 还是同 2 MiB 页）都抛 0x26；换 8×`PAGE_1M` 映射结果不变（不是页大小/TLB 假象）；`__rdcfg(__tcm_size)` 报 8 MiB（不是 VTCM 容量）。

**机制**：`Q6_vgather_ARMVw` 在此 v81 模型上只能寻址 VTCM `[0, 0x200000)`；目标槽 ≥2 MiB 时静默写零（错掩码），源 ≥2 MiB 时异常。现有 #567 的最大地址 `sbase+used+gather` 仅 ≤ **1.83 MiB（v81/v85）**、≤ **0.97 MiB（v79）**，所以从未触发；只有把 scratch 扩到 Group-B 才会踩到。

**生产偏移下 vgather 上限**：`sbase + 16*stride + n_hvx*16*128 ≤ 2 MiB` → 约 58,240 列；64K 以上只能走「单遍 DMA + L1 单段压实」（1.1–1.2×）。

## 四、最终原型：Group-B 窗口 + 2 MiB 守卫

基线 `dev` `cd0cd3ca`（2026-12-27 01:08）；补丁 [`qsa-groupb-retention.patch`](../results/qsa64k_2026-12-27/qsa-groupb-retention.patch)（`flash-attn-ops.c` +19/−1，`test-fa-sparse-dma-sim.c` +91/−2）：

1. `hmx_flash_attn_ext()`：`scan_scratch_bytes = max(2*k_tile_bytes, L.off_k_fp16[0] - L.off_k_tiles[0])`。
2. `fa_scan_compact_sparse_runs()`：给 `use_vgather` 增加 2 MiB 窗口守卫 `vg_in_window = stripe_used_bytes + gather_scratch_bytes <= vg_window`（`vg_window` 为包含 `vtcm_stripe_scratch` 的 2 MiB 块末端到起点的距离）。越界时保留单遍 DMA，但压实改走单段 L1，不再静默出错。
3. `test-fa-sparse-dma-sim.c`：新增 `[5] prefill_mask_retention()`（M=16，nek1 = 33792/49152/57344/65536/98304，按 host 选的 Br/Bc 镜像：v81/v85 `48/896`（6 HVX）或 `64/768`（8 HVX），v75/v79 `32/576`），断言单次 DMA 字节、`mism=0`、以及保留/未保留的路径预期；`MS_MAX_NEK1` 从 34048 提到 131072。

### 生产 prefill layout 下的保留上限

| 架构 | 旧 `2*k_tile` 上限 | sbase | Group-B | 2 MiB vg 窗口 | 新 vgather 上限 | 新 L1 上限 |
|---|---:|---:|---:|---:|---:|---:|
| v81 / v85 | 28,672 | 663,552 | 4,612,096 | 1,433,600 | **44,800** | 144,128 |
| v79 / v75 | 18,432 | 442,368 | 2,371,584 | 1,654,784 | **51,712** | 74,112 |

> 表注：#567 当前 32K prefill（33,792）**不在保留范围内**（上限 28,672/18,432），仍走旧多段回退；本补丁后 v81/v85 的 32K 进 vgather 快路径，v79/v75 的 32K 与 48K 都进 vgather 快路径。

## 五、仿真结果（`FA_SIM_MODE=parity`，全部 PASS、`mism=0`）

pcycles 覆盖整个 `fa_scan_compact_sparse_runs()` 调用，含仿真 stub 的 DMA copy 模型，只用于同用例相对比较：

| nek1 | v81 旧 | v81 新（路径） | v85 旧 → 新 | v79 旧 → 新（路径） | v75 旧 → 新（路径） |
|---:|---:|---:|---|---|---|
| 33792 | 2,002,836 | **246,441（8.13×，vg）** | 2,054,682 → 247,113（8.31×） | 2,680,896 → **328,620（8.16×，vg）** | 2,010,672 → **246,465（8.16×，vg）** |
| 49152 | 2,315,853 | 2,050,317（1.13×，L1） | 1.13×（L1） | 3,117,836 → **416,404（7.49×，vg）** | 2,338,377 → **312,303（7.49×，vg）** |
| 57344 | 2,506,530 | 2,175,210（1.15×，L1） | 1.15×（L1） | 3,374,176 → 2,904,912（1.16×，L1） | 2,530,632 → 2,178,684（1.16×，L1） |
| 65536 | 2,618,544 | 2,252,712（1.16×，L1） | 1.16×（L1） | 3,510,236 → 3,006,880（1.17×，L1） | 2,632,677 → 2,255,160（1.17×，L1） |
| 98304 | 3,031,710 | 2,465,991（1.23×，L1） | 1.22×（L1） | 4,064,468 → 4,046,720（未保留，原路径） | 3,048,351 → 3,035,040（未保留） |

> 表注：v75/v79 共享 4 MiB layout（`32/576`），v81/v85 用 7.5 MiB prefill layout（6/8 HVX 分别 `48/896` 与 `64/768`）。完整日志：[`sim/sim_parity_v75_v79_v81_v85.log`](../results/qsa64k_2026-12-27/sim/sim_parity_v75_v79_v81_v85.log)。

**守卫反向验证**：去掉 `vg_in_window` 守卫后，`[5]` 在 `prefill-65536` 处直接以 `Coprocessor VMEM address error 0x26` 中止（49152/57344 仍通过），确认守卫有效且不是空操作。

![QSA 64K+ 深化：Group-B 暂存与 2 MiB 限制](../results/figures/fig11_qsa64k.png)

> **图注**：左：v81 prefill（M=16）5 个长度旧/新 pcycles；中：v79 同样对比；右：相对加速比（v85 与 v81、v75 与 v79 数值接近），32K/48K 的 8× 来自 vgather 快路径，56K+ 只剩 1.1–1.2× 的单遍 DMA/L1 收益。

## 六、价值判断与未完成项

- **值得作为 #567 的 follow-up 提交（若要提）**：真正的新收益是 **32K prefill**——这正是 #567 漏掉的主场景；v81 8.1×、v79 8.2×，v79 48K 还有 7.5×。另外，2 MiB 守卫本身是正确性兜底（否则越界静默错掩码），可作为独立小修复/文档化约束反馈上游。
- **收益边界要说准**：生产偏移使 vgather 上限只有 ~45K–52K；49K+ 多数只剩 1.1–1.2×（L1），64K–128K 的“8×”不成立。
- **尚未完成**：五架构 skel 构建 + `audit-htp-safety.py`（src/ELF）；真机 SM8850（v81）SM8975（v85）的 prefill 32K/64K op 级 A/B；另外可把「DSP 32 位 `hmx_fa_find_chunk_size` 成本模型溢出」反馈给上游。
- **证据等级**：本页全部为仿真（pcycles 含 stub copy 模型），只能说明机制与相对开销；真机绝对 ms 与端到端仍需实测。

## 七、数据与文件

- [第 10 次完整数据目录](../results/qsa64k_2026-12-27/)：README、探索笔记 `qsa64k_followup_notes.md`、原型补丁 `qsa-groupb-retention.patch`
- [2 MiB 定位实验原始输出摘录](../results/qsa64k_2026-12-27/sim/vgather_2mib_probe_excerpts.txt) · [证据整理](../results/qsa64k_2026-12-27/vgather_2mib_evidence.md)
- [四架构五长度仿真日志](../results/qsa64k_2026-12-27/sim/sim_parity_v75_v79_v81_v85.log) · [仿真结果 CSV](../results/qsa64k_2026-12-27/sim/sim_results.csv)
- [第 9 次 PR #567 专页](qsa32k-pr-2026-12-25.html)

> **后续（第 11 次真机验证，2026-12-28）**：原型在 SM8850/v81 真机上验证——v1 因 `max_stripe_cols` 被连带放大导致 32K 输出 md5 与 stock 不同，v2 拆出 `stripe_cols_cap_bytes` 后 md5 全一致；但冷却对照 32K prefill 仅 −0.3%（噪声）、op 级 FA 时间持平，sim 的 8× 未转化为真机收益。详见 [第 11 次真机验证专页](qsa64k-device-2026-12-28.html)。
