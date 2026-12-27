# v81 `vgather` 只能访问 VTCM 低 2 MiB —— 复现与定位记录（2026-12-27）

> 原始输出摘录：[`sim/vgather_2mib_probe_excerpts.txt`](sim/vgather_2mib_probe_excerpts.txt)（来自 12-26/27 会话中的临时 `test-qsa-vgprobe-sim.c` 探针；该探针工作树已清理）。
> 上游基线：`IPADS-SAI/Mobiinfer-Android` `dev` `da024ac1`（12-27 00:11；`flash-attn-ops.c` 自 `af7208aa` 未变）。设备仿真：v81，Qwen4 `M=16, D=256, G=8, Hkv=2, Br=16, Bc=1408`，`vtcm_budget=7.5 MiB`。

## 背景

把 `scan_scratch_bytes` 从 `2*k_tile` 扩到闲置 Group-B VTCM 后，`M=16` 的 48K/56K 从旧多段路径切到「整 mask 常驻 + `vgather` 压实」拿到约 8× 收益；但 64K 起出现 错掩码/VMEM 异常，而同样大小改走「常驻 + L1 单段压实」则正确。需要判断是 `vgather` worker 的算法 bug 还是地址约束。

## 四组对照实验（v81 仿真）

### 1. 边界扫描（`sbase=0`，`M=16, nek1` 递增，同 mask）

| nek1 | 常驻+vgather | 常驻+L1 | 说明 |
|---:|---:|---:|---|
| 57344 | 407,487 cyc, mism=0 | 3,019,842, mism=0 | |
| 61440 | 422,838, mism=0 | 3,044,262, mism=0 | |
| 64512 | 440,076, mism=0 | 3,176,070, mism=0 | `used=2,064,384` |
| 65408 | 441,423, **mism=74,112** | 3,130,104, mism=0 | |
| 65535 | 445,872, **mism=164,016** | 3,149,358, mism=0 | |
| 65536 | 444,840, **mism=166,848** | 3,179,883, mism=0 | `rows*16` |
| 131072 | **VMEM error 0x26** | — | |

### 2. 平移扫描（`nek1=64512`，scratch 起始地址按 `s` 平移）

| sbase 偏移 | mism |
|---:|---:|
| 0 / 8K / 16K / 24K | 0 |
| 32K | **165,120**（第一个 gather 目标槽恰好 = 2,097,152） |
| ≥ 64K | **VMEM error 0x26** |

> 平移 32K 即越过 2 MiB 边界；只要目标槽进入 `[2 MiB, …)` 就错，不以「是否同页」为条件。

### 3. 源/目标解耦（`M=16`，列活跃区间限定）

| 用例 | 说明 | mism |
|---|---|---:|
| `nek1=65536`，活跃列仅 `[0, 32768)` | 所有 gather **源** <2 MiB，**目标槽** ≥2 MiB | **78,848**（失败 ⇒ 目标越界即可致错） |
| `nek1=64512`，活跃列仅高半段 | 目标 <2 MiB，源接近 2 MiB | 0（目标在界内时高源仍可读） |

### 4. 直接调用 `fa_compact_mask_vgather_worker()`（1 run，`len=64`，16 行）

- `src_off=0, dst_off=4096` → `bad=0, nz=1024`（正常）
- `src_off≈2.2 MiB, dst_off=4096` → **VMEM error 0x26**
- `src_off≈2.2 MiB, dst_off≈2.2 MiB`（同一 2 MiB 页）→ **VMEM error 0x26**
- 换成 8×`PAGE_1M` 映射（原本 2×`PAGE_4M`）结果不变 ⇒ 不是 TLB 页大小假象；`__rdcfg(__tcm_size)` 报 8 MiB（`tcm_size_raw=0x800`）⇒ 不是 VTCM 容量。

## 结论

`Q6_vgather_ARMVw` 在 v81 仿真上只能访问 VTCM 最低 2 MiB（`[0, 0x200000)`）：目标槽 ≥2 MiB 时**静默写零**导致错掩码；源 ≥2 MiB 时抛 `Coprocessor VMEM address error`（0x26）。这不是算法、`Mu`/stride 或线程分块问题。

**现有 #567 未被触发**：其 `2*k_tile` scratch 在所有 `M`/layout 下使 `sbase + used + gather` ≤ **1.83 MiB（v81/v85）**、≤ **0.97 MiB（v79）**（见摘录 [2026-12-27 00:59:38] 的地址核算表：最大 v81 `M=1` 1,825,536 B，v79 最大 974,848 B）。这是**扩容方案才会踩到**的隐性约束。

## 对 Group-B 扩容方案的量化（生产偏移 `sbase=221,184`）

| nek1 (M=16) | 旧 `2*k_tile` | Group-B + vgather | 常驻 + L1 |
|---:|---:|---:|---:|
| 49152 | 3,079,143 | **365,697（8.4×）** | 2,790,645 |
| 57344 | 3,331,755 | **407,484（8.2×）** | 3,019,839 |
| 61440 | 3,404,235 | 无效（gather 末端 2,199,552 > 2 MiB） | 3,044,259（1.12×） |
| 65536 | 3,563,583 | 无效 | 3,179,880（1.12×） |
| 98304 | 4,172,922 | 无效 | 3,561,051（1.17×） |
| 131072 | 4,722,063 | 无效 | 3,891,006（1.21×） |

> 生产偏移下 vgather 上限 ≈ 58,240 列（`sbase + 16*stride + n_hvx*16*128 ≤ 2 MiB`）；64K 以上只能拿到「单遍 DMA + L1 压实」的 1.1–1.2×。最终原型用 `vg_in_window` 守卫保证越界时自动退回 L1 单段压实，详见 [`README.md`](README.md)。
