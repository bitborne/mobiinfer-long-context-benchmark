# QSA mask retention follow-up exploration (2026-12-26, dev af7208aa)

Follow-up to merged #567 (`75f69856`, `perf(htp,fa): retain full QSA mask in stripe scratch ...`).

## 1. Current coverage of #567 (why there is room left)

`hmx_flash_attn_ext()` currently gives `fa_scan_compact_sparse_runs()`:

```c
scan_scratch_bytes = factx.k_tile_bytes * (factx.pipeline ? 2 : 1)
```

i.e. only the double-buffered **K tiles** are used to stage the full mask.
`retain_full_mask` needs `align128(2*nek1) <= scan_scratch_bytes / n_rows_q`
(plus `<= DMA_MAX_2D_ROW_SIZE`).

Layouts measured with `hmx_fa_find_chunk_size()` + `hmx_fa_vtcm_layout_build()`
(D=256, G=8, Hkv=2):

| path | arch | Br/Bc (qo=33727 prefill / M=6 decode) | k_tile | current scratch | max nek1 retained now |
|---|---|---:|---:|---:|---:|
| decode M=6 | v81/v85 (7.5 MiB) | 8/1600 | 819,200 | 1,638,400 | ~136 K |
| decode M=6 | v79/v75 (4 MiB) | 8/832 | 425,984 | 851,968 | ~70 K |
| prefill sub-block M=16 | v81/v85 | 48/896 | 458,752 | 917,504 | **~28 K (32K+ prefill never retained)** |
| prefill sub-block M=16 | v79/v75 | 32/576 | 294,912 | 589,824 | **~18 K (24K+ prefill never retained)** |

So #567 as merged only benefits decode/verify (M<=8) at 32K-128K; **prefill at
32K+ is still on the old multi-stripe path** (and 128K decode on v79 is too).

## 2. Opportunity: stage mask in idle Group-B VTCM

During Pass 1 scan + Pass 2 compaction, the whole Group-B compute scratch
(`k_tiles[0/1]`, `v_tiles[0/1]`, `s_tiles`, `p_tiles`, `row_bufs`, plus the
overlapping Group-C `q_dma`) is not yet live. Group A (q/o/d tiles, k_fp16/
v_fp16 DMA staging, mask buffer, slopes/sinks, HMX scales) stays untouched if
the staging window is:

```
start = factx.vtcm_k_tiles[0]        (== base + L.off_k_tiles[0])
len   = L.off_k_fp16[0] - L.off_k_tiles[0]   (end of Group B; Group A2 untouched)
```

Sizes from the layout probe:

| path | arch | current scratch | Group-B window | gain |
|---|---|---:|---:|---:|
| decode M=6 | v81/v85 | 1,638,400 | 4,136,448 | 2.5x -> retains up to ~344K cols (256K fits) |
| decode M=6 | v79/v75 | 851,968 | 2,144,768 | 2.5x -> retains up to ~179K cols (128K fits) |
| prefill M=16 | v81/v85 | 917,504 | 4,612,096 | 5.0x -> retains up to ~144K cols (128K prefill fits) |
| prefill M=16 | v79/v75 | 589,824 | 2,371,584 | 4.0x -> retains up to ~74K cols (64K prefill fits) |

Sketch (one place in `hmx_flash_attn_ext`):

```c
const size_t scan_default_bytes = factx.k_tile_bytes * (factx.pipeline ? 2 : 1);
const size_t scan_scratch_bytes = (mask != NULL && L.off_k_fp16[0] > L.off_k_tiles[0])
    ? (L.off_k_fp16[0] - L.off_k_tiles[0])
    : scan_default_bytes;
```

No VTCM layout / wire ABI / math change. Safety conditions still to audit
before upstreaming: previous sub-block's DMA/HMX jobs are drained before the
next scan (Group B / q_dma reuse is already documented as "dead" mid-loop),
and `fa_scan_active_blocks()` receives the same enlarged scratch safely.

## 3. Simulator prototype results (Qwen4 D=256 layout)

Probe added to a temp copy of `test-fa-sparse-dma-sim.c` (not upstreamed):
prefill-like M=16 sub-block, budget 28% (n_sub>=3), gap_bridge=1; decode M=6,
budget 75%, gap_bridge=1. `tot` includes stub DMA copy cycles; `hvx` = tot - copy.

### v81 (Bc_prefill=896, Bc_decode=1600)

| case | scratch | chunks | mask DMA (B) | tot pcycles | hvx pcycles | mism |
|---|---:|---:|---:|---:|---:|---:|
| prefill 49152 | old 917504 | 12 | 3,145,728 | 3,072,756 | 2,850,384 | 0 |
| prefill 49152 | new 4612096 | 12 | 1,572,864 | **365,748** | **254,862** | 0 |
| prefill 57344 | old 917504 | 12 | 3,670,016 | 3,344,538 | 3,085,302 | 0 |
| prefill 57344 | new 4612096 | 12 | 1,835,008 | **407,736** | **278,418** | 0 |
| decode 131072 | old 1638400 | 4 | 1,572,864 | 337,890 | 227,154 | 0 |
| decode 131072 | new 4136448 | 4 | 1,572,864 | 337,893 | 227,157 | 0 (already retained) |

### v79 (Bc_prefill=576, Bc_decode=832)

| case | scratch | chunks | mask DMA (B) | tot pcycles | hvx pcycles | mism |
|---|---:|---:|---:|---:|---:|---:|
| prefill 49152 | old 589824 | 18 | 3,145,728 | 4,118,468 | 3,821,180 | 0 |
| prefill 49152 | new 2371584 | 18 | 1,572,864 | **487,748** | **339,900** | 0 |
| prefill 57344 | old 589824 | 19 | 3,670,016 | 4,506,940 | 4,159,708 | 0 |
| prefill 57344 | new 2371584 | 19 | 1,835,008 | **543,304** | **370,880** | 0 |
| decode 131072 | old 851968 | 7 | 3,145,728 | 1,724,984 | 1,428,112 | 0 |
| decode 131072 | new 2144768 | 7 | 1,572,864 | **450,224** | **302,576** | 0 |

Takeaways:
- Prefill M=16: ~**8.3x total / ~11x HVX-only** cycle reduction at 48K-56K on both
  7.5 MiB and 4 MiB VTCM, mask DMA halved (no re-DMA), outputs bit-identical.
- v79 decode 128K: moves from legacy fallback to retained path (3.8x total /
  4.7x HVX, mask DMA 3.15M -> 1.57M B).
- Caveat: cycles use the simulator stub's copy model; they demonstrate the
  mechanism and relative cost, not absolute device ms. Real win must be profiled
  on device (scan/compact is inside every prefill sub-block x 10 full-attn layers).

## 4. Anomaly to resolve before upstreaming

With the enlarged scratch, **M=16, nek1=65536 (and 131072)** hits a failure in
the retained + `vgather` path on v81: compacted output was zeroed/mismatched at
65536 (`mism=166848`), and a VMEM address error at 131072. The same case with
retained **L1 single-stripe** (scratch 2,100,000 < stripe_used+gather so
`use_vgather=false`) passes (`mism=0`, tot 3,182,928). M=16 at 49152/57344 and
M=6 at 65536/98304/131072 pass. Likely a `Q6_vgather_ARMVw` region/stride or
thread/chunk interaction in `fa_compact_mask_vgather_worker` at larger
`stripe_used_bytes` / stride; must debug (or gate `use_vgather` for that
envelope) before proposing. Also tune the prefill test mask density at 32K
(synthetic 16-row union ~26% + gap bloat exceeds 28% budget and bails out).

## 5. Suggested next experiments / PR plan

1. Debug the M=16/64K vgather anomaly (small repro on sim; check Mu/offset range,
   gather scratch placement, thread split; compare with forced L1).
2. Add regression cases to `test-fa-sparse-dma-sim.c` for prefill-like M=16 at
   32K/48K/64K and decode M=6 at 96K/128K/256K (bump test mask buffers from
   34K to 256K, use non-periodic fp16 biases).
3. Prototype the enlarged `scan_scratch_bytes` in a temp branch, run v75/v79/
   v81/v85 parity + existing suites + 5-arch build + ELF audit.
4. If QDC available: profile prefill 32K/64K total prompt time / target FA and
   decode 128K/256K op-level on SM8850 (v81) and SM8975 (v85); verify greedy
   md5; this is where the "depth" beyond #567 lives.

## 6. Root cause of the M=16 / 64K vgather anomaly (2026-12-27, dev da024ac1)

Reproduced on latest upstream `dev` (`da024ac1`, 2026-12-27 00:11; `flash-attn-ops.c`
unchanged since `af7208aa`) with a temp probe (`test-qsa-vgprobe-sim.c` in an
isolated worktree, now deleted) that calls production
`fa_scan_compact_sparse_runs()` with the Qwen4 M=16 layout
(`hmx_fa_find_chunk_size(M=16, 131072)` -> Br=16, Bc=1408, k_tile=720,896,
scratch_old=1,441,792, sbase=221,184, Group-B window=4,360,192).

### 6.1 Finding: v81 `vgather` can only address VTCM [0, 0x200000)

Every failing case hits the same boundary: the absolute VTCM address of the
**gather destination slot** (`g_slot = vtcm_stripe_scratch + stripe_used_bytes
+ ith*n_rows_q*128`) or of the **gather source region** (Rt + offsets) crossing
2 MiB (0x200000). Evidence (v81 sim, D=256 G=8 Hkv=2):

(1) shift sweep at M=16, nek1=64512 (stride 129,024, used 2,064,384, gather
    bytes 12,288) with scratch base shifted by s:
    s=0/8K/16K/24K -> mism=0 (highest g_slot = 2,097,024 < 2^21)
    s=32K -> mism=165,120 (g_slot starts exactly at 2,097,152)
    s=64K -> `Coprocessor VMEM address error` (0x26)

(2) decouple source/dest at M=16, nek1=65536 (stride 131,072, all g_slots >= 2MiB):
    - mask active only in columns [0, 32768): every gathered source EA < 2MiB,
      yet mism=78,848 = 4,928 rows * 16 -> fail  => destination is enough to fail;
    - nek1=64512, active only in high half (source near 2MiB, dest < 2MiB):
      mism=0 -> high source is fine while dest is below 2MiB.
(3) direct `fa_compact_mask_vgather_worker()` call (1 run, len=64, 16 rows):
    - src 0,    dst 4 KiB            -> ok
    - src 2.2M, dst 4 KiB            -> VMEM address error
    - src 2.2M, dst 2.2M (same 2MiB page) -> VMEM address error
    => not "same page": any vgather operand >= 2MiB faults (src) or corrupts (dst).
    Also tried 8x PAGE_1M translations (instead of 2x PAGE_4M): same result, so it
    is not a TLB page-size artifact; `__rdcfg(__tcm_size)` reports 8 MiB VTCM.

(4) boundary scan (scratch base 0, M=16, Bc=1408, budget 28%):
    nek1 49152/57344/61440/64512 -> ok; 65408 -> mism=74,112; 65535 -> 164,016;
    65536 -> 166,848 (= rows*16, i.e. everything wrong); 131072 -> VMEM error.
    With the same mask, forcing `use_vgather=false` (exact-fit scratch -> retained
    L1 single-stripe) -> mism=0 at every size.

Mechanism: the vgather fast path silently produces a wrong compacted mask once
the staging window leaves the low 2MiB of VTCM; it does not check this; the
merged #567 never reaches the boundary only because its scratch budget
(`2*k_tile_bytes`) keeps `sbase + used + gather` <= ~1.83 MiB (checked for
M=1..16, v81/v85/v79: max 1.83 MiB on v81 with n_hvx 6/8, 0.97 MiB on v79).
The boundary becomes reachable as soon as `scan_scratch_bytes` is enlarged to
the Group-B window (our follow-up idea).

### 6.2 Impact on the Group-B scratch expansion idea (production offsets)

M=16 prefill (Br=16, Bc=1408, sbase=221,184, Group-B window 4,360,192; cycles
include stub DMA copy model, so relative only):

| nek1 | old 2*k_tile | new Group-B (vgather) | retained + L1 only |
|---:|---:|---:|---:|
| 49152 | 3,079,143 | **365,697 (8.4x)** | 2,790,645 |
| 57344 | 3,331,755 | **407,484 (8.2x)** | 3,019,839 |
| 61440 | 3,404,235 | invalid (2MiB) | 3,044,259 (1.12x) |
| 65536 | 3,563,583 | invalid | 3,179,880 (1.12x) |
| 98304 | 4,172,922 | invalid | 3,561,051 (1.17x) |
| 131072 | 4,722,063 | invalid | 3,891,006 (1.21x) |

Production-offset vgather ceiling: `sbase + 16*stride + n_hvx*16*128 <= 2MiB`
=> nek1 <= 58,240 (vs 45,056 retained today with 2*k_tile). So the Group-B
expansion only buys the vgather 8x for prefill 32K..57K; at 64K..128K only the
retained-L1 ~1.1-1.2x remains. Compute what this means before proposing:
prefill >60K would need either a different compactor or a low-2MiB staging
scheme (not possible while source rows live above 2MiB).

Note: decode M=6 v81 at 128K: used=1,572,864, sbase=110,592 -> 1,683,456 <2MiB
=> vgather still valid (already retained today, no change). v79 decode 128K:
sbase=110,592 + 6*262144=1,572,864 -> 1,683,456 < 2MiB => valid (that one is
the v79 128K gain estimated earlier: 3.8x). 256K decode on either arch lands
above 2MiB -> L1 fallback only.

### 6.3 Actionable consequences

1. Any increase of `scan_scratch_bytes` MUST gate `use_vgather` on the 2MiB
   window (e.g. `(size_t) vtcm_stripe_scratch + stripe_used_bytes +
   gather_scratch_bytes <= (2u << 20)` when the destination is VTCM), otherwise
   the mask is silently corrupted. Retained path can still run with
   `use_vgather=false` (L1 single-stripe).
2. Worth a small defensive upstream note/PR: the constraint is undocumented in
   the code and only stayed latent because the current scratch budget happens
   to stop at ~1.83 MiB (a different Bc/layout could cross it).
3. The "prefill 64K-128K 8x" story from section 2/3 is wrong above ~57K once
   production sbase (221,184) is accounted for: numbers in section 3 used
   sbase=0; recompute with sbase when writing anything upstream.

## 7. Follow-up prototype in sim (2026-12-27, dev cd0cd3ca): Group-B window + 2 MiB guard

Files: `/workspace/mobiinfer_task/qsa_followup_2026-12-27/` (patch + README).
`flash-attn-ops.c` +19/-1, `test-fa-sparse-dma-sim.c` +91/-2.

Changes: `scan_scratch_bytes = max(2*k_tile, off_k_fp16[0]-off_k_tiles[0])`; `use_vgather`
guarded by `stripe_used_bytes + gather_scratch_bytes <= vg_window` (2 MiB block holding
`vtcm_stripe_scratch`); new test `[5] prefill_mask_retention` (M=16) at 33792..98304.

IMPORTANT correction (production prefill layout): host picks Br/Bc with qo_len=prompt
length (64-bit size_t): v81/v85 Br=48/Bc=896 (hvx6) or 64/768 (hvx8); v75/v79 Br=32/Bc=576.
Calling `hmx_fa_find_chunk_size` on the 32-bit DSP with large qo_len overflows its cost
model (picks Br=16896/Bc=3328), so the test mirrors the host values rather than calling it.
Old 2*k_tile window: v81/v85 max retained nek1 = 28,672; v79/v75 = 18,432 => **32K prefill
(33,792) is NOT retained today** (multi-stripe fallback). New Group-B window:
v81/v85 sbase=663,552 groupB=4,612,096 vg window=1,433,600 => vgather valid up to 44,800,
retained(L1) up to 144,128; v79/v75 sbase=442,368 groupB=2,371,584 vgW=1,654,784 =>
vgather up to 51,712, retained(L1) up to 74,112.

Sim parity PASS v75/v79/v81/v85 (pcycles incl. stub copy model):
v81: 33792 2,002,836 -> 246,441 (8.13x, retained+vg) | 49152 2,315,853 -> 2,050,317 (1.13x L1)
     | 57344 1.15x | 65536 1.16x | 98304 1.23x
v85: 33792 2,054,682 -> 247,113 (8.31x); 49152 1.13x; 57344 1.15x; 65536 1.16x; 98304 1.22x
v79: 33792 2,680,896 -> 328,620 (8.16x); 49152 3,117,836 -> 416,404 (7.49x); 57344 1.16x L1;
     65536 1.17x L1; 98304 not retained (unchanged multi-stripe)
Guard check: removing `vg_in_window` aborts [5] at prefill-65536 with VMEM error 0x26.

Still to do: 5-arch skel build + ELF audit; device A/B; also decide whether to send
him a note about the 32-bit size_t overflow when testing prefill find_chunk_size on DSP.
