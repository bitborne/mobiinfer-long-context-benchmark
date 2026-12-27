## Overview

`fa_scan_compact_sparse_runs()` splits masks wider than `FA_SPARSE_MAX_STRIPE_COLS` (32768; aligned down to `Bc`: 32000 at `Bc=1600`) into stripes. Pass 2 enables the batched-row HVX `vgather` compactor only when `n_stripes == 1`, so multi-stripe (`>=32K`) masks are re-DMA'd stripe by stripe and fall back to the L1-staged compactor.

For Qwen4 32K decode/verify (`M=6`, `D=256`, `Bc=1600`), the entire mask fits in the existing `vtcm_stripe_scratch` (`6 x 68096 = 408576 B <= 1638400 B`). When it fits, DMA it once, keep it resident, scan stripes in place, and run Pass 2 as a single stripe so the existing HVX `vgather` fast path applies. With the complete mask resident, dense-block classification is also deferred to the sparse-bailout path, so Pass 1 keeps using the 4-vector bitmap-only `vmax` scanner instead of the slower eager-dense worker; a bailout then classifies blocks once from the retained mask with zero extra DMA. No change to selected positions, attention math, VTCM layout, or the 4K-16K single-stripe path; when the mask does not fit, the old multi-stripe path is used.

### Changes

- `ggml/src/ggml-hexagon/htp/flash-attn-ops.c` (+44/-6):
  - Compute `full_row_stride = align128(nek1 * sizeof(__fp16))`; retain the full mask when `nek1 > max_stripe_cols`, the stride fits `DMA_MAX_2D_ROW_SIZE`, and `full_row_stride <= stripe_scratch_bytes / n_rows_q` (divide form avoids a 32-bit `size_t` multiply wrap).
  - DMA the full mask once (wait before scanning), scan stripes from the resident buffer, and let Pass 2 see a single stripe (`n_stripes = 1`, `last_stripe_buf/stride/cols`) so the existing `vgather` compactor runs.
  - Extend `defer_single_stripe_dense` to `retain_full_mask` and `break` out of the Pass 1 stripe loop on `!sparse_ok` when deferred, so the fast bitmap-only Pass 1 path is used and `fa_emit_dense_blocks_from_stripe()` classifies the resident full mask once on bailout.
- `ggml/src/ggml-hexagon/tests/test-fa-sparse-dma-sim.c` (+307):
  - Add `multistripe_mask_retention()` section `[4]` (runs in both `--parity` and `--bench`): single-stripe edge, first multi-stripe edge, 33792/34048 retained, odd `33793`, dense bailout (`!sparse_ok`) under retention, and forced legacy (`300000 B` scratch) on the Qwen4 `M=6`, `D=256` layout.
  - Active mask entries use position-dependent finite non-zero fp16 biases (not binary `{0.0, -inf}`) to catch `vgather` lane mis-indexing / zeroed active lanes; the reference column buffer is 32-bit to stay safe beyond 64K.
  - Check every compacted-mask element against the original mask, assert retained paths issue exactly one mask DMA pass (`M * nek1 * 2 B`), assert dense bailout sets `dense_scanned` with all blocks active and no extra DMA, and assert the legacy fallback still produces identical masks with ~2x mask DMA.
- `ggml/src/ggml-hexagon/tests/run-fa-sparse-dma-sim-test.sh` (+1/-1): enable `-mhmx` for `v75` as well so the suite runs on `v75/v79/v81/v85`.

### Verification

- `hexagon-sim` parity (`v75`, `v79`, `v81`, `v85`; Qwen4 layout picked by `hmx_fa_find_chunk_size()`: `Bc=1600` on v81/v85, `Bc=832` on v75/v79), all compacted-mask mismatches **0**:
  - `33792`, `M=6`: retained mask DMA **405504 B** vs legacy **811008 B** on all four arches; total scan+compact pcycles (v81) **154032** vs legacy **710517** (~4.6x, includes Pass 1 fastpath).
  - `34048`, `M=6`: retained 408576 B; odd `33793`: retained 405516 B, exercising `odd_tail`/`q_keep` past 64 KiB (`mu = full_row_stride - 1 > 65535` on v75/v79).
  - Dense bailout (`33792`, all columns active): `chunks=0`, `dense_scanned=1`, all `n_kv_blocks` active from the resident mask, mask DMA stays 405504 B (no extra bailout DMA).
  - First multi-stripe edge (`32064` v81/v85, `32512` v75/v79) retained and correct; last single-stripe width (`32000`/`32448`) unchanged one-pass path.
- Suites: `run-fa-sparse-dma-sim-test.sh` (`v75`, `v79`, `v81`, `v85` parity; `v81` bench) PASS; `run-fa-sparse-compact-sim-test.sh v81` parity PASS.
- 5-arch HTP build (`v73, v75, v79, v81, v85`): clean build; `audit-htp-safety.py --src-dir ggml/src/ggml-hexagon`: 0 ERROR; `audit-htp-safety.py --elf` on all five `.so`: **0 ERROR(s), 0 WARN(s)**.
- Real silicon (`SM8850` / HTP `v81`, Qwen4-35B-A3B Q2_K + DFlash2, `CTX=34048`, `q8_0` KV), 32K decode profile (`GGML_HEXAGON_PROFILE=1`, 30 graphs x 10 target `FLASH_ATTN_EXT` calls):
  - Target FA mean **0.406 -> 0.377 ms** per call; sum of 10 target FA layers **4.06 -> 3.77 ms/step (-0.29 ms, -7.1%)**; whole-graph DSP time unchanged (66.8 -> 66.9 ms).
  - Greedy outputs identical (`content_md5` identical in 18/18 requests); 16K/4K controls unchanged (86.92 vs 86.98 and 84.41 vs 85.42 ms/step, same md5).
  - Note: after #365/#391/#397/#400, target FA is ~4 ms of a ~98 ms step on dev, so the isolated end-to-end effect is bounded at ~0.3 ms/step (~0.3%). A 9-round paired A/B point estimate was -5.2% but its 95% CI includes zero due to device variance; this PR does not claim a measured end-to-end speedup beyond the op-level gain.

## Additional information

No new VTCM, wire-ABI, or selected-position change. The mask retention guard falls back to the existing multi-stripe path whenever the full mask cannot be staged in `stripe_scratch_bytes`.

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/dev/CONTRIBUTING.md)
- AI usage disclosure: AI tools assisted with implementing the kernel change, writing the simulator regression test, and drafting this description. The submitter reviewed the diff and verified the results by running the listed builds and tests.
