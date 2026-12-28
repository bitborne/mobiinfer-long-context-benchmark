## Overview

On `dev` (`e2557ef1`), Qwen4 QSA `block_topk` slices prefill queries at `k_blk_topk_max_rows = 512` (`src/models/qwen4exp-qsa.cpp`). At the default `ub=1024`, this inserts a `CONCAT` between the 5-op `block_topk` chain and `TOP_K_MASK`, preventing `HTP_TOP_K_MASK_BLOCK_PICK` fusion and leaving `GET_ROWS(block_topk)`, `top_scores`, and `ARGSORT` unfused.

Simply raising `k_blk_topk_max_rows` from `512` to `1024` is not sufficient on 7.5 MiB VTCM silicon (`SM8850` / HTP `v81`): the 5th op's `pick_idx` tensor (`[2051, 1024]` I32 = `8,400,896 B`, ~`8.01 MiB`) exceeds VTCM, so `htp_kparams_solve_repeat_get_rows` rejects it and `ggml-backend-sched` kicks `GET_ROWS` to CPU before `htp_fusion_try_fuse_top_k_mask` runs.

This PR keeps `ub <= 1024` `block_topk` unsliced and lets an oversized contiguous non-extended `I32` `qsa_block_pick_idx` `SAMETYPE` `GET_ROWS` stay on HTP by reading `src1` directly from DDR (`vtcm_size = 0`) when `HTP_FUSE_TOP_K_MASK` is enabled, so `HTP_TOP_K_MASK_BLOCK_PICK` fusion fires cleanly across full `ub=1024` prefill batches (which stream only `r` ints/row instead of staging full `pick_idx` in VTCM). Generic oversized `SAMETYPE` `GET_ROWS` ops and fusion-disabled runs keep their existing behavior and do not fall back to per-row 4-byte DDR DMAs.

### Changes

- `src/models/qwen4exp-qsa.cpp` (+4/-2):
  - Raise `k_blk_topk_max_rows` from `512` to `1024` so `ub <= 1024` `block_topk` stays adjacent to `TOP_K_MASK` without an intervening `CONCAT`.
- `ggml/src/ggml-hexagon/htp-kparams-attn.cpp` (+26/-3):
  - In `htp_kparams_solve_repeat_get_rows`, include `"htp-fusion.h"` and, when `kparams->n_hvx == 0 && total_tasks > 0`, allow direct-DDR `src1` (`kparams->vtcm_size = 0`, `kparams->n_hvx = min(sess_n_hvx, max_hvx)`) **only** when `htp_fusion_enabled(HTP_FUSE_TOP_K_MASK)`, `kernel_type == HTP_GET_ROWS_KERNEL_SAMETYPE`, `src0`/`src1` are `GGML_TYPE_I32`, `ne00 == 1`, `(uint64_t) total_tasks * sizeof(int32_t) <= UINT32_MAX`, `pick_root->name == "qsa_block_pick_idx"`, `!htp_session_tensor_is_extended(sess, src1)`, and `ggml_is_contiguous(src1)`.
- `ggml/src/ggml-hexagon/htp/get-rows-ops.c` (+16/-7):
  - Handle `sametype_ddr_src1 = (kernel_type == HTP_GET_ROWS_KERNEL_SAMETYPE && kparams->vtcm_size == 0)` in `op_get_rows`: verify `!extended && contiguous`, skip VTCM layout sizing, bypass small-F32 and `bulk4` VTCM fast paths, and select `get_rows_read_index_ddr`.
- `ggml/src/ggml-hexagon/tests/test-top-k-mask-fusion.cpp` (+61/-1):
  - Add `bp_prefill_m1024_32k_f16_rows` (raising `ctx_mem` from `64 MiB` to `320 MiB` when `bc.n_batch >= 1024`).
  - Add 9 direct `htp_kparams_solve_repeat_get_rows` contract tests covering `qsa_block_pick_idx` (with `opt_opfusion=1` and `HTP_FUSE_TOP_K_MASK`) and negative rejections (unnamed tensor, fusion off, `HTP_FUSE_TOP_K_MASK` bit off, non-contiguous `src1`, `F32` `src0`, `ne00=4`, `I64` `src1`).
- `ggml/src/ggml-hexagon/tests/test-get-rows-transpose-sim.c` (+135/-0):
  - Add `A4d` covering `sametype_ddr_src1` (`kparams->vtcm_size = 0`): `I32 d=1/4/16` (including `d=4` bypassing `bulk4`), `I64 d=16`, `I32`/`I64` OOB (`INVAL_PARAMS`), non-contiguous `src1` (`NO_SUPPORT`), and extended `src1` (`NO_SUPPORT`); also save/restore `st_idx64[31]` in `A4b`.

### Verification

- **Host unit & fusion tests** (`-Wall -Wextra -Werror`):
  - `ggml/src/ggml-hexagon/tests/run-top-k-mask-fusion-test.sh`: `PASS (0 failure(s))` (including `bp_prefill_m1024_32k_f16_rows` and all 9 `ddr_src1_*` contract tests).
  - `ggml/src/ggml-hexagon/tests/run-get-rows-transpose-fusion-test.sh`: `PASS`.
  - `ggml/src/ggml-hexagon/tests/run-fa-dispatch-kparams-test.sh`: `PASS`.
  - `ggml/src/ggml-hexagon/tests/run-qsa-longctx-fusion-test.sh`: `PASS (0 failures)`.
- **Hexagon simulator tests** (`hexagon-sim`, Hexagon SDK 6.7.0.0 / Tools 21.0.04):
  - `run-top-k-mask-sim-test.sh` (`v81`): `PASS (0 failure(s))` (18 cases, verified without touching `top-k-mask-ops.h`).
  - `run-get-rows-transpose-sim-test.sh` (`v73`, `v75`, `v79`, `v81`, `v85`): `PASS` on all 5 archs (including all 8 new `A4d` `sametype_ddr_src1` cases: `I32 d=1/4/16`, `I64 d=16`, `I32`/`I64` OOB, non-contiguous, extended).
- **5-arch HTP build & safety audit** (`v73`, `v75`, `v79`, `v81`, `v85`, `-DGGML_OPENCL=OFF -DLLAMA_BUILD_ANDROID_SERVER=ON`):
  - `audit-htp-safety.py --elf` on all five `libggml-htp-v*.so`: `0 ERROR(s), 0 WARN(s)`.
  - `audit-htp-safety.py --src-dir`: `0 ERROR(s), 33 WARN(s)` (pre-existing `VGATHER_BOUNDS` warnings).
- **Real silicon** (`SM8850` / HTP `v81`, Qwen4-35B-A3B Q2_K + `DFlash2` `n_max=5`, `ub=1024`, `q8_0` KV, cooled protocol with 120 s between 32K arms, zero `[thermal-guard]` pauses with `status != 0`):

  | Context | `stock` `prompt_ms` | `ours` `prompt_ms` | Delta | Speedup | Notes |
  |---|---:|---:|---:|---:|---|
  | 4K (4,090 tok) | 7,243.5 ms (564.6 t/s) | 6,743.4 ms (606.5 t/s) | −500.1 ms (−6.90%) | 1.074× | `pread` 6,634 vs 6,800 ms |
  | 16K (15,983 tok) | 29,313.9 ms (545.2 t/s) | 22,977.1 ms (695.6 t/s) | −6,336.8 ms (−21.62%) | 1.276× | `pread` 8,104 vs 7,207 ms |
  | 32K ABBA r0 (33,727 tok) | 66,846.8 ms (504.5 t/s) | 54,370.5 ms (620.3 t/s) | −12,476.3 ms (−18.66%) | 1.229× | `temp` 29.7→58.7 / 30.8→62.9°C, `pread` 7,220 vs 7,144 ms |
  | 32K ABBA r1 (33,727 tok) | 67,270.2 ms (501.4 t/s) | 54,481.2 ms (619.1 t/s) | −12,789.0 ms (−19.01%) | 1.235× | `temp` 32.0→61.4 / 31.6→62.9°C |
  | **32K ABBA mean** | **67,058.5 ms** | **54,425.8 ms** | **−12,632.7 ms (−18.84%)** | **1.232×** | `wall_s` 72.94 → 59.77 s; `ms_per_step` 92.7–97.6 ms |

  - Both 32K repeats reproduced identical output hashes within each arm (`stock`: `855ca2367ef4`, `ours`: `fe17ca5c8ed0`).
  - Profiled 32K run (`GGML_HEXAGON_PROFILE=1`): `TOP_K_MASK` fused `BLOCK_PICK` ran 790 calls (429.5 ms) at `4096:1024 x 514:1024 x 1024:1024 x 4:1024 x 2051:1024`.

## Additional information

- **Output hash differences**: Greedy output `md5` differs between `stock` and `ours` at 4K/16K/32K (e.g. 32K `855ca2367ef4` vs `fe17ca5c8ed0`; `ours` accurately answered the prompt's needle query `CAL-0001 = 92` and recurring themes). Note that the same `md5` divergence also occurs on unmodified `dev` binaries at `ub=512` when toggling `HTP_TOP_K_MASK_BLOCK_PICK` (`GGML_HEXAGON_OPFUSION=0xffffffffffffbfff`), suggesting it comes from the existing fused `BLOCK_PICK` vs unfused `ARGSORT` tie-breaking/ordering path rather than the `sametype_ddr_src1` fallback.
- **Unverified / out-of-scope items**:
  - The SM8850 ABBA run above and the 5-arch ELF safety audit were executed prior to (a) dropping the unrelated `top-k-mask-ops.h` `off_scratch` VTCM reorder and (b) narrowing the host `htp-kparams-attn.cpp` exemption to `qsa_block_pick_idx` + `HTP_FUSE_TOP_K_MASK` (DSP `get-rows-ops.c` is unchanged since the silicon/audit run). `run-top-k-mask-fusion-test.sh`, `run-get-rows-transpose-fusion-test.sh`, `run-fa-dispatch-kparams-test.sh`, `run-qsa-longctx-fusion-test.sh`, `run-top-k-mask-sim-test.sh`, and 5-arch `run-get-rows-transpose-sim-test.sh` all passed after these changes; unmodified `dev` binaries already ran with `off_scratch` at `2.004–2.742 MiB` on SM8850 (`ub=512`, 1,890 calls, zero faults).
  - Non-fused oversized `SAMETYPE` `GET_ROWS` throughput was not benchmarked; scoping the exemption in `htp-kparams-attn.cpp` to `qsa_block_pick_idx` while `HTP_FUSE_TOP_K_MASK` is enabled avoids changing generic non-QSA or fusion-disabled paths.
  - `e2557ef1` failed to compile with `-DGGML_OPENCL=ON` (`ggml/src/ggml-opencl/ggml-opencl.cpp:7784: undeclared identifier 'ggml_backend_opencl_buffer_type_get_alloc_size'`), so Android/HTP builds used `-DGGML_OPENCL=OFF`.
  - At 32K, the final `compact_mask` tail ubatch (`n_tps=959`, `s_len=224`) still runs unfused `block_topk` (~1.31 s); leaving `compact_mask` fusion and `bulk4` 1-thread VTCM fallback for follow-up work.
- **Static guards**: `python3 -B scripts/ci/check-static-guards.py --base <PR_BASE_SHA>` should be verified after committing; `git diff --check` passes cleanly.
- **Follow-up to**: #567 (deeper QSA long-context prefill optimization).

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/dev/CONTRIBUTING.md)
- AI usage disclosure: AI tools assisted with profiling analysis, implementing the change, running host/simulator/device checks, and drafting this PR description. The submitter reviewed the diff and verified the reported builds and test results.
