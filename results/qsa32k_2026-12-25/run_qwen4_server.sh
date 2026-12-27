#!/system/bin/sh
set -eu
pkg=/data/local/tmp/mobiinfer/pkg
bundle=/data/local/tmp/mobiinfer/qwen4-q2k
port=${PORT:-8080}
context_size=${CTX_SIZE:-8192}
draft_file="$bundle/models/Qwen4-35B-A3B-Dflash2-Q4_0.gguf"
spec_draft_n_max=${SPEC_DRAFT_N_MAX:-5}

export LD_LIBRARY_PATH="$pkg/lib"
export ADSP_LIBRARY_PATH="$pkg/lib"
export KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE
export GGML_HEXAGON_DEVICES="${GGML_HEXAGON_DEVICES:-1}"
export GGML_HEXAGON_MBUF="${GGML_HEXAGON_MBUF:-256M,512M,4G}"
export GGML_HEXAGON_OPPOLL="${GGML_HEXAGON_OPPOLL:-1}"
export GGML_HEXAGON_MOE_HMX_PIPELINE=1
export GGML_HEXAGON_GRAPH_CACHE_ENTRIES=256
export MTMD_BACKEND_DEVICE=HTP0
export LLAMA_MOE_HTP_PACKED_DIR="$bundle/experts-htp-tiled"
export LLAMA_MOE_DYNAMIC_WINDOW=1
export LLAMA_MOE_CHUNK_PAGING=1
export LLAMA_MOE_SHARED_PF_DEC_POOL=1
export LLAMA_MOE_OWNERSHIP_GROUP=1
export LLAMA_MOE_CHUNK_PREALLOC=1
export LLAMA_MOE_PF_PROBATION=1
export LLAMA_ELASTIC_COMPUTE_UBATCH=256
export LLAMA_MOE_K8_BACKINGS=4
export LLAMA_MOE_CHUNK_SLOTS=60
export LLAMA_MOE_CHUNK_BUDGET_CHUNKS=128
export LLAMA_MOE_DECODE_WINDOW=236
export LLAMA_MOE_LOOKAHEAD_PREFETCH=1
export LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=4
export LLAMA_MOE_LOOKAHEAD_HORIZON=2
export LLAMA_MOE_PREFETCH_QUEUE=4
export LLAMA_MOE_PREFETCH_MAX_ROWS=8
export LLAMA_MOE_WINDOW_MAX_ROWS=6
export LLAMA_MOE_EXPERT_READY=1
export LLAMA_MOE_PREFETCH_REFRESH=1
export LLAMA_MOE_PHASE_REUSE=0
export LLAMA_MOE_PREWARM_PIN=0
export LLAMA_MOE_DSP_SLOT_FASTPATH=1
export LLAMA_MOE_IO_POOL=1
export LLAMA_MOE_IO_THREADS=8
export LLAMA_MOE_PIN_NON_PRIME=1
export LLAMA_MOE_PREFILL_BANKS=2
export LLAMA_MOE_PREFILL_WARM_ROWS=1024
export LLAMA_MOE_PREFILL_WARM_RANK_FIRST=1
export LLAMA_MOE_PREFILL_PREFETCH=1
export LLAMA_MOE_PREFILL_PREFETCH_TOPK=8
export LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS=512
export LLAMA_MOE_PREFILL_DEC_RAM_HIT=1
export LLAMA_MOE_PREFILL_SPLIT=0
export LLAMA_MOE_PREFILL_SORT_READS=1
export LLAMA_MOE_CHUNK_EVICT_WEIGHTS="0:236,1:220,2:232,3:212,4:204,5:180,6:152,7:148,8:148,9:160,10:144,11:148,12:176,13:188,14:204,15:152,16:156,17:176,18:188,19:156,20:136,21:136,22:184,23:152,24:132,25:128,26:160,27:144,28:132,29:140,30:124,31:144,32:136,33:132,34:156,35:144,36:152,37:160,38:168,39:216"
export LLAMA_Q4_HC_FUSED=1
export LLAMA_Q4_HC_GROUP_NORM=2
export MB_MEDIA_EMBD_BATCH=1
export LLAMA_DSPARK_MEDIA_FEATURES=1
export LLAMA_DSPARK_TARGET_POSITIONS=1
export LLAMA_QWEN4_RS="$spec_draft_n_max"
export LLAMA_Q4_DFLASH_SEL_CPU=1
export LLAMA_Q4_DFLASH_SYNC_SCOPE=7
export LLAMA_Q4_FUSED_RS_VERIFY=2
export LLAMA_Q4_RS_HOST_BUFFER=1
export LLAMA_Q4_TARGET_SYNC_SCOPE=3
if [ "$context_size" -gt 4096 ]; then
  export LLAMA_KV_PAGED=${LLAMA_KV_PAGED:-1}
  export LLAMA_KV_PAGED_BLOCK_SIZE=${LLAMA_KV_PAGED_BLOCK_SIZE:-256}
fi
if [ -n "${GGML_HEXAGON_PROFILE:-}" ]; then export GGML_HEXAGON_PROFILE; fi
if [ -n "${LLAMA_Q4_DSP_PROFILE_PATH:-}" ]; then export LLAMA_Q4_DSP_PROFILE_PATH; fi
if [ -n "${EXTRA_ENV:-}" ]; then eval "export $EXTRA_ENV"; fi

SPEC_ARGS="--spec-type draft-dflash --spec-draft-model $draft_file --spec-draft-device HTP0 --spec-draft-ngl 99 --spec-draft-n-max $spec_draft_n_max --spec-draft-threads 4 --spec-draft-threads-batch 4 --spec-draft-poll 0 --spec-draft-poll-batch 0"
if [ "${SPEC_OFF:-0}" = "1" ]; then SPEC_ARGS="--spec-type none"; fi

exec "$pkg/bin/llama-server" \
  --model "$bundle/models/qwen4-les-hexagon.gguf" \
  --alias qwen4-35b-a3b \
  --moe-experts "$LLAMA_MOE_HTP_PACKED_DIR" --moe-slot-bank 256 \
  --host 127.0.0.1 --port "$port" \
  -c "$context_size" -b 1024 -ub 1024 -t 4 -tb 4 --poll 0 --poll-batch 0 \
  -fa on -ctk ${CTK:-f16} -ctv ${CTV:-f16} --temp 0 \
  --ctx-checkpoints 1 --no-context-shift -np 1 -fit off -ngl 99 --device HTP0 \
  --no-warmup --cache-ram 0 --reasoning off -lv 3 $SPEC_ARGS ${EXTRA_ARGS:-}
