#!/usr/bin/env python3
"""A/B: force decode-split overlap ON vs auto (off for 92% resident window)."""
import json, subprocess, sys, time, os
sys.path.insert(0, "/workspace/mobiinfer_task/sparse_exp")
import spec_sweep as S

OUT = "/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/io/ab_split.jsonl"

def start(ctx, tag, extra_env, n_max=5, ddtree=False):
    S.sh("killall llama-server 2>/dev/null; sleep 1")
    dd = 'EXTRA_ARGS="--spec-ddtree"' if ddtree else 'EXTRA_ARGS=""'
    cmd = (f"cd {S.DEV} && rm -f ab_{tag}.log && "
           f"(nohup env CTX_SIZE={ctx} CTK=q8_0 CTV=q8_0 SPEC_DRAFT_N_MAX={n_max} {dd} "
           f"EXTRA_ENV='LLAMA_Q4_QSA_ROW_FA=0 {extra_env}' "
           f"sh run_qwen4_server.sh > ab_{tag}.log 2>&1 < /dev/null &) ; echo launched")
    S.sh(f'sh -c "{cmd}"', timeout=30)
    for i in range(90):
        time.sleep(2)
        if 'ok' in S.sh("curl -s --max-time 3 http://127.0.0.1:8080/health").stdout.lower():
            print(f"[{time.strftime('%H:%M:%S')}] ready {tag}", flush=True); return True
    raise RuntimeError("not ready")

CFG = {
  "auto": "LLAMA_MOE_LOG_EVERY_STEP=1",
  "force": "LLAMA_MOE_LOG_EVERY_STEP=1 LLAMA_MOE_DECODE_SPLIT_OVERLAP=1",
  "forceprof": "LLAMA_MOE_LOG_EVERY_STEP=1 LLAMA_MOE_DECODE_SPLIT_OVERLAP=1 LLAMA_MOE_DECODE_SPLIT_PROFILE=1",
}

def rows_to(outfile):
    pass

if __name__ == "__main__":
    ctx_tag, ctx, reps = sys.argv[1], sys.argv[2], int(sys.argv[3])
    modes = sys.argv[4].split(",") if len(sys.argv) > 4 else ["auto", "force"]
    req = f"req2_{ctx_tag}_128.json"
    S.OUT = OUT
    for r in range(reps):
        for m in modes:
            tag = f"split_{ctx_tag}_{m}_r{r}"
            start(ctx, tag, CFG[m])
            S.req_one(req, tag, m, 5, -1)
            S.req_one(req, tag, m, 5, r)
            os.system(f"/root/tools/qadb shell cat {S.DEV}/ab_{tag}.log > /root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/io/ab_{tag}.log")
