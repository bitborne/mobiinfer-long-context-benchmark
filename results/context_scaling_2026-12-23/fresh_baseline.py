#!/usr/bin/env python3
"""Non-profile baseline per context (stock lib, n_max=5, same req family), with per-step MoE log."""
import sys, time, os
sys.path.insert(0, "/workspace/mobiinfer_task/sparse_exp")
import spec_sweep as S
D = "/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/s6"
S.OUT = f"{D}/fresh_baseline.jsonl"

def run(ctx_tag, ctx):
    tag = f"fb_{ctx_tag}"
    S.start(ctx, tag, "LLAMA_MOE_LOG_EVERY_STEP=1", 5)
    S.req_one(f"req2_{ctx_tag}_128.json", tag, "fresh", 5, -1)
    for r in range(2):
        S.req_one(f"req2_{ctx_tag}_128.json", tag, "fresh", 5, r)
    S.sh(f"gzip -1 -c /data/local/tmp/mobiinfer/sw_{tag}.log > /data/local/tmp/mobiinfer/sw_{tag}.log.gz", timeout=120)
    import subprocess
    with open(f"{D}/sw_{tag}.log.gz", "wb") as fh:
        subprocess.run([S.QADB, "exec-out", "cat", f"/data/local/tmp/mobiinfer/sw_{tag}.log.gz"], stdout=fh, timeout=300)
    print("done", tag, flush=True)

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
