#!/usr/bin/env python3
"""Re-run 1K and 32K alternately (2 rounds) to confirm step time vs DSP-sum gap."""
import sys, time, subprocess
sys.path.insert(0, "/workspace/mobiinfer_task/sparse_exp")
import spec_sweep as S
D="/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/s6"
S.OUT=f"{D}/spot_check.jsonl"
for r in range(2):
    for tag,ctx in (("1k","2048"),("32k","34048")):
        t=f"spot_{tag}_r{r}"
        S.start(ctx,T, "LLAMA_MOE_LOG_EVERY_STEP=1", 5) if False else S.start(ctx,t,"LLAMA_MOE_LOG_EVERY_STEP=1",5)
        S.req_one(f"req2_{tag}_128.json",t,"spot",5,-1)
        S.req_one(f"req2_{tag}_128.json",t,"spot",5,0)
        S.sh(f"gzip -1 -c /data/local/tmp/mobiinfer/sw_{t}.log > /data/local/tmp/mobiinfer/sw_{t}.log.gz",timeout=120)
        with open(f"{D}/sw_{t}.log.gz","wb") as fh:
            subprocess.run([S.QADB,"exec-out","cat",f"/data/local/tmp/mobiinfer/sw_{t}.log.gz"],stdout=fh,timeout=300)
        print("done",t,flush=True)
