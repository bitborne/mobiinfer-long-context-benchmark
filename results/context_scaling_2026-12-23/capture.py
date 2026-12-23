#!/usr/bin/env python3
"""Capture per-op DSP traces (GGML_HEXAGON_PROFILE=1) + per-step MoE log for one context size."""
import sys, time, os, json, subprocess, gzip
sys.path.insert(0, "/workspace/mobiinfer_task/sparse_exp")
import spec_sweep as S

D = "/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/s6"
DEV = "/data/local/tmp/mobiinfer"

def run(ctx_tag, ctx):
    tag = f"p2_{ctx_tag}"
    S.sh("killall llama-server 2>/dev/null; sleep 2")
    S.sh(f"rm -f {DEV}/prof_{tag}.txt {DEV}/sw_{tag}.log")
    cmd = (f"cd {DEV} && (nohup env CTX_SIZE={ctx} CTK=q8_0 CTV=q8_0 SPEC_DRAFT_N_MAX=5 EXTRA_ARGS=\"\" "
           f"GGML_HEXAGON_PROFILE=1 LLAMA_Q4_DSP_PROFILE_PATH={DEV}/prof_{tag}.txt "
           f"EXTRA_ENV='LLAMA_Q4_QSA_ROW_FA=0 LLAMA_MOE_LOG_EVERY_STEP=1' "
           f"sh run_qwen4_server.sh > sw_{tag}.log 2>&1 < /dev/null &) ; echo launched")
    S.sh(f'sh -c "{cmd}"', timeout=30)
    ok = False
    for i in range(120):
        time.sleep(2)
        if 'ok' in S.sh("curl -s --max-time 3 http://127.0.0.1:8080/health").stdout.lower():
            ok = True; break
    if not ok:
        print("FAILED_READY", tag, S.sh(f"tail -5 {DEV}/sw_{tag}.log").stdout[:500], flush=True); return
    print(f"[{time.strftime('%H:%M:%S')}] ready {tag}", flush=True)
    S.OUT = f"{D}/capture.jsonl"
    S.req_one(f"req2_{ctx_tag}_128.json", tag, "prof", 5, -1)
    S.req_one(f"req2_{ctx_tag}_128.json", tag, "prof", 5, 0)
    # pull gzipped logs
    S.sh(f"gzip -1 -c {DEV}/prof_{tag}.txt > {DEV}/prof_{tag}.txt.gz; gzip -1 -c {DEV}/sw_{tag}.log > {DEV}/sw_{tag}.log.gz; ls -la {DEV}/prof_{tag}.txt.gz", timeout=120)
    for fn in (f"prof_{tag}.txt.gz", f"sw_{tag}.log.gz"):
        with open(f"{D}/{fn}", "wb") as fh:
            subprocess.run([S.QADB, "exec-out", "cat", f"{DEV}/{fn}"], stdout=fh, timeout=300)
    print("pulled", tag, flush=True)

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
