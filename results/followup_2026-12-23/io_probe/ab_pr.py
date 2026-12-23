#!/usr/bin/env python3
"""Interleaved A/B: stock v0.5.7 libs vs PR-patched adaptive-lookahead policy."""
import sys, time, os, json
sys.path.insert(0,'/workspace/mobiinfer_task/sparse_exp')
import spec_sweep as S
S.OUT="/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/io/ab_pr.jsonl"
PKG="/data/local/tmp/mobiinfer/pkg"
def use_libs(which):
    if which=="base":
        S.sh(f"cp {PKG}/lib_orig/libllama.so {PKG}/lib/libllama.so && cp {PKG}/lib_orig/libllama-common.so {PKG}/lib/libllama-common.so")
    else:
        S.sh(f"cp {PKG}/lib_pr/libllama.so {PKG}/lib/libllama.so && cp {PKG}/lib_pr/libllama-common.so {PKG}/lib/libllama-common.so")
def run(ctx_tag,ctx,which,rep):
    tag=f"pr_{ctx_tag}_{which}_{rep}"
    S.sh("killall llama-server 2>/dev/null; sleep 1")
    use_libs(which)
    cmd=("cd /data/local/tmp/mobiinfer && rm -f sw_%s.log && (nohup env CTX_SIZE=%s CTK=q8_0 CTV=q8_0 SPEC_DRAFT_N_MAX=5 EXTRA_ARGS=\"\" "
         "EXTRA_ENV='LLAMA_Q4_QSA_ROW_FA=0 LLAMA_MOE_LOG_EVERY_STEP=1' sh run_qwen4_server.sh > sw_%s.log 2>&1 < /dev/null &) ; echo launched")%(tag,ctx,tag)
    S.sh(f'sh -c "{cmd}"',timeout=30)
    for i in range(90):
        time.sleep(2)
        if 'ok' in S.sh("curl -s --max-time 3 http://127.0.0.1:8080/health").stdout.lower(): break
    else:
        print('FAILED',tag, S.sh("tail -3 /data/local/tmp/mobiinfer/sw_%s.log"%tag).stdout[:400]); return
    S.req_one(f"req2_{ctx_tag}_128.json", tag, which, 5, -1)
    S.req_one(f"req2_{ctx_tag}_128.json", tag, which, 5, rep)
    os.system(f"/root/tools/qadb shell cat /data/local/tmp/mobiinfer/sw_{tag}.log > sw_{tag}.log")
    tr=[l.strip()[:150] for l in open(f"sw_{tag}.log",errors='ignore') if 'adaptive-lookahead: depth' in l or 'adaptive-lookahead: enabled' in l]
    print('TRANS',tag,tr[:6],flush=True)
if __name__=="__main__":
    ctx_tag,ctx,reps=sys.argv[1],sys.argv[2],int(sys.argv[3])
    for r in range(reps):
        for w in ["base","pr"]: run(ctx_tag,ctx,w,r)
