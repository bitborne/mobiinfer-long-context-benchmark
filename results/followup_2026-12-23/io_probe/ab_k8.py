#!/usr/bin/env python3
import sys, time, os, json
sys.path.insert(0,'/workspace/mobiinfer_task/sparse_exp')
import spec_sweep as S
S.OUT="/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/io/ab_k8.jsonl"
CFG={
 "base":"LLAMA_MOE_LOG_EVERY_STEP=1",
 "noad":"LLAMA_MOE_LOG_EVERY_STEP=1 LLAMA_MOE_LOOKAHEAD_ADAPTIVE=0",
 "k8":"LLAMA_MOE_LOG_EVERY_STEP=1 LLAMA_MOE_LOOKAHEAD_ADAPTIVE=0 LLAMA_MOE_DECODE_WINDOW=232 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8",
}
def run(ctx_tag,ctx,mode,rep):
    tag=f"k8_{ctx_tag}_{mode}_{rep}"
    S.sh("killall llama-server 2>/dev/null; sleep 1")
    cmd=("cd /data/local/tmp/mobiinfer && rm -f sw_%s.log && (nohup env CTX_SIZE=%s CTK=q8_0 CTV=q8_0 SPEC_DRAFT_N_MAX=5 EXTRA_ARGS=\"\" "
         "EXTRA_ENV='LLAMA_Q4_QSA_ROW_FA=0 %s' sh run_qwen4_server.sh > sw_%s.log 2>&1 < /dev/null &) ; echo launched")%(tag,ctx,CFG[mode],tag)
    S.sh(f'sh -c "{cmd}"',timeout=30)
    for i in range(90):
        time.sleep(2)
        if 'ok' in S.sh("curl -s --max-time 3 http://127.0.0.1:8080/health").stdout.lower(): break
    else:
        print('FAILED',tag, S.sh("tail -3 /data/local/tmp/mobiinfer/sw_%s.log"%tag).stdout[:300]); return
    S.req_one(f"req2_{ctx_tag}_128.json", tag, mode, 5, -1)
    S.req_one(f"req2_{ctx_tag}_128.json", tag, mode, 5, rep)
    os.system(f"/root/tools/qadb shell cat /data/local/tmp/mobiinfer/sw_{tag}.log > {S.OUT.rsplit('/',1)[0]}/sw_{tag}.log")
if __name__=="__main__":
    ctx_tag,ctx,modes,reps=sys.argv[1],sys.argv[2],sys.argv[3].split(','),int(sys.argv[4])
    for r in range(reps):
        for m in modes: run(ctx_tag,ctx,m,r)
