#!/usr/bin/env python3
import sys, time, os, json, re, statistics as st, shlex, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import spec_sweep as S
ROOT = Path(__file__).resolve().parents[1]
IOM = os.environ.get("RESULTS_DIR", str(ROOT / "results" / "followup_2026-12-23" / "lookahead_ab"))
os.makedirs(IOM, exist_ok=True)
S.OUT = f"{IOM}/ab_la.jsonl"
ADB = shlex.split(os.environ.get("QADB", "adb"))
CFG={
 "base":"LLAMA_MOE_LOG_EVERY_STEP=1",
 "noad":"LLAMA_MOE_LOG_EVERY_STEP=1 LLAMA_MOE_LOOKAHEAD_ADAPTIVE=0",
 "res100":"LLAMA_MOE_LOG_EVERY_STEP=1 LLAMA_MOE_LOOKAHEAD_ADAPTIVE_MIN_RESIDENCY=100",
}
def parse(path):
    rows=[]
    for line in open(path,errors='ignore'):
        m=re.search(r'\[moe-ssd\] (prefill|decode) #(\d+) tok=(\d+)',line)
        if not m or int(m.group(3))!=6: continue
        d={}
        for k in ['pmgmt','install','pread_wall','pread_sum','miss','bytes','calls','interval_ms','span','pfread','usedpf']:
            mm=re.search(k+r'=(-?[\d.]+)',line); d[k]=float(mm.group(1)) if mm else None
        d['idx']=int(m.group(2)); rows.append(d)
    # last request: from last reset of idx to 1
    starts=[i for i,r in enumerate(rows) if r['idx']==1]
    seg=rows[starts[-1]+1:] if starts else rows
    seg=[r for r in seg if r['span']==1]
    if not seg: return None
    return {k:round(st.mean(r[k] for r in seg if r[k] is not None),2) for k in ['pmgmt','install','pread_wall','miss','interval_ms']} | {'n':len(seg)}

def run(ctx_tag,ctx,mode,rep):
    tag=f"la_{ctx_tag}_{mode}_{rep}"
    S.sh("killall llama-server 2>/dev/null; sleep 1")
    cmd=("cd /data/local/tmp/mobiinfer && rm -f sw_%s.log && (nohup env CTX_SIZE=%s CTK=q8_0 CTV=q8_0 SPEC_DRAFT_N_MAX=5 EXTRA_ARGS=\"\" "
         "EXTRA_ENV='LLAMA_Q4_QSA_ROW_FA=0 %s' sh run_qwen4_server.sh > sw_%s.log 2>&1 < /dev/null &) ; echo launched")%(tag,ctx,CFG[mode],tag)
    S.sh(f'sh -c "{cmd}"',timeout=30)
    for i in range(90):
        time.sleep(2)
        if 'ok' in S.sh("curl -s --max-time 3 http://127.0.0.1:8080/health").stdout.lower(): break
    else:
        print('FAILED',tag); return
    S.req_one(f"req2_{ctx_tag}_128.json", tag, mode, 5, -1)
    r=S.req_one(f"req2_{ctx_tag}_128.json", tag, mode, 5, rep)
    with open(f"{IOM}/sw_{tag}.log", "wb") as fh:
        subprocess.run(ADB + ["shell", f"cat {S.DEV}/sw_{tag}.log"], stdout=fh, timeout=120)
    p=parse(f"{IOM}/sw_{tag}.log")
    print('PARSED',tag,json.dumps(p),flush=True)
    open(f"{IOM}/parsed.jsonl","a").write(json.dumps({'tag':tag,**(p or {})})+"\n")
if __name__=="__main__":
    ctx_tag,ctx,modes,reps=sys.argv[1],sys.argv[2],sys.argv[3].split(','),int(sys.argv[4])
    for r in range(reps):
        for m in modes: run(ctx_tag,ctx,m,r)
