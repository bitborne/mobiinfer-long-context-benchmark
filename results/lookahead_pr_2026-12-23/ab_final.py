#!/usr/bin/env python3
"""Final interleaved A/B: stock v0.5.7 libs vs PR-patched adaptive-lookahead policy."""
import sys, time, os
sys.path.insert(0, '/workspace/mobiinfer_task/sparse_exp')
import spec_sweep as S
D = "/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/s5"
S.OUT = f"{D}/ab_final.jsonl"
PKG = "/data/local/tmp/mobiinfer/pkg"

LIB_MD5 = {
    "base": {"libllama.so": "ab877b11651bc76288542346f7ad9938", "libllama-common.so": "40b769d5bc4bc04f5e3a78555c341f2a"},
    "pr":   {"libllama.so": "893d66df5178b6e4fa3d298e5c141be8", "libllama-common.so": "cc2066b5d439d3c3a2aeaeea0cb54042"},
}
def use_libs(which):
    src = 'orig' if which == 'base' else 'pr'
    S.sh(f"cp {PKG}/lib_{src}/libllama.so {PKG}/lib/libllama.so && "
         f"cp {PKG}/lib_{src}/libllama-common.so {PKG}/lib/libllama-common.so && sync")
    got = S.sh(f"md5sum {PKG}/lib/libllama.so {PKG}/lib/libllama-common.so").stdout
    for fn, want in LIB_MD5[which].items():
        if want not in got:
            raise RuntimeError(f"md5 mismatch {which} {fn}: {got}")

def run(ctx_tag, ctx, which, rep):
    tag = f"fin_{ctx_tag}_{which}_{rep}"
    S.sh("killall llama-server 2>/dev/null; sleep 2")
    use_libs(which)
    cmd = ("cd /data/local/tmp/mobiinfer && rm -f sw_%s.log && (nohup env CTX_SIZE=%s CTK=q8_0 CTV=q8_0 SPEC_DRAFT_N_MAX=5 EXTRA_ARGS=\"\" "
           "EXTRA_ENV='LLAMA_Q4_QSA_ROW_FA=0 LLAMA_MOE_LOG_EVERY_STEP=1' sh run_qwen4_server.sh > sw_%s.log 2>&1 < /dev/null &) ; echo launched") % (tag, ctx, tag)
    S.sh(f'sh -c "{cmd}"', timeout=30)
    ok = False
    for i in range(120):
        time.sleep(2)
        if 'ok' in S.sh("curl -s --max-time 3 http://127.0.0.1:8080/health").stdout.lower():
            ok = True; break
    if not ok:
        print('FAILED_READY', tag, S.sh("tail -5 /data/local/tmp/mobiinfer/sw_%s.log" % tag).stdout[:500], flush=True); return
    S.req_one(f"req2_{ctx_tag}_128.json", tag, which, 5, -1)
    S.req_one(f"req2_{ctx_tag}_128.json", tag, which, 5, rep)
    os.system(f"/root/tools/qadb shell cat /data/local/tmp/mobiinfer/sw_{tag}.log > {D}/sw_{tag}.log")
    tr = [l.strip()[:160] for l in open(f"{D}/sw_{tag}.log", errors='ignore')
          if 'adaptive-lookahead: depth' in l or 'adaptive-lookahead: enabled' in l]
    print('TRANS', tag, tr[:6], flush=True)

if __name__ == "__main__":
    ctx_tag, ctx, reps = sys.argv[1], sys.argv[2], int(sys.argv[3])
    for r in range(reps):
        for w in ("base", "pr"):
            run(ctx_tag, ctx, w, r)
