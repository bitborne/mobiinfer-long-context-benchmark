#!/usr/bin/env python3
"""Strict A/B: old vs new HTP v85 FlashAttention sparse fallback kernel.

Both servers run the same host binaries and same env, with adaptive draft
disabled so verify batch width is fixed (n_max=5 -> 6 query rows).
"""
import json, os, shlex, subprocess, sys, time, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QADB = shlex.split(os.environ.get("QADB", "adb"))
DEV = os.environ.get("DEVICE_DIR", "/data/local/tmp/mobiinfer").rstrip("/")
PKG_LIB = f"{DEV}/pkg/lib/libggml-htp-v85.so"
OLD_SKEL = os.environ.get("OLD_SKEL", "libggml-htp-v85-old.so")
NEW_SKEL = os.environ.get("NEW_SKEL", "libggml-htp-v85-new.so")
OUT = str(Path(os.environ.get("RESULTS_DIR", ROOT / "results" / "followup_2026-12-23")) / "ab_kernel_results.jsonl")

def sh(cmd, timeout=300):
    return subprocess.run(QADB + ["shell", cmd], text=True, capture_output=True, timeout=timeout)

def loadavg():
    return sh("cat /proc/loadavg").stdout.strip().split()[0]

def set_skel(path):
    r = subprocess.run(QADB + ["push", path, PKG_LIB], text=True, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("push skel failed: " + r.stderr[:200])

def start(ctx, tag, extra_adapt="LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0"):
    sh("killall llama-server 2>/dev/null; sleep 1")
    cmd = (f"cd {DEV} && rm -f ab_{tag}.log && "
           f"(nohup env CTX_SIZE={ctx} CTK=q8_0 CTV=q8_0 "
           f"EXTRA_ENV='LLAMA_Q4_QSA_ROW_FA=0 {extra_adapt}' "
           f"sh run_qwen4_server.sh > ab_{tag}.log 2>&1 < /dev/null &) ; echo launched")
    sh(f'sh -c "{cmd}"', timeout=30)
    for i in range(90):
        time.sleep(2)
        rr = sh("curl -s --max-time 3 http://127.0.0.1:8080/health")
        if 'ok' in rr.stdout.lower():
            print(f"[{time.strftime('%H:%M:%S')}] ready {tag} after {(i+1)*2}s", flush=True)
            return True
    raise RuntimeError(f"server {tag} not ready; log: " + sh(f"tail -5 {DEV}/ab_{tag}.log").stdout)

def req_one(req_file, ctx_tag, mode, rep):
    t0 = time.time()
    r = sh(f"curl -s --max-time 300 http://127.0.0.1:8080/completion -H 'Content-Type: application/json' -d @{DEV}/{req_file}", timeout=330)
    wall = time.time() - t0
    try:
        d = json.loads(r.stdout.strip())
    except Exception:
        print("ERR", r.stdout[:300], r.stderr[:200], flush=True)
        return None
    t = d["timings"]; acc = t.get("draft_n_accepted", 0); steps = t["predicted_n"] - acc
    content = d.get("content", "")
    row = {"ctx": ctx_tag, "mode": mode, "rep": rep,
           "wall_s": round(wall, 2), "load1": loadavg(),
           "prompt_n": t["prompt_n"], "prompt_ms": round(t["prompt_ms"], 1),
           "prefill_tps": round(t["prompt_per_second"], 1),
           "predicted_n": t["predicted_n"], "predicted_ms": round(t["predicted_ms"], 1),
           "decode_tps": round(t["predicted_per_second"], 2),
           "draft_n": t.get("draft_n"), "accepted": acc,
           "accept": round(acc / t["draft_n"], 3) if t.get("draft_n") else None,
           "steps": steps,
           "ms_per_step": round(t["predicted_ms"] / steps, 2) if steps else None,
           "content_md5": hashlib.md5(content.encode()).hexdigest(),
           "content_len": len(content)}
    print(json.dumps(row, ensure_ascii=False), flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row

if __name__ == "__main__":
    ctx_tag = sys.argv[1] if len(sys.argv) > 1 else "32k"
    ctx = sys.argv[2] if len(sys.argv) > 2 else "34048"
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    req_file = f"req2_{ctx_tag}_128.json"
    for rnd in range(reps):
        for mode, skel in (("old", OLD_SKEL), ("new", NEW_SKEL)):
            set_skel(skel)
            start(ctx, f"{ctx_tag}_{mode}_r{rnd}")
            req_one(req_file, ctx_tag, mode, -1)  # warmup
            req_one(req_file, ctx_tag, mode, rnd)
