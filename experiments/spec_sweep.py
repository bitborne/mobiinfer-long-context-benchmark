#!/usr/bin/env python3
"""Speculative decoding sweep: draft width n_max and DDTree on Qwen4 CLI server."""
import json, hashlib, os, shlex, subprocess, sys, time
QADB = shlex.split(os.environ.get("QADB", "adb"))
DEV = os.environ.get("DEVICE_DIR", "/data/local/tmp/mobiinfer").rstrip("/")
OUT = os.path.join(os.environ.get("RESULTS_DIR", "results/followup_2026-12-23"), "spec_sweep_results.jsonl")

def sh(cmd, timeout=300):
    return subprocess.run(QADB + ["shell", cmd], text=True, capture_output=True, timeout=timeout)

def loadavg():
    return sh("cat /proc/loadavg").stdout.strip().split()[0]

def start(ctx, tag, extra_env="", n_max=5, ddtree=False):
    sh("killall llama-server 2>/dev/null; sleep 1")
    dd = 'EXTRA_ARGS="--spec-ddtree"' if ddtree else 'EXTRA_ARGS=""'
    env_extra = f"SPEC_DRAFT_N_MAX={n_max} {dd} "
    if extra_env:
        env_extra += extra_env
    cmd = (f"cd {DEV} && rm -f sw_{tag}.log && "
           f"(nohup env CTX_SIZE={ctx} CTK=q8_0 CTV=q8_0 {env_extra} "
           f"EXTRA_ENV='LLAMA_Q4_QSA_ROW_FA=0' "
           f"sh run_qwen4_server.sh > sw_{tag}.log 2>&1 < /dev/null &) ; echo launched")
    sh(f'sh -c "{cmd}"', timeout=30)
    for i in range(90):
        time.sleep(2)
        rr = sh("curl -s --max-time 3 http://127.0.0.1:8080/health")
        if 'ok' in rr.stdout.lower():
            print(f"[{time.strftime('%H:%M:%S')}] ready {tag} after {(i+1)*2}s", flush=True)
            return True
    raise RuntimeError(f"server {tag} not ready")

def req_one(req_file, tag, mode, n_max, rep):
    t0 = time.time()
    r = sh(f"curl -s --max-time 300 http://127.0.0.1:8080/completion -H 'Content-Type: application/json' -d @{DEV}/{req_file}", timeout=330)
    wall = time.time() - t0
    try:
        d = json.loads(r.stdout.strip())
    except Exception:
        print("ERR", tag, r.stdout[:300], r.stderr[:200], flush=True)
        return None
    t = d["timings"]; acc = t.get("draft_n_accepted", 0); steps = t["predicted_n"] - acc
    content = d.get("content", "")
    row = {"tag": tag, "mode": mode, "n_max": n_max, "rep": rep,
           "wall_s": round(wall, 2), "load1": loadavg(),
           "prompt_n": t["prompt_n"], "prompt_ms": round(t["prompt_ms"], 1),
           "prefill_tps": round(t["prompt_per_second"], 1),
           "predicted_n": t["predicted_n"], "predicted_ms": round(t["predicted_ms"], 1),
           "decode_tps": round(t["predicted_per_second"], 2),
           "draft_n": t.get("draft_n"), "accepted": acc,
           "accept": round(acc / t["draft_n"], 3) if t.get("draft_n") else None,
           "steps": steps,
           "tokens_per_step": round(t["predicted_n"] / steps, 2) if steps else None,
           "ms_per_step": round(t["predicted_ms"] / steps, 2) if steps else None,
           "content_md5": hashlib.md5(content.encode()).hexdigest(),
           "content_len": len(content)}
    print(json.dumps(row, ensure_ascii=False), flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row

def run_config(ctx, ctx_tag, tag, mode, n_max, reps, extra_env="", ddtree=False):
    start(ctx, tag, extra_env, n_max, ddtree)
    req_file = f"req2_{ctx_tag}_128.json"
    req_one(req_file, tag, mode, n_max, -1)  # warmup
    for r in range(reps):
        req_one(req_file, tag, mode, n_max, r)

if __name__ == "__main__":
    ctx_tag = sys.argv[1] if len(sys.argv) > 1 else "32k"
    ctx = sys.argv[2] if len(sys.argv) > 2 else "34048"
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    what = sys.argv[4] if len(sys.argv) > 4 else "nmax"
    if what == "nmax":
        for n in (3, 4, 5, 6, 8):
            run_config(ctx, ctx_tag, f"{ctx_tag}_n{n}", "nmax", n, reps,
                       extra_env="LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0")
    elif what == "adapt":
        # adaptive on (default)
        run_config(ctx, ctx_tag, f"{ctx_tag}_adapt_n5", "adapt", 5, reps)
    elif what == "ddtree":
        for n in (5, 8):
            run_config(ctx, ctx_tag, f"{ctx_tag}_ddtree_n{n}", "ddtree", n, reps,
                       extra_env="LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0", ddtree=True)
