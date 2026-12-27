#!/usr/bin/env python3
"""Helpers for SM8850 (sa1149708) dev-branch QSA 32K A/B."""
import sys, time, os, json, hashlib, subprocess

QADB = "/root/tools/qadb"
D = "/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/s9"
DEV = "/data/local/tmp/mobiinfer"
PKG = f"{DEV}/pkg"
OUT = f"{D}/ab_qsa.jsonl"
META = json.load(open(f"{D}/libs_meta.json"))  # {"stock": md5, "ours": md5}

def sh(cmd, timeout=300):
    return subprocess.run([QADB, "shell", cmd], text=True, capture_output=True, timeout=timeout)

def set_htp(mode):
    src = "lib_orig" if mode == "stock" else "lib_ours"
    sh(f"cp {PKG}/{src}/libggml-htp-v81.so {PKG}/lib/libggml-htp-v81.so", timeout=120)
    sh("sync")
    got = sh(f"md5sum {PKG}/lib/libggml-htp-v81.so").stdout
    if META[mode] not in got:
        raise RuntimeError(f"md5 mismatch {mode}: {got} vs {META[mode]}")
    return True

def start(ctx, tag, extra_env="", n_max=5):
    sh("killall llama-server 2>/dev/null; sleep 2")
    env = "LLAMA_MOE_LOG_EVERY_STEP=1 LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0"
    if extra_env:
        env += " " + extra_env
    cmd = (f"cd {DEV} && rm -f sw_{tag}.log && (nohup env CTX_SIZE={ctx} CTK=q8_0 CTV=q8_0 "
           f"SPEC_DRAFT_N_MAX={n_max} EXTRA_ARGS=\"\" EXTRA_ENV='{env}' "
           f"sh run_qwen4_server.sh > sw_{tag}.log 2>&1 < /dev/null &) ; echo launched")
    sh(f'sh -c "{cmd}"', timeout=30)
    for i in range(180):
        time.sleep(2)
        if 'ok' in sh('curl -s --max-time 3 http://127.0.0.1:8080/health').stdout.lower():
            print(f'[{time.strftime("%H:%M:%S")}] ready {tag} after {(i+1)*2}s', flush=True)
            return True
        if i > 10 and i % 5 == 0:
            tail = sh(f'tail -3 {DEV}/sw_{tag}.log').stdout.strip()[-300:]
            if 'GGML_ASSERT' in tail or 'Segmentation' in tail or 'Aborted' in tail:
                break
    print('FAILED_READY', tag, sh(f'tail -20 {DEV}/sw_{tag}.log').stdout[-2000:], flush=True)
    return False

def req_one(req_file, tag, mode, n_max, rep):
    t0 = time.time()
    r = sh(f"curl -s --max-time 400 http://127.0.0.1:8080/completion -H 'Content-Type: application/json' -d @{DEV}/{req_file}", timeout=430)
    wall = time.time() - t0
    try:
        d = json.loads(r.stdout.strip())
    except Exception:
        print("ERR", tag, r.stdout[:300], r.stderr[:200], flush=True)
        return None
    t = d["timings"]; acc = t.get("draft_n_accepted", 0); steps = t["predicted_n"] - acc
    content = d.get("content", "")
    row = {"tag": tag, "mode": mode, "n_max": n_max, "rep": rep,
           "wall_s": round(wall, 2),
           "prompt_n": t["prompt_n"], "prompt_ms": round(t["prompt_ms"], 1),
           "prefill_tps": round(t.get("prompt_per_second", 0), 1),
           "predicted_n": t["predicted_n"], "predicted_ms": round(t["predicted_ms"], 1),
           "decode_tps": round(t.get("predicted_per_second", 0), 2),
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

def pull(tag):
    with open(f'{D}/sw_{tag}.log', 'wb') as fh:
        subprocess.run([QADB, 'shell', f'cat {DEV}/sw_{tag}.log'], stdout=fh, timeout=180)
