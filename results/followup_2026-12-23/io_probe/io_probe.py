#!/usr/bin/env python3
"""MoE expert-miss I/O probe: per-step logging + memory sampling."""
import json, subprocess, sys, time, os, threading
sys.path.insert(0, "/workspace/mobiinfer_task/sparse_exp")
import spec_sweep as S
S.OUT = "/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/io/io_probe.jsonl"

def meminfo():
    r = S.sh("grep -E 'MemAvailable|MemFree|^Cached' /proc/meminfo; pidof llama-server | xargs -I{} sh -c 'grep -E \"VmRSS|RssFile|RssAnon\" /proc/{}/status'")
    return r.stdout.strip().replace("\n", " | ")

if __name__ == "__main__":
    ctx_tag, ctx = sys.argv[1], sys.argv[2]
    label = sys.argv[3]
    extra = sys.argv[4] if len(sys.argv) > 4 else ""
    reps = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    tag = f"io_{ctx_tag}_{label}"
    S.start(ctx, tag, "LLAMA_MOE_LOG_EVERY_STEP=1 " + extra, 5, False)
    print("MEM after load:", meminfo(), flush=True)
    stop = False
    samples = []
    def sampler():
        while not stop:
            samples.append(meminfo()); time.sleep(4)
    th = threading.Thread(target=sampler, daemon=True); th.start()
    req = f"req2_{ctx_tag}_128.json"
    S.req_one(req, tag, label, 5, -1)
    for r in range(reps):
        S.req_one(req, tag, label, 5, r)
    stop = True; th.join(timeout=10)
    print("MEM samples (last 3):", samples[-3:], flush=True)
    os.system(f"/root/tools/qadb shell cat {S.DEV}/sw_{tag}.log > /root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/io/sw_{tag}.log")
    print("pulled log", flush=True)
