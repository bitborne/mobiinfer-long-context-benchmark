#!/usr/bin/env python3
"""Baseline measurement against on-device llama-server via adb.

Sends requests from inside the phone (`adb shell curl http://127.0.0.1:8080/...`)
so timing is not affected by the host-device link.

Usage:
  QADB="adb -H 127.0.0.1 -P 5037" python3 experiments/bench_v2.py 1k 2k 4k
  # or with a custom adb wrapper:
  QADB=/path/to/qadb python3 experiments/bench_v2.py 1k 2k 4k

Environment:
  QADB            adb command (default: adb)
  DEVICE_DIR      working dir on phone (default: /data/local/tmp/mobiinfer)
  PORT            llama-server port on phone (default: 8080)
"""
import json, os, shlex, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "baseline_v2.jsonl"
QADB = shlex.split(os.environ.get("QADB", "adb"))
DEVICE_DIR = os.environ.get("DEVICE_DIR", "/data/local/tmp/mobiinfer").rstrip("/")
PORT = os.environ.get("PORT", "8080")


def sh(cmd, timeout=320):
    return subprocess.run(QADB + ["shell", cmd], text=True, capture_output=True, timeout=timeout)


def run(tag, rep):
    req = f"{DEVICE_DIR}/req2_{tag}_128.json"
    t0 = time.time()
    r = sh(f"curl -s --max-time 300 http://127.0.0.1:{PORT}/completion "
           f"-H 'Content-Type: application/json' -d @{req}")
    wall = time.time() - t0
    try:
        d = json.loads(r.stdout.strip())
    except Exception:
        print("ERR", tag, rep, r.stdout[:200], r.stderr[:100])
        return None
    t = d["timings"]
    acc = t.get("draft_n_accepted", 0)
    dn = t.get("draft_n", 0)
    steps = t["predicted_n"] - acc
    row = {
        "tag": tag, "rep": rep, "wall_s": round(wall, 2),
        "prompt_n": t["prompt_n"], "cache_n": t["cache_n"],
        "prompt_ms": round(t["prompt_ms"], 1),
        "prefill_tps": round(t["prompt_per_second"], 1),
        "predicted_n": t["predicted_n"], "predicted_ms": round(t["predicted_ms"], 1),
        "decode_tps": round(t["predicted_per_second"], 2),
        "draft_n": dn, "draft_n_accepted": acc,
        "draft_accept": round(acc / dn, 3) if dn else None,
        "steps": steps,
        "ms_per_step": round(t["predicted_ms"] / steps, 2) if steps else None,
        "output_head": d.get("content", "")[:80],
    }
    print(json.dumps(row, ensure_ascii=False), flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tags = sys.argv[1:] or ["1k", "2k", "4k", "8k", "16k", "32k"]
    # one warmup per tag (rep=-1, excluded from summary), then interleaved measured reps
    for tag in tags:
        run(tag, -1)
    # 3 measured reps per tag in the recorded session; set REPS env to override
    reps = int(os.environ.get("REPS", "3"))
    for rep in range(reps):
        for tag in tags:
            run(tag, rep)
