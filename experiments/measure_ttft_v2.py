#!/usr/bin/env python3
"""Measure TTFT via streaming /completion over adb.

Starts `adb shell curl -sN ...` and timestamps the first SSE `data:` chunk
with non-empty content. Includes adb process startup overhead (~0.1-0.2 s).

Usage:
  QADB="adb -H 127.0.0.1 -P 5037" python3 experiments/measure_ttft_v2.py 1k 2k 4k
"""
import json, os, shlex, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "ttft_v2.jsonl"
QADB = shlex.split(os.environ.get("QADB", "adb"))
DEVICE_DIR = os.environ.get("DEVICE_DIR", "/data/local/tmp/mobiinfer").rstrip("/")
PORT = os.environ.get("PORT", "8080")


def measure(tag):
    req = f"{DEVICE_DIR}/req2_{tag}_stream.json"
    cmd = QADB + ["shell",
                  f"curl -sN --max-time 120 http://127.0.0.1:{PORT}/completion "
                  f"-H 'Content-Type: application/json' -d @{req}"]
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
    t_first, first_text, lines = None, "", []
    for line in p.stdout:
        lines.append(line)
        if t_first is None and line.startswith("data: "):
            try:
                d = json.loads(line[6:])
                c = d.get("content") or (d.get("choices", [{}])[0].get("text") if d.get("choices") else "")
                if c:
                    t_first = time.time()
                    first_text = c
            except Exception:
                pass
    p.wait()
    t_end = time.time()
    return {
        "tag": tag,
        "ttft_s": round(t_first - t0, 3) if t_first else None,
        "wall_s": round(t_end - t0, 3),
        "first_text": first_text,
        "n_lines": len(lines),
    }


if __name__ == "__main__":
    tags = sys.argv[1:] or ["1k", "2k", "4k"]
    out = []
    for rep in range(2):
        for tag in tags:
            r = measure(tag)
            r["rep"] = rep
            print(json.dumps(r, ensure_ascii=False), flush=True)
            out.append(r)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "a") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
