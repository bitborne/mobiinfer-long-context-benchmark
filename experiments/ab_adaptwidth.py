#!/usr/bin/env python3
"""Adaptive draft width controller (LLAMA_SPEC_ADAPTIVE=1) comparison.

Configs:
  chain_n5_io      : n_max=5, default io-adaptive only (legacy width adaptive OFF, default)
  chain_n5_adw     : n_max=5, LLAMA_SPEC_ADAPTIVE=1 (io-adaptive also on by default)
  chain_n5_adw_ioff: n_max=5, LLAMA_SPEC_ADAPTIVE=1, LLAMA_SPEC_IO_ADAPTIVE=0 (width adaptive only)
  ddtree_n8_adw    : n_max=8, --spec-ddtree, LLAMA_SPEC_ADAPTIVE=1
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spec_sweep import start, req_one

CFGS = [
    ("chain_n5_io", 5, False, ""),
    ("chain_n5_adw", 5, False, "LLAMA_SPEC_ADAPTIVE=1"),
    ("chain_n5_adw_ioff", 5, False, "LLAMA_SPEC_ADAPTIVE=1 LLAMA_SPEC_IO_ADAPTIVE=0"),
    ("ddtree_n8_adw", 8, True, "LLAMA_SPEC_ADAPTIVE=1"),
]

if __name__ == "__main__":
    ctx_tag = sys.argv[1]; ctx = sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    req = f"req2_{ctx_tag}_128.json"
    for r in range(reps):
        for mode, nmax, dd, extra in CFGS:
            tag = f"{ctx_tag}_{mode}_aw{r}"
            start(ctx, tag, extra, nmax, dd)
            req_one(req, tag, mode, nmax, -1)
            req_one(req, tag, mode, nmax, r)
