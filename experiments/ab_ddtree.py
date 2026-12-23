#!/usr/bin/env python3
"""Interleaved A/B: chain n5 vs DDTree n8 at 32K / 16K, adaptive off."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spec_sweep import start, req_one

if __name__ == "__main__":
    ctx_tag = sys.argv[1]; ctx = sys.argv[2]; reps = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    req = f"req2_{ctx_tag}_128.json"
    for r in range(reps):
        for mode, nmax, dd, extra in (
            ("chain_n5", 5, False, "LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0"),
            ("ddtree_n8", 8, True, "LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0"),
        ):
            tag = f"{ctx_tag}_{mode}_ab{r}"
            start(ctx, tag, extra, nmax, dd)
            req_one(req, tag, mode, nmax, -1)
            req_one(req, tag, mode, nmax, r)
