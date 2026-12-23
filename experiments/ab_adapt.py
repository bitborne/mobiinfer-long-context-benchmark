#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spec_sweep import start, req_one
if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    req = "req2_32k_128.json"
    for r in range(reps):
        for mode, nmax, dd in (("adapt_chain", 5, False), ("adapt_ddtree", 8, True)):
            tag = f"32k_{mode}_r{r}"
            start("34048", tag, extra_env="", n_max=nmax, ddtree=dd)
            req_one(req, tag, mode, nmax, -1)
            req_one(req, tag, mode, nmax, r)
