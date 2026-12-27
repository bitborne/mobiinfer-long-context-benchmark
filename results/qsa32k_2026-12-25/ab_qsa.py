#!/usr/bin/env python3
import sys, time
sys.path.insert(0, '/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/s9')
from lib9 import *

ctx_tag, ctx, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3])
start_r = int(sys.argv[5]) if len(sys.argv) > 5 else 0
modes = sys.argv[4].split(',') if len(sys.argv) > 4 else ['stock', 'ours']
for r in range(start_r, start_r + rounds):
    order = modes if r % 2 == 0 else modes[::-1]   # alternate order across rounds
    for m in order:
        tag = f'qsa_{ctx_tag}_{m}_r{r}'
        set_htp('stock' if m == 'stock' else 'ours')
        if not start(ctx, tag):
            pull(tag); continue
        req_one(f'req2_{ctx_tag}_128.json', tag, m, 5, -1)   # warmup
        req_one(f'req2_{ctx_tag}_128.json', tag, m, 5, r)    # measured
        pull(tag)
        print('ROUND_DONE', tag, flush=True)
