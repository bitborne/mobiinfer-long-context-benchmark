#!/usr/bin/env python3
"""Paired 32K A/B with prompt-cache reuse: one full 32K prefill per server,
then K decode-only samples (~3.3s prefill remainder + 2.7s decode each)."""
import sys, time
sys.path.insert(0, '/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/s9')
from lib9 import *
import lib9
lib9.OUT = D + '/ab_cache.jsonl'

ctx_tag, ctx, rounds, K = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
modes = sys.argv[5].split(',') if len(sys.argv) > 5 else ['stock', 'ours']
for r in range(rounds):
    order = modes if r % 2 == 0 else modes[::-1]
    for m in order:
        tag = f'qc_{ctx_tag}_{m}_r{r}'
        set_htp('stock' if m == 'stock' else 'ours')
        if not start(ctx, tag):
            pull(tag); continue
        req_one(f'req2_{ctx_tag}_128.json', tag, m, 5, -1)      # full prefill, fills prompt cache
        for k in range(K):
            req_one(f'req2_{ctx_tag}_cache.json', tag, m, 5, k)
        pull(tag)
        print('ROUND_DONE', tag, flush=True)
