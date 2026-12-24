#!/usr/bin/env python3
import sys, time
sys.path.insert(0, '/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/s8')
import lib
from lib import *

S.OUT = f'{D}/ab_fa.jsonl'
ctx_tag, ctx, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3])
modes = ['stock', 'fa']
for r in range(rounds):
    for m in modes:
        tag = f'afa_{ctx_tag}_{m}_r{r}'
        htp = 'fa' if m == 'fa' else 'stock'
        set_libs('stock', htp, 'stock')
        if not start(ctx, tag, 'LLAMA_MOE_LOG_EVERY_STEP=1'):
            pull(tag); continue
        S.req_one(f'req2_{ctx_tag}_128.json', tag, m, 5, -1)
        S.req_one(f'req2_{ctx_tag}_128.json', tag, m, 5, r)
        pull(tag)
        print('ROUND_DONE', tag, flush=True)
