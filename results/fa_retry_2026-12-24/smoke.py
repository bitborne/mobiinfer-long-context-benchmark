#!/usr/bin/env python3
import sys, time
sys.path.insert(0, '/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/s8')
from lib import *
ctx_tag, ctx, llama, htp = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
tag = f'smoke_{ctx_tag}_{llama}_{htp}'
set_libs(llama, htp)
if not start(ctx, tag, 'LLAMA_MOE_LOG_EVERY_STEP=1'):
    pull(tag); sys.exit(1)
r = S.req_one(f'req2_{ctx_tag}_128.json', tag, f'{llama}+{htp}', 5, -1)
pull(tag)
print('RESULT', r)
