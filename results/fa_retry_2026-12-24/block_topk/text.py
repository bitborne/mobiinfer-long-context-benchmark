#!/usr/bin/env python3
import sys, json, time
sys.path.insert(0, '/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/s8')
from lib import *

ctx_tag, ctx, llama, htp, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
tag = f'txt_{ctx_tag}_{llama}_{htp}'
set_libs(llama, htp)
if not start(ctx, tag, 'LLAMA_MOE_LOG_EVERY_STEP=1'):
    pull(tag); sys.exit(1)
for rep in (-1, 0):
    r = S.sh(f"curl -s --max-time 300 http://127.0.0.1:8080/completion -H 'Content-Type: application/json' -d @{DEV}/req2_{ctx_tag}_128.json", timeout=330)
    d = json.loads(r.stdout.strip())
    t = d['timings']
    print(rep, 'prompt_ms', round(t['prompt_ms'],1), 'predicted_ms', round(t['predicted_ms'],1), 'tokens', t['predicted_n'], 'acc', t.get('draft_n_accepted'), '/', t.get('draft_n'), 'text_len', len(d.get('content','')))
    if rep == 0:
        open(out, 'w').write(d.get('content',''))
pull(tag)
