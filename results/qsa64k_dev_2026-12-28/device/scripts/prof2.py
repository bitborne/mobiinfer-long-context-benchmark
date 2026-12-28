#!/usr/bin/env python3
import sys, time, subprocess
sys.path.insert(0, '/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/dev64k')
from lib64 import *

mode = sys.argv[1]
tag = f'prof2_{mode}'
prof = f'{DEV}/prof_{tag}.txt'
set_htp('stock' if mode == 'stock' else 'ours')
env = f'GGML_HEXAGON_PROFILE=1 LLAMA_Q4_DSP_PROFILE_PATH={prof}'
if not start('34048', tag, env):
    pull(tag); sys.exit(1)
for req in ('req2_4k_128.json', 'req2_32k_128.json'):
    t0 = time.time()
    r = sh(f"curl -s --max-time 900 http://127.0.0.1:8080/completion -H 'Content-Type: application/json' -d @{DEV}/{req}", timeout=930)
    print(mode, req, 'wall %.1f' % (time.time()-t0), 'len', len(r.stdout), flush=True)
pull(tag)
sh(f'gzip -1 -c {prof} > {prof}.gz', timeout=600)
with open(f'{D}/prof_{tag}.txt.gz', 'wb') as fh:
    subprocess.run([QADB, 'exec-out', 'cat', f'{prof}.gz'], stdout=fh, timeout=1200)
sh(f'rm -f {prof} {prof}.gz')
print('PROF_DONE', tag, flush=True)
