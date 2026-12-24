#!/usr/bin/env python3
import sys, time, subprocess
sys.path.insert(0, '/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/s8')
from lib import *
ctx_tag, ctx, llama, htp = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
tag = f'prof_{ctx_tag}_{llama}_{htp}'
set_libs(llama, htp)
prof = f'{DEV}/prof_{tag}.txt'
env = f'LLAMA_MOE_LOG_EVERY_STEP=1 GGML_HEXAGON_PROFILE=1 LLAMA_Q4_DSP_PROFILE_PATH={prof}'
if not start(ctx, tag, env):
    pull(tag); sys.exit(1)
for rep in (-1, 0):
    t0=time.time()
    r = S.sh(f"curl -s --max-time 400 http://127.0.0.1:8080/completion -H 'Content-Type: application/json' -d @{DEV}/req2_{ctx_tag}_128.json", timeout=430)
    print('req', rep, 'wall %.1f'%(time.time()-t0), flush=True)
pull(tag)
S.sh(f'gzip -1 -c {prof} > {prof}.gz; ls -la {prof}.gz', timeout=180)
with open(f'{D}/prof_{tag}.txt.gz', 'wb') as fh:
    subprocess.run(['/root/tools/qadb', 'exec-out', 'cat', f'{prof}.gz'], stdout=fh, timeout=600)
S.sh(f'rm -f {prof} {prof}.gz')
print('pulled', f'{D}/prof_{tag}.txt.gz', flush=True)
