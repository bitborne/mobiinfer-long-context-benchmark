#!/usr/bin/env python3
import sys
sys.path.insert(0, '/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/dev64k')
from lib64 import *

mode = sys.argv[1]          # stock | ours
ctx_tag = sys.argv[2]       # 4k | 16k | 32k
ctx = sys.argv[3]           # 8192 | 16384 | 34048
spec_off = len(sys.argv) > 4 and sys.argv[4] == 'spec_off'
tag = f'one_{ctx_tag}_{mode}' + ('_so' if spec_off else '')
set_htp(mode)
ok = start(ctx, tag, 'SPEC_OFF=1' if spec_off else '')
if not ok:
    pull(tag); sys.exit(1)
req_one(f'req2_{ctx_tag}_128.json', tag, mode, 5, 0)
pull(tag)
print('ONE_DONE', tag, flush=True)
