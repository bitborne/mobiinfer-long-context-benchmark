#!/usr/bin/env python3
import sys
sys.path.insert(0, '/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/dev64k')
from lib64 import *

mode = sys.argv[1]
tag = f'specoff32k_{mode}' + (sys.argv[2] if len(sys.argv) > 2 else '')
set_htp('stock' if mode == 'stock' else 'ours')
ok = start('34048', tag, 'SPEC_OFF=1')
if not ok:
    pull(tag); sys.exit(1)
req_one('req2_32k_128.json', tag, mode, 5, 0)
pull(tag)
print('DIAG_DONE', tag, flush=True)
