#!/usr/bin/env python3
"""Helpers: switch libs on device and (re)start the Qwen4 server."""
import sys, time, os, subprocess, shlex
sys.path.insert(0, '/workspace/mobiinfer_task/sparse_exp')
import spec_sweep as S

D = '/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/s8'
DEV = '/data/local/tmp/mobiinfer'
PKG = f'{DEV}/pkg'
S.OUT = f'{D}/res.jsonl'

MD5 = {
  'libllama.so': {'stock': 'ab877b11651bc76288542346f7ad9938', 'topk': 'b55eef08eec801d7e41e9f1bf2b562fd',
                  'la': '893d66df5178b6e4fa3d298e5c141be8'},
  'libggml-htp-v81.so': {'stock': '72faebe5017a0eb8735e464eb9f179fd', 'fa': '01fae3eeeddf191e6d59b37a1f11ecf3'},
  'libllama-common.so': {'stock': '40b769d5bc4bc04f5e3a78555c341f2a', 'la': 'cc2066b5d439d3c3a2aeaeea0cb54042'},
}

def set_libs(llama='stock', htp='stock', common='stock'):
    for fn, which in (('libllama.so', llama), ('libggml-htp-v81.so', htp), ('libllama-common.so', common)):
        d = 'lib_orig' if which == 'stock' else {'topk': 'lib_ours_topk', 'fa': 'lib_ours_fa', 'la': 'lib_la'}[which]
        S.sh(f'cp {PKG}/{d}/{fn} {PKG}/lib/{fn}', timeout=120)
    S.sh('sync')
    got = S.sh(f'md5sum {PKG}/lib/libllama.so {PKG}/lib/libggml-htp-v81.so {PKG}/lib/libllama-common.so').stdout
    for fn, which in (('libllama.so', llama), ('libggml-htp-v81.so', htp), ('libllama-common.so', common)):
        if MD5[fn][which] not in got:
            raise RuntimeError(f'md5 mismatch {fn} {which}: {got}')
    return True

def start(ctx, tag, extra_env=''):
    S.sh('killall llama-server 2>/dev/null; sleep 2')
    cmd = (f"cd {DEV} && rm -f sw_{tag}.log && (nohup env CTX_SIZE={ctx} CTK=q8_0 CTV=q8_0 SPEC_DRAFT_N_MAX=5 EXTRA_ARGS=\"\" "
           f"EXTRA_ENV='{extra_env}' sh run_qwen4_server.sh > sw_{tag}.log 2>&1 < /dev/null &) ; echo launched")
    S.sh(f'sh -c "{cmd}"', timeout=30)
    for i in range(150):
        time.sleep(2)
        if 'ok' in S.sh('curl -s --max-time 3 http://127.0.0.1:8080/health').stdout.lower():
            print(f'[{time.strftime("%H:%M:%S")}] ready {tag} after {(i+1)*2}s', flush=True)
            return True
        if i > 10 and i % 5 == 0:
            tail = S.sh(f'tail -3 {DEV}/sw_{tag}.log').stdout.strip()[-300:]
            if 'GGML_ASSERT' in tail or 'Segmentation' in tail or 'Aborted' in tail:
                break
    print('FAILED_READY', tag, S.sh(f'tail -12 {DEV}/sw_{tag}.log').stdout[-1500:], flush=True)
    return False

def pull(tag):
    with open(f'{D}/sw_{tag}.log', 'wb') as fh:
        subprocess.run(['/root/tools/qadb', 'shell', f'cat {DEV}/sw_{tag}.log'], stdout=fh, timeout=120)
