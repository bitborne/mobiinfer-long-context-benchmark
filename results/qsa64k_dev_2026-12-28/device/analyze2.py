#!/usr/bin/env python3
import json, math, statistics as st, sys, collections
rows = [json.loads(l) for l in open('/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/dev64k/ab_groupb.jsonl')]
prefix = sys.argv[1] if len(sys.argv) > 1 else 'ab2_32k'
rr = [r for r in rows if r['tag'].startswith(prefix)]
print('rows', len(rr))
by = collections.defaultdict(dict)
for r in rr:
    by[r['rep']][r['mode']] = r
pairs = [(k, v['stock'], v['ours']) for k, v in sorted(by.items()) if 'stock' in v and 'ours' in v]
for k, s, o in pairs:
    print(f"r{k}: stock prompt_ms={s['prompt_ms']:.1f} md5={s['content_md5'][:8]} acc={s['accepted']}/{s['draft_n']} | ours prompt_ms={o['prompt_ms']:.1f} md5={o['content_md5'][:8]} acc={o['accepted']}/{o['draft_n']} | d={o['prompt_ms']-s['prompt_ms']:+.1f} ms")
if pairs:
    ds = [o['prompt_ms'] - s['prompt_ms'] for _, s, o in pairs]
    ms = st.mean(s['prompt_ms'] for _, s, o in pairs)
    mo = st.mean(o['prompt_ms'] for _, s, o in pairs)
    print(f"stock mean {ms:.1f} ms, ours mean {mo:.1f} ms, delta {mo-ms:+.1f} ms ({(mo-ms)/ms*100:+.2f}%)")
    print(f"paired diff mean {st.mean(ds):+.1f}, sd {st.stdev(ds) if len(ds)>1 else 0:.1f}, all faster={sum(d<0 for d in ds)}/{len(ds)}")
    print('md5 all equal:', all(s['content_md5']==o['content_md5'] for _,s,o in pairs))
    for m in ('stock','ours'):
        v=[x[m]['ms_per_step'] for x in [ (s,o) for _,s,o in pairs] for x in []]
    print('decode ms/step stock', [round(s['ms_per_step'],2) for _,s,o in pairs])
    print('decode ms/step ours ', [round(o['ms_per_step'],2) for _,s,o in pairs])
