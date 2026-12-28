#!/usr/bin/env python3
import zlib, re, collections, statistics as st
import os
D=os.path.dirname(os.path.abspath(__file__))

def read_tolerant(fn):
    d = zlib.decompressobj(16 + zlib.MAX_WBITS); out = []
    with open(fn, 'rb') as f:
        while True:
            b = f.read(1 << 20)
            if not b: break
            try: out.append(d.decompress(b))
            except zlib.error: break
    return b''.join(out).decode('utf-8', 'replace').splitlines()
PAT=re.compile(r'^(256|128):(\d+):16:1 x \d+:(\d+):2:1')
def load(tag):
    out=collections.defaultdict(list)  # kv -> durations us (prefill q=1024)
    dec=collections.defaultdict(list)
    total=0.0; tmin=0; tmax=0; n=0
    fa_total=0.0
    for l in read_tolerant(f'{D}/prof_prof2_{tag}.txt.gz'):
            p=l.split('\t')
            if len(p)<3: continue
            try:
                ts=int(p[0]); dur=int(p[1])
            except ValueError: continue
            n+=1; total+=dur
            if tmin==0 or ts<tmin: tmin=ts
            if ts>tmax: tmax=ts
            name=p[2].split('|')[0]
            if name!='FLASH_ATTN_EXT': continue
            fa_total+=dur
            parts=p[2].split('|')
            shape=parts[2] if len(parts)>2 else ''
            m=PAT.match(shape)
            if not m: continue
            Dd,q,kv=int(m.group(1)),int(m.group(2)),int(m.group(3))
            if q==1024 and kv>=8192:
                out[(kv,Dd)].append(dur)
            elif q<=8 and kv>=8192:
                dec[(kv,Dd)].append(dur)
    return out,dec,total,fa_total,n,tmin,tmax

S=load('stock'); O=load('ours')
for tag,R in (('stock',S),('ours',O)):
    out,dec,total,fa_total,n,tmin,tmax=R
    print(f'== {tag}: ops={n} total_wall={total/1e6:.1f}s fa_total={fa_total/1e6:.2f}s')

# prefill per-kv breakdown (32K prefix: q=1024 & kv>=8192)
def agg(out):
    byk=collections.defaultdict(float)
    for (kv,Dd),v in out.items():
        byk[kv]+=sum(v)/1000.0  # ms
    return byk
bs,bo=agg(S[0]),agg(O[0])
print('\n32K prefill FA per kv-batch (ms, all 256/128-dim layers):')
print('kv        stock_ms   ours_ms    delta_ms')
for kv in sorted(bs):
    s,o=bs[kv],bo[kv]
    print(f'{kv:8d}  {s:9.1f}  {o:9.1f}  {o-s:+8.1f}')
tot_s=sum(v for k,v in bs.items() if k<24576); tot_o=sum(v for k,v in bo.items() if k<24576)
hi_s=sum(v for k,v in bs.items() if k>=24576); hi_o=sum(v for k,v in bo.items() if k>=24576)
print(f'\nsum kv<24576 : stock {tot_s:.1f} ms  ours {tot_o:.1f} ms  delta {tot_o-tot_s:+.1f}')
print(f'sum kv>=24576: stock {hi_s:.1f} ms  ours {hi_o:.1f} ms  delta {hi_o-hi_s:+.1f} ({100*(hi_o-hi_s)/hi_s:+.2f}%)')

# decode FA on 32K (kv>=33792)
for tag,R in (('stock',S),('ours',O)):
    dec=R[1]
    d=collections.defaultdict(float); cnt=collections.Counter()
    for (kv,Dd),v in dec.items():
        d[(kv,Dd)]=sum(v)/1000.0; cnt[(kv,Dd)]=len(v)
    print('decode', tag, {k:(round(v,1),cnt[k]) for k,v in sorted(d.items())})

# also dump per-kv FA ms to csv for the figure script
import csv as _csv
with open(f'{D}/prof2_per_kv.csv','w',newline='') as f:
    w=_csv.writer(f); w.writerow(['kv','stock_ms','ours_ms'])
    for kv in sorted(bs):
        w.writerow([kv, round(bs[kv],2), round(bo[kv],2)])
print('wrote prof2_per_kv.csv')
