import gzip, sys, collections, statistics as st
for fn in sys.argv[2:]:
    rows=[]
    for line in gzip.open(fn,'rt',errors='ignore'):
        p=line.rstrip('\n').split('\t')
        if len(p)<3: continue
        try: t,d=int(p[0]),int(p[1])
        except ValueError: continue
        rows.append((t,d,p[2]))
    b=[i for i,r in enumerate(rows) if 'model.input_embed' in r[2]]
    graphs=[rows[b[k]:b[k+1]] for k in range(len(b)-1)]+[rows[b[-1]:]]
    dec=[g for g in graphs if '2048:1:6:1 -> 2048:4:6:1' in g[0][2]]
    fa=[]; per=[]
    for g in dec:
        k=next((j for j,(t,d,f) in enumerate(g) if 'inp_noise_embd' in f), len(g))
        v=[d/1000 for t,d,f in g[:k] if f.startswith('FLASH_ATTN_EXT') and f.split('|')[2].startswith('256')]
        fa+=v; per.append(v)
    v=sorted(fa)
    h=collections.Counter(round(x*5)/5 for x in fa)
    # split by gap: find biggest jump in sorted values
    lo=[x for x in v if x<1.2]; hi=[x for x in v if x>=1.2]
    # also total FA per step
    tot=sum(sum(x) for x in per)/max(1,len(per))
    print('==', fn.split('prof_')[-1], 'dec graphs', len(dec), 'FA calls', len(v))
    print('   hist:', ' '.join('%s:%d'%(k,h[k]) for k in sorted(h)))
    print('   <1.2: n=%d mean %.3f | >=1.2: n=%d mean %s | FA total/step %.2f ms' % (len(lo), st.mean(lo) if lo else 0, len(hi), ('%.3f'%st.mean(hi)) if hi else '-', tot))
    # sum of target ops per step vs FA
    dsp=sum(sum(r[1] for r in g)/1000 for g in dec)/max(1,len(dec))
    print('   DSP total/step %.1f ms' % dsp)
