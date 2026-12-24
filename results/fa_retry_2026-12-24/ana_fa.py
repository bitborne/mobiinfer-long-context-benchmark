import gzip, re, sys, collections, statistics as st
for tag in ('stock_fa', 'stock_stock'):
    fn = f'prof_prof_32k_{tag}.txt.gz'
    rows = []
    for line in gzip.open(fn, 'rt', errors='ignore'):
        p = line.rstrip('\n').split('\t')
        if len(p) < 3: continue
        try: t, d = int(p[0]), int(p[1])
        except ValueError: continue
        rows.append((t, d, p[2]))
    b = [i for i, r in enumerate(rows) if 'model.input_embed' in r[2]]
    graphs = [rows[b[k]:b[k+1]] for k in range(len(b)-1)] + [rows[b[-1]:]]
    dec = [g for g in graphs if '2048:1:6:1 -> 2048:4:6:1' in g[0][2]]
    print('==', tag, 'graphs', len(graphs), 'decode graphs', len(dec))
    # all 256-dim FA calls in target part of decode graphs
    fa256 = []
    per_step = []
    for g in dec:
        k = next((j for j, (t, d, f) in enumerate(g) if 'inp_noise_embd' in f), len(g))
        vals = [d/1000 for t, d, f in g[:k] if f.startswith('FLASH_ATTN_EXT') and f.split('|')[2].startswith('256')]
        per_step.append(vals)
        fa256 += vals
    v = sorted(fa256)
    print('  n=', len(v), 'min %.3f p10 %.3f med %.3f p90 %.3f max %.3f' % (v[0], v[len(v)//10], v[len(v)//2], v[len(v)*9//10], v[-1]))
    # histogram by 0.2 ms bins up to 4
    h = collections.Counter(round(x*5)/5 for x in fa256)
    print('  hist:', ' '.join('%s:%d' % (k, h[k]) for k in sorted(h)))
    # cluster by threshold 1.2 ms
    thr = float(sys.argv[1]) if len(sys.argv) > 1 else 1.2
    lo = [x for x in fa256 if x < thr]; hi = [x for x in fa256 if x >= thr]
    print('  fast(<%.1f) n=%d mean %.3f | slow n=%d mean %s (%.1f%%)' % (thr, len(lo), st.mean(lo) if lo else 0, len(hi), ('%.3f' % st.mean(hi)) if hi else '-', 100*len(hi)/len(fa256)))
    # per step fallback counts
    fb = [sum(1 for x in step if x >= thr) for step in per_step]
    print('  steps', len(per_step), 'fallback/step mean %.2f' % st.mean(fb), 'sequence:', ''.join(str(min(x,9)) for x in fb))
    print('  target FA sum/step %.2f ms (all 10-layer calls)' % (sum(sum(step) for step in per_step)/max(1,len(per_step))))
