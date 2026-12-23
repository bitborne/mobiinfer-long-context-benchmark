import re,sys,statistics as st
f=sys.argv[1]
rows=[]
for line in open(f,errors='ignore'):
    m=re.search(r'\[moe-ssd\] (prefill|decode) #(\d+) tok=(\d+)',line)
    if not m: continue
    tok=int(m.group(3))
    if tok<2 or tok>9: continue
    d={'tok':tok}
    for k in ['pmgmt','pread_wall','pread_sum','install','pmgmt_other','miss','bytes','calls','interval_ms','span','unique/l','pfwait','nth','zerocopy']:
        mm=re.search(re.escape(k)+r'=(-?[\d.]+)',line)
        d[k]=float(mm.group(1)) if mm else None
    rows.append(d)
# keep the last request's decode: split by big interval (prefill gap)
segs=[];cur=[]
for r in rows:
    if r['interval_ms'] and r['interval_ms']>2000 and cur:
        segs.append(cur);cur=[]
    cur.append(r)
segs.append(cur)
print('segments',[len(s) for s in segs])
seg=segs[-1][2:]
n=len(seg)
def avg(k): 
    v=[x[k] for x in seg if x[k] is not None]; return st.mean(v) if v else float('nan')
print('steps',n,'spans',set(x['span'] for x in seg))
for k in ['interval_ms','pmgmt','install','pmgmt_other','pread_wall','pread_sum','miss','bytes','calls','unique/l','nth','zerocopy']:
    v=[x[k] for x in seg if x[k] is not None]
    if v: print('  %-12s avg %7.2f med %7.2f p10 %7.2f p90 %7.2f'%(k,st.mean(v),st.median(v),sorted(v)[len(v)//10],sorted(v)[len(v)*9//10]))
# regression of interval on install
xs=[x['install'] for x in seg]; ys=[x['interval_ms'] for x in seg]; ms=[x['miss'] for x in seg]
import numpy as np
A=np.vstack([xs,np.ones(n)]).T; c=np.linalg.lstsq(A,ys,rcond=None)[0]
print('interval = %.2f*install + %.1f   corr %.2f'%(c[0],c[1],np.corrcoef(xs,ys)[0,1]))
A=np.vstack([ms,np.ones(n)]).T; c=np.linalg.lstsq(A,ys,rcond=None)[0]
print('interval = %.3f*miss + %.1f   corr %.2f'%(c[0],c[1],np.corrcoef(ms,ys)[0,1]))
A=np.vstack([ms,np.ones(n)]).T; c=np.linalg.lstsq(A,xs,rcond=None)[0]
print('install  = %.3f*miss + %.2f   corr %.2f'%(c[0],c[1],np.corrcoef(ms,xs)[0,1]))
print('interval - install avg %.1f'%(st.mean(y-x for x,y in zip(xs,ys))))
