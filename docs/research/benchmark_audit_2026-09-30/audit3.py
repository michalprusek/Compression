import numpy as np, collections
from scipy import stats
exec(open('audit1.py').read().split('cells=')[0])
for c in ['ce-19k/bin','ce-wide40k/bin','ce-wide150k/bin','pool-ce-vidore/pool50','ts4-19k/eq3','colpali19k/eq3','c4b-19k/bin','slides-ce/pca512']:
    u,f,cc=load(c); d=f-cc; n=len(d)
    print(f"\n== {c} n={n} mean={d.mean():+.5f} better={np.mean(d<0):.3f} worse={np.mean(d>0):.3f} tied={np.mean(d==0):.3f}")
    print(f"  sum gains={-d[d<0].sum():.2f} sum losses={d[d>0].sum():.2f}; median|d| among changed={np.median(abs(d[d!=0])):.3f}")
    # concentration: how much of net improvement from top-k
    o=np.sort(d); 
    for k in [5,10,20]:
        print(f"  mean if drop top-{k} gains: {np.delete(d,np.argsort(d)[:k]).mean():+.5f}; drop top-{k} losses: {np.delete(d,np.argsort(-d)[:k]).mean():+.5f}")
    # sign test on changed queries
    nb,nw=(d<0).sum(),(d>0).sum(); print(f"  sign test better vs worse {nb}:{nw} p2={stats.binomtest(nb,nb+nw).pvalue:.3f}")
    # domain breakdown
    dom=collections.defaultdict(list)
    for q,x in zip(u,d): dom[q.split('/')[0]].append(x)
    if len(dom)>1 and len(dom)<30:
        for k,v in sorted(dom.items()):
            v=np.array(v); print(f"   {k:28s} n={len(v):4d} mean={v.mean():+.4f} se={v.std(ddof=1)/np.sqrt(len(v)):.4f} b/w={np.sum(v<0)}/{np.sum(v>0)}")
    # language suffix
    lang=collections.defaultdict(list)
    for q,x in zip(u,d): lang[q.split('/')[-1]].append(x)
    if 1<len(lang)<10: print("   lang:",{k:(len(v),round(np.mean(v),4)) for k,v in lang.items()})
    # full vs compressed at extremes
    print(f"  queries full=0: {np.mean(f==0):.3f}, full=1: {np.mean(f==1):.3f}; big swings |d|>0.5: better {np.sum(d<-0.5)} worse {np.sum(d>0.5)}")
