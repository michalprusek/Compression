import numpy as np
exec(open('audit1.py').read().split('cells=')[0])
thr=0.05/344
for c in ['slides-4b/bin','mmdocir/rq2','ce-mmdocir/bin','nr-mmdocir/bin','c4b-mmdocir/bin','cp-mmdocir/eq3','slides-4b/pool25']:
    u,f,cc=load(c); d=f-cc; s=d-0.01; a=np.abs(s).astype(np.float32); obs=s.mean(); n=len(s)
    B=3_000_000; h=0; rng=np.random.Generator(np.random.Philox(2024))
    for _ in range(B//50000):
        F=(rng.integers(0,2,size=(50000,n),dtype=np.int8)*2-1).astype(np.float32)
        h+=int(((F@a)/n<=obs+1e-12).sum())
    p=(h+1)/(B+1); se=np.sqrt(p*(1-p)/B)
    print(f"{c:18s} B=3e6 hits={h} p={p:.3e} MCse={se:.1e} corrected_cert={p<thr} (stored p={bat[c]['p']:.2e}); P(hits<=13 | B=1e5) = {__import__('scipy').stats.poisson.cdf(13,p*1e5):.2f}")
