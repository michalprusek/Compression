import numpy as np, json
exec(open('audit1.py').read().split('cells=')[0])
u,f,c=load('mmdocir/rq2'); print('mmdocir/rq2 seed-0 exact stream hits:',exact_stream(f-c,0.01),' stored:',bat['mmdocir/rq2'].get('hits'))
P=json.load(open(R+'probe_three_outcome.json'))
def hits(d,m,B,seed):
    s=d-m; a=np.abs(s).astype(np.float32); obs=s.mean(); n=len(s); h=0; rng=np.random.Generator(np.random.Philox(seed))
    for _ in range(B//50000):
        F=(rng.integers(0,2,size=(50000,n),dtype=np.int8)*2-1).astype(np.float32); h+=int(((F@a)/n<=obs+1e-12).sum())
    return h
def ub(d,alpha,B,seed,lo=0.0,hi=0.03,tol=2e-5):
    # smallest m s.t. p(m)<alpha ; p decreasing in m
    while hi-lo>tol:
        m=(lo+hi)/2; p=(hits(d,m,B,seed)+1)/(B+1)
        if p<alpha: hi=m
        else: lo=m
    return hi
thr=0.05/344
for cell in ['ce-19k/bin','slides-4b/bin']:
    u,f,c=load(cell); d=f-c
    u95=ub(d,0.05,100000,5,lo=max(d.mean(),-0.01),hi=0.02)
    uadj=ub(d,thr,1000000,6,lo=u95,hi=0.02)
    print(f"{cell}: mine ub95={u95:.4f} ub_adj(B=1e6)={uadj:.4f} | stored ub95={P[cell]['ub_95_exact']:.4f} ub_adj={P[cell]['ub_adj_exact']:.4f} outcome_adj={P[cell]['outcome_adj']}")
