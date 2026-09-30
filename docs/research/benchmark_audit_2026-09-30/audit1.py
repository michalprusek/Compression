import gzip, csv, json, numpy as np
from scipy import stats
R='/Users/michalprusek/PycharmProjects/SUJBOT_benchmarks/runs/r1_cert/'
bat=json.load(open(R+'noninferiority.json')); meta=bat.pop('_meta')
def load(cell):
    rows=list(csv.DictReader(gzip.open(R+'per_query/'+cell.replace('/','__')+'.csv.gz','rt')))
    rows.sort(key=lambda r:r['query_uid'])
    u=[r['query_uid'] for r in rows]; f=np.array([float(r['ndcg10_full']) for r in rows]); c=np.array([float(r['ndcg10_compressed']) for r in rows])
    return u,f,c
def my_p(d,m,B=100000,seed=987654):
    # independent: Rademacher via random bits, different generator
    rng=np.random.Generator(np.random.Philox(seed)); s=d-m; a=np.abs(s); obs=s.mean(); h=0; done=0
    while done<B:
        c=min(5000,B-done); f=rng.integers(0,2,size=(c,len(s)),dtype=np.int8)*2-1
        h+=int(((f@a)/len(s)<=obs+1e-15).sum()); done+=c
    return h,(h+1)/(B+1)
def exact_stream(d,m,B=100000):
    rng=np.random.default_rng(0); s=d-m;a=np.abs(s);obs=s.mean();h=0;done=0
    while done<B:
        c=min(10000,B-done); f=rng.choice(np.array([-1,1],dtype=np.int8),size=(c,len(s)))
        h+=int(((f*a).mean(axis=1)<=obs).sum()); done+=c
    return h
cells=['ce-19k/bin','c4b-19k/bin','nr-mmdocir/bin','slides-4b/bin','ts4-19k/bin','colpali19k/bin','cp-mmdocir/eq3','ce-wide40k/bin','cmvb-19k/bin','ce-mmdocir/bin','c4b-mmdocir/bin','cq-19k/bin','ts8-19k/bin']
thr=0.05/344
for c in cells:
    u,f,cc=load(c); d=f-cc; m=0.01
    h,p=my_p(d,m); he=exact_stream(d,m)
    se=d.std(ddof=1)/np.sqrt(len(d)); z=(d.mean()-m)/np.sqrt(((d-m)**2).sum())*len(d)
    zp=stats.norm.cdf((d.mean()-m)/(np.sqrt(((d-m)**2).sum())/len(d)))
    tp=stats.t.cdf((d.mean()-m)/se,len(d)-1)
    b=bat[c]
    print(f"{c:18s} n={len(d)} mean={d.mean():+.5f} stored_p={b['p']:.3e} stored_hits={b.get('hits')} exact_stream_hits={he} my_hits={h} my_p={p:.3e} normal_p={zp:.2e} t_p={tp:.2e} bonf_cert_stored={b['p']<thr} mine={p<thr}")
