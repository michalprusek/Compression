import json, numpy as np, pandas as pd, collections, os
from scipy import stats
os.chdir('/data/prusek/compression-bench/runs')
PAIRS={'ce-19k/bin':('20260715-081114_nemotron-colembed-v2-8b_vidore_v3_image_r1_all_s0_full','20260715-081114_nemotron-colembed-v2-8b_vidore_v3_image_r1_all_s0_bin'),
'cmvb-pre/bin':('20260907-125355_colmodernvbert-pre_vidore_v3_image_r1_all_s0_full','20260907-125355_colmodernvbert-pre_vidore_v3_image_r1_all_s0_bin'),
'cp-pre/bin':('20260907-183735_colpali-v1.3-pre_vidore_v3_image_r1_all_s0_full','20260907-183735_colpali-v1.3-pre_vidore_v3_image_r1_all_s0_bin'),
'cs-pre/bin':('20260907-164422_colsmol-500m-pre_vidore_v3_image_r1_all_s0_full','20260907-164422_colsmol-500m-pre_vidore_v3_image_r1_all_s0_bin'),
'cmvb-shipped/bin':('20260903-141504_colmodernvbert_vidore_v3_image_r1_all_s0_full','20260903-141504_colmodernvbert_vidore_v3_image_r1_all_s0_bin'),
'cp-shipped/bin':('20260727-150331_colpali-v1.3_vidore_v3_image_r1_all_s0_full','20260727-150331_colpali-v1.3_vidore_v3_image_r1_all_s0_bin'),
}
def ranked(d):
    df=pd.read_parquet(d+'/run.parquet'); out={}
    for q,g in df.groupby('query_uid'):
        g=g.sort_values('score',ascending=False,kind='mergesort'); out[str(q)]=(list(g.doc_id.astype(str)),g.score.values)
    return out
def ndcg(ids,qr,k=10):
    gains=[qr.get(i,0) for i in ids[:k]]; dcg=sum(g/np.log2(r+2) for r,g in enumerate(gains))
    ideal=sorted(qr.values(),reverse=True)[:k]; idcg=sum(g/np.log2(r+2) for r,g in enumerate(ideal) if g>0)
    return dcg/idcg if idcg>0 else 0.0
res={}
for name,(fd,bd) in PAIRS.items():
    qrels=json.load(open(fd+'/qrels.json')); qrels={q:{d:int(v) for d,v in r.items()} for q,r in qrels.items()}
    F=ranked(fd); Bn=ranked(bd)
    qs=sorted(set(F)&set(Bn)&set(qrels))
    dl=[];info=collections.Counter(); tiesF=0; depth=len(next(iter(F.values()))[0])
    kinds=collections.Counter()
    for q in qs:
        idf,sf=F[q]; idb,sb=Bn[q]; qr=qrels[q]
        nf=ndcg(idf,qr); nb=ndcg(idb,qr); d=nf-nb; dl.append(d)
        top=sf[:11]
        if len(np.unique(top))<len(top): tiesF+=1
        if d!=0:
            rf=set(i for i in idf[:10] if qr.get(i,0)>0); rb=set(i for i in idb[:10] if qr.get(i,0)>0)
            gf=sorted(qr[i] for i in rf); gb=sorted(qr[i] for i in rb)
            if rf==rb: k='reorder_same_rel_set'
            elif len(rb)>len(rf): k='more_rel_in_top10'
            elif len(rb)<len(rf): k='fewer_rel_in_top10'
            else: k='swap_rel_docs'
            kinds[('better' if d<0 else 'worse',k)]+=1
            # graded promotion: among improved queries, is first relevant a grade-1 doc?
    dl=np.array(dl); n=len(dl)
    grades=collections.Counter(v for q in qs for v in qrels[q].values())
    nrel=np.array([sum(v>0 for v in qrels[q].values()) for q in qs])
    se=dl.std(ddof=1)/np.sqrt(n)
    # superiority sign-flip, margin 0 one-sided (compressed better): H0 E[d]>=0
    rng=np.random.Generator(np.random.Philox(7)); a=np.abs(dl); obs=dl.mean(); h=0
    for _ in range(20):
        f=rng.integers(0,2,size=(5000,n),dtype=np.int8)*2-1; h+=int(((f@a)/n<=obs).sum())
    psup=(h+1)/(100001)
    p2=2*stats.t.sf(abs(dl.mean())/se,n-1)
    print(f"\n== {name}: n={n} depth={depth} mean_deficit={dl.mean():+.5f} se={se:.5f} CI95=[{dl.mean()-1.96*se:+.4f},{dl.mean()+1.96*se:+.4f}] two-sided t p={p2:.2e} one-sided superiority signflip p={psup:.2e}")
    print(f"   better/worse/tied = {np.mean(dl<0):.3f}/{np.mean(dl>0):.3f}/{np.mean(dl==0):.3f}; sign test p2={stats.binomtest(int((dl<0).sum()),int((dl!=0).sum())).pvalue:.2e}")
    print(f"   qrels grade counts {dict(grades)}; median #rel/query {np.median(nrel)}; queries with exact score ties in full top-11: {tiesF}")
    print("   change kinds:",dict(kinds))
    dom=collections.defaultdict(list)
    for q,x in zip(qs,dl): dom[q.split('/')[0]].append(x)
    print("   by domain:",{k:(round(np.mean(v),4),round(np.std(v,ddof=1)/np.sqrt(len(v)),4)) for k,v in sorted(dom.items())})
    for k in [10,25,50]:
        print(f"   drop top-{k} gains -> mean {np.delete(dl,np.argsort(dl)[:k]).mean():+.5f}")
    res[name]=dict(zip(qs,dl.tolist()))
# cross-check with export for ce-19k
json.dump({k:len(v) for k,v in res.items()},open('/dev/stdout','w'))
# overlap of improved queries across bypass states
a=res['cmvb-pre/bin']; b=res['cp-pre/bin']; c=res['ce-19k/bin']
qs=sorted(set(a)&set(b)&set(c))
A=np.array([a[q] for q in qs]);B=np.array([b[q] for q in qs]);C=np.array([c[q] for q in qs])
print("\ncorr of per-query deficits: cmvb-pre vs cp-pre",np.corrcoef(A,B)[0,1]," cmvb-pre vs ce",np.corrcoef(A,C)[0,1]," cp-pre vs ce",np.corrcoef(B,C)[0,1])
