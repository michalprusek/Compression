import numpy as np, glob
from scipy import stats
B='/data/prusek/compression-bench/data/index/vidore_v3/'
def docs(m,nsh=4):
    fs=sorted(glob.glob(B+m+'/image/mv_pooled_all/*.npz'))
    idx=np.linspace(0,len(fs)-1,nsh).astype(int); X=[]
    for i in idx:
        z=np.load(fs[i]); x=z['q'].astype(np.float32)*z['scale'].astype(np.float32); X.append(x[np.abs(x).sum(1)>0])
    return np.concatenate(X)
def summarize(name,X):
    Xn=X/np.linalg.norm(X,axis=1,keepdims=True)
    rms=np.sqrt((Xn**2).mean(0)); e=rms**2/np.sum(rms**2); es=np.sort(e)[::-1]; D=X.shape[1]
    mu=Xn.mean(0); signbias=np.abs(np.mean(Xn>=0,0)-0.5)*2   # 1 = constant sign
    # per-token: share of squared norm in its top-1 / top-4 dims
    sq=Xn**2; tops=np.sort(sq,1)[:,::-1]
    return (f"{name:28s} D={D:5d} n_tok={len(X):6d} | dim-energy: max/median={es[0]/np.median(e):7.1f} top1={es[0]:.3f} top5={es[:5].sum():.3f} (uniform top5={5/D:.4f}) "
            f"| per-token top1 share median={np.median(tops[:,0]):.3f} top4={np.median(tops[:,:4].sum(1)):.3f} | dims with >95% constant sign: {(signbias>0.9).sum()} | mean-vector norm (anisotropy)={np.linalg.norm(mu):.3f}"), np.argsort(e)[::-1][:5], e
out={}
for m in ['colmodernvbert-pre','colmodernvbert','colpali-v1.3-pre','colpali-v1.3','colsmol-500m-pre','colsmol-500m','nemotron-colembed-v2-8b']:
    try:
        X=docs(m); s,top,e=summarize(m+' [docs]',X); print(s)
        q=np.load(B+m+'/_queries_english.npz')['flat'].astype(np.float32); q=q[np.abs(q).sum(1)>0][::5]
        s2,topq,eq=summarize(m+' [queries]',q); print(s2)
        print('   top-5 doc energy dims',top.tolist(),' top-5 query dims',topq.tolist())
        # contribution of doc-top5 dims to fp query-doc dot products (random pairs of tokens with positive dot)
        qn=q/np.linalg.norm(q,axis=1,keepdims=True); Xn=X/np.linalg.norm(X,axis=1,keepdims=True)
        rng=np.random.default_rng(0); qi=rng.choice(len(qn),2000); xi=rng.choice(len(Xn),2000)
        # use each query token's MaxSim partner among a doc sample
        S=qn[qi]@Xn[rng.choice(len(Xn),5000)].T
        Xs=Xn[rng.choice(len(Xn),5000)]; S=qn[qi]@Xs.T; j=S.argmax(1)
        prod=qn[qi]*Xs[j]; tot=prod.sum(1); share=prod[:,top].sum(1)/tot
        print(f'   share of MaxSim-matched fp dot product carried by top-5 energy dims: median={np.median(share):.3f} mean={share.mean():.3f}')
    except Exception as ex: print(m,'ERR',ex)
