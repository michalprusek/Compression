import json, numpy as np, os
from scipy import stats
exec(open('audit1.py').read().split('cells=')[0])
thr=0.05/344
rows=[]
for c,b in bat.items():
    p=R+'per_query/'+c.replace('/','__')+'.csv.gz'
    if not os.path.exists(p): rows.append((c,b['mean_deficit'],None,None,b['p'],None,None,None)); continue
    u,f,cc=load(c); d=f-cc; n=len(d)
    sd=np.sqrt(((d-0.01)**2).sum())/n
    pn=stats.norm.cdf((d.mean()-0.01)/sd)
    se=d.std(ddof=1)/np.sqrt(n)
    p2=2*stats.t.sf(abs(d.mean())/se,n-1)
    rows.append((c,d.mean(),se,pn,b['p'],p2,(d>0).mean(),(d<0).mean()))
json.dump(rows,open('rows.json','w'))
# borderline
print("borderline cells (normal p within [0.33,3]x thr):")
for r in rows:
    if r[3] is not None and thr/3<r[3]<3*thr: 
        print(f"  {r[0]:22s} mean={r[1]:+.5f} normal_p={r[3]:.2e} stored_p={r[4]:.2e} stored_cert={r[4]<thr} normal_cert={r[3]<thr}")
dis=[r for r in rows if r[3] is not None and (r[3]<thr)!=(r[4]<thr)]
print("verdict disagreements stored vs normal-approx:",[(r[0],r[3],r[4]) for r in dis])
v=[r for r in rows if r[2] is not None]
print("cells with export",len(v),"neg",sum(r[1]<0 for r in v), "neg in all", sum(r[1]<0 for r in rows))
# two-sided tests of deficit != 0
neg=sorted([r for r in v if r[1]<0],key=lambda r:r[1])
print("\nNegative cells: mean, se, 95%CI, two-sided t p, frac worse(d>0), frac better(d<0)")
for r in neg:
    print(f"  {r[0]:22s} {r[1]:+.5f} se={r[2]:.5f} CI=[{r[1]-1.96*r[2]:+.4f},{r[1]+1.96*r[2]:+.4f}] p2={r[5]:.3f} worse={r[6]:.3f} better={r[7]:.3f}")
p2=np.array([r[5] for r in v])
print("\nmin two-sided p among negatives:",min(r[5] for r in neg), " bonf thr",0.05/len(v))
# BH on negatives direction: superiority one-sided
from statsmodels.stats.multitest import multipletests
sup=np.array([stats.t.cdf(r[1]/r[2],10**6) for r in v])  # one-sided p for d<0
rej=multipletests(sup,method='fdr_bh')[0]; print("BH-significant superiority cells:",[v[i][0] for i in np.where(rej)[0]])
print("nominal one-sided sup p<0.05:",[ (v[i][0],round(sup[i],4)) for i in np.where(sup<0.05)[0]])
# expected negatives
mu=np.array([r[1] for r in v]); se=np.array([r[2] for r in v])
print("E[#neg] if true=max(obs,0):",stats.norm.cdf(-np.maximum(mu,0)/se).sum())
print("E[#neg] if true=obs (plug-in):",stats.norm.cdf(-mu/se).sum())
z=mu/se
print("cells with |z|<1.96:",(abs(z)<1.96).sum(), " of which neg:",((abs(z)<1.96)&(mu<0)).sum())
print("cells with z< -1.96:",[(v[i][0],round(z[i],2)) for i in np.where(z<-1.96)[0]])
