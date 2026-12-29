"""¿Hay exceso de pares con p<.05 entre palabras compartidas por >=2 canciones? Tres nulos y dos segmentaciones.
N1: permutar cada palabra entre estrofas de su canción (el nulo de la propia prueba exacta).
N2: curveball dentro de cada canción (conserva además cuántas palabras tiene cada estrofa)."""
import json, itertools
import numpy as np, pandas as pd
from scipy.stats import hypergeom
S=''; d=pd.read_csv(S+'private/base/tidy_lemmas.csv'); rng=np.random.default_rng(20261229)
def collapse(a, thr=.5):
    sets=a.groupby('unit').lemma.apply(set); m={}
    for n,us in a.drop_duplicates('unit').groupby('n').unit:
        rep=[]
        for u in us:
            for r in rep:
                if len(sets[u]&sets[r])/len(sets[u]|sets[r])>=thr: m[u]=r; break
            else: rep.append(u); m[u]=u
    a=a.copy(); a['unit']=a.unit.map(m); return a.drop_duplicates(['unit','lemma'])
def dist(xi,xj,song):
    q=np.array([1.])
    for s in np.unique(song):
        m=song==s; ki,kj=xi[m].sum(),xj[m].sum()
        if ki and kj: q=np.convolve(q,hypergeom.pmf(np.arange(0,min(ki,kj)+1),m.sum(),ki,kj))
    return q
def run(a,B=3000):
    a=a.drop_duplicates(['unit','lemma']); df=a.groupby('lemma').unit.nunique(); vocab=sorted(df[df>=3].index)
    k=a[a.lemma.isin(vocab)]; units=sorted(k.unit.unique()); ui={u:i for i,u in enumerate(units)}; vi={v:i for i,v in enumerate(vocab)}
    X=np.zeros((len(units),len(vocab)),np.int16)
    for u,l in zip(k.unit,k.lemma): X[ui[u],vi[l]]=1
    song=np.array([u.split('-')[1] for u in units]); idx=[np.flatnonzero(song==s) for s in np.unique(song)]
    pres=np.array([X[ix].any(0) for ix in idx]).astype(int); both=pres.T@pres
    P=[(i,j) for i,j in itertools.combinations(range(len(vocab)),2) if both[i,j]>=2]
    crit=[];exp=0
    for i,j in P:
        q=dist(X[:,i],X[:,j],song); sf=q[::-1].cumsum()[::-1]; ok=np.where(sf<.05)[0]; crit.append(ok[0] if len(ok) else 10**6); exp+=sf[ok[0]] if len(ok) else 0
    I=np.array([p[0] for p in P]);J=np.array([p[1] for p in P]);crit=np.array(crit)
    cnt=lambda Y:int(((Y[:,I]*Y[:,J]).sum(0)>=crit).sum()); obs=cnt(X)
    n1=[]
    for b in range(B):
        Y=X.copy()
        for ix in idx:
            r=np.argsort(rng.random((len(ix),X.shape[1])),0); Y[ix]=np.take_along_axis(X[ix],r,0)
        n1.append(cnt(Y))
    n2=[]; Y=X.copy()
    def swap(Y,sweeps):
        for ix in idx:
            if len(ix)<2: continue
            for _ in range(sweeps*len(ix)):
                r,s=rng.choice(ix,2,replace=False); a1=np.flatnonzero((Y[r]==1)&(Y[s]==0)); a2=np.flatnonzero((Y[s]==1)&(Y[r]==0))
                if not len(a1) or not len(a2): continue
                pool=rng.permutation(np.r_[a1,a2]); t=pool[:len(a1)]; Y[r,pool]=0; Y[s,pool]=1; Y[r,t]=1; Y[s,t]=0
    swap(Y,30)
    for b in range(B):
        swap(Y,3); n2.append(cnt(Y))
    f=lambda n:dict(media=round(float(np.mean(n)),2),p95=int(np.percentile(n,95)),p=round((sum(x>=obs for x in n)+1)/(len(n)+1),4))
    return dict(unidades=len(units),pares=len(P),obs=obs,uniforme=round(.05*len(P),2),esperado_exacto=round(float(exp),2),N1=f(n1),N2_longitud=f(n2))
res={}
for t in ('ang','nin','fal'):
    a=d[d.tag==t]; res[t]=dict(unicas=run(a),sin_variantes=run(collapse(a.drop_duplicates(['unit','lemma'])))); print(t,json.dumps(res[t],ensure_ascii=False))
json.dump(res,open(S+'out/check_exceso.json','w'),ensure_ascii=False,indent=1)
