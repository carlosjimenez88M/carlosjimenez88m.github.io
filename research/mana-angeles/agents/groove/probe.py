import numpy as np, sys
sys.argv=['x']; exec(open('analyze.py').read().split("OUT = {}")[0])
from scipy.stats import gaussian_kde
for name in SONGS:
  for lvl in (['ref','half'] if name in ('Como Un Perro Enloquecido','Hundido en Un Rincón') else ['ref']):
    r = analyse(name, lvl, 0.2); D = r['_detail']
    out=[]
    for b in ('hat','full','snare'):
        ph = D['det'][b]['u'] % 1
        h,_ = np.histogram(ph, bins=24, range=(0,1)); h = h/h.sum()
        # binary vs ternary windows +-1/48
        def near(c): return np.mean(np.min(np.abs(((ph[:,None]-np.array(c)[None]+.5)%1)-.5),1) < 1/48)
        tern = near([1/3,2/3]); binr = near([1/4,1/2,3/4])
        m = (ph>0.40)&(ph<0.70); kd = gaussian_kde(ph[m]); xs=np.linspace(.40,.70,301); mode = xs[np.argmax(kd(xs))]
        out.append(f"{b}: tern {tern:.3f} bin {binr:.3f} 8th-mode {mode:.3f} med {np.median(ph[m]):.3f}")
    print(name, lvl, ' | '.join(out))
    print('   hist full', ' '.join(f'{x*100:.0f}' for x in np.histogram(D['det']['full']['u']%1, bins=24, range=(0,1))[0]/len(D['det']['full']['u'])))
    if lvl=='ref':
        g,bt = D['g'],D['bt']; idx=np.arange(len(bt)); p=np.polyfit(idx,bt,1); w=(g-np.polyval(p,idx))*1000
        k=np.argsort(-np.abs(w[8:-8]))[:3]+8
        print('   wander top', [(round(bt[i],1), round(w[i],1)) for i in k], 'wander at 10 quantiles', np.round(w[np.linspace(8,len(w)-9,10).astype(int)],1))
