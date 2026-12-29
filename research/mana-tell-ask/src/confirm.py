"""Pruebas confirmatorias C1-C5 y secundarias S1-S5. Uso: confirm.py <carpeta> <lyrics.json> <temas.json> <salida.json>
temas.json: {cancion: {"c1": "A|S|s|O", "c2": "A|S|O"}} con el primer y el segundo codificador."""
import sys, json
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from scipy import stats as st
import corpus as C, features as F, arcs as A
DENSE, SEED, NP = ('bge', 'e5', 'qwen'), 20261229, 10000
def z_mean(songs, ud, emb, tf, view, seg, models=DENSE, stat='deriva'):
    Z = [A.run(A.vectors(songs, ud, emb, m, view, seg, tf), seed=SEED)[0].set_index('song') for m in models]; T = Z[0]['T']
    return pd.concat([z['z_' + stat] for z in Z], axis=1).mean(axis=1), T
def perm_rho(x, y, strata, sign, rng):
    """Spearman con permutación de y dentro de cada disco; cola según signo."""
    o = st.spearmanr(x, y)[0]; rx, ry = st.rankdata(x), st.rankdata(y); idx = [np.flatnonzero(strata == s) for s in np.unique(strata)]; c = 0
    for _ in range(NP):
        q = ry.copy()
        for ix in idx: q[ix] = ry[rng.permutation(ix)]
        c += sign * np.corrcoef(rx, q)[0, 1] >= sign * o - 1e-12
    return float(o), (c + 1) / (NP + 1)
def boot(x, y, rng, B=4000):
    n = len(x); r = []
    for _ in range(B):
        i = rng.integers(0, n, n); r.append(st.spearmanr(x[i], y[i])[0])
    return [round(float(q), 3) for q in np.nanpercentile(r, [2.5, 97.5])]
def partial(x, y, Z):
    R = st.rankdata; Z = np.c_[np.ones(len(x)), *[R(z) for z in Z]]; f = lambda v: R(v) - Z @ np.linalg.lstsq(Z, R(v), rcond=None)[0]; return float(np.corrcoef(f(x), f(y))[0, 1])
def main(base, src, temas, out):
    songs, ud, emb = A.load(base, src); T2 = json.load(open(temas)); tf = A.tfidf_space(songs, ud); rng = np.random.default_rng(SEED)
    D = F.lines(songs, ud); U = D[~D.rep]; P = U.groupby('song').apply(F.person, include_groups=False); W = U.groupby('song').n.sum(); R = {}
    z, T = z_mean(songs, ud, emb, tf, 'sinrep', 'win4'); zc, _ = z_mean(songs, ud, emb, tf, 'cantada', 'win4'); s = z.index; alb = np.array([x[:3] for x in s]); el, tu = P.el[s].to_numpy(), P.tu[s].to_numpy(); x = z.to_numpy()
    r1, p1 = perm_rho(x, el, alb, 1, rng); r2, p2 = perm_rho(x, tu, alb, -1, rng)
    R['C1'] = dict(que='rho(deriva, tercera persona) > 0', n=len(s), est=round(r1, 3), ic95=boot(x, el, rng), p=p1)
    R['C2'] = dict(que='rho(deriva, tú) < 0', n=len(s), est=round(r2, 3), ic95=boot(x, tu, rng), p=p2)
    d = (zc[s] - z).to_numpy(); sg = rng.choice([-1, 1], (NP, len(d))); R['C3'] = dict(que='deriva cantada - deriva sin repetición > 0', n=len(d), est=round(d.mean(), 3), cantada=round(float(zc[s].mean()), 3), sinrep=round(float(z.mean()), 3), p=float((((sg * d).mean(1) >= d.mean()).sum() + 1) / (NP + 1)))
    t = pd.DataFrame(T2).T.reindex(P.index); amor = (t.c1 == 'A') & (t.c2 == 'A'); soc = t.c1.isin(['S', 's']) & (t.c2 == 'S'); a, b = P.yo[soc].to_numpy(), P.yo[amor].to_numpy(); o = a.mean() - b.mean(); v = np.r_[a, b]; k = len(a)
    q = [(lambda w: w[:k].mean() - w[k:].mean())(rng.permutation(v)) for _ in range(NP)]; R['C4'] = dict(que='yo: sociales - amor < 0', n=[k, len(b)], est=round(float(o), 3), social=round(float(a.mean()), 3), amor=round(float(b.mean()), 3), p=float((np.sum(np.array(q) <= o + 1e-12) + 1) / (NP + 1)))
    e = []
    for c, g in U.groupby('song'):
        u, w = F.person(g[g.coro]), F.person(g[~g.coro])
        if u.marcas >= 3 and w.marcas >= 3: e.append(u.tu - w.tu)
    e = np.array(e); se = e.std(ddof=1) / len(e) ** .5; pt = max(st.t.sf((e.mean() + .10) / se, len(e) - 1), st.t.cdf((e.mean() - .10) / se, len(e) - 1))
    R['C5'] = dict(que='|tú en coro - tú en verso| < 0,10 (equivalencia)', n=len(e), est=round(float(e.mean()), 3), ic90=[round(float(e.mean() + h * st.t.ppf(.95, len(e) - 1) * se), 3) for h in (-1, 1)], p=float(pt))
    ks = ['C1', 'C2', 'C3', 'C4', 'C5']; o_ = sorted(ks, key=lambda c: R[c]['p']); m = 0
    for i, c in enumerate(o_): m = max(m, min(1, R[c]['p'] * (5 - i))); R[c]['p_holm'] = round(m, 5); R[c]['p'] = round(R[c]['p'], 5)
    R['S1'] = dict(que='C1 y C2 parciales por nº de bloques y palabras', el=round(partial(x, el, [T[s], W[s]]), 3), tu=round(partial(x, tu, [T[s], W[s]]), 3))
    G = {}
    for v in ('sinrep', 'versos', 'cantada'):
        for g in ('win4', 'estrofa', 'pausa', 'linea'):
            for m in ('bge', 'e5', 'qwen', 'minilm', 'tfidf'):
                y, _ = z_mean(songs, ud, emb, tf, v, g, (m,)); G[f'{v}|{g}|{m}'] = dict(n=len(y), z=round(float(y.mean()), 3), el=round(float(st.spearmanr(y, P.el[y.index])[0]), 3), tu=round(float(st.spearmanr(y, P.tu[y.index])[0]), 3))
    R['S2'] = G
    n = U.groupby('song')[['p1', 'pp', 'p2', 'p3']].sum(); R['S3'] = dict(que='nosotros', total=round(float(n.pp.sum() / n.sum().sum()), 4), sociales=round(float(n.pp[soc].sum() / max(1, n[soc].sum().sum())), 4), por_disco={k: round(float(g.pp.sum() / g.sum().sum()), 4) for k, g in n.groupby(n.index.str[:3])})
    zi, _ = z_mean(songs, ud, emb, tf, 'sinrep', 'win4', stat='ini'); R['S5'] = dict(que='primera estrofa central: z_ini < 0', est=round(float(zi.mean()), 3), t_p=round(float(st.ttest_1samp(zi, 0).pvalue), 4))
    json.dump(R, open(out, 'w'), ensure_ascii=False, indent=1)
    for c in ks + ['S1', 'S3', 'S5']: print(c, json.dumps(R[c], ensure_ascii=False))
    pd.DataFrame(dict(z_sinrep=z, z_cantada=zc.reindex(z.index), T=T, el=P.el, tu=P.tu, yo=P.yo, nos=P.nos, marcas=P.marcas, palabras=W, c1=t.c1, c2=t.c2)).to_csv(out.replace('.json', '_canciones.csv'))
if __name__ == '__main__': main(*sys.argv[1:5])
