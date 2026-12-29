"""Letra y sonido por estrofa, sin las copias del estribillo: ¿qué queda al descontar longitud y posición, y al cobrar todas las combinaciones probadas?
Uso: python acople_control.py <salida.json>

Lee las matrices intermedias del estudio de sonido (mir_features.npz, neural_embeddings.npz), los tramos de cada estrofa y los embeddings de la letra. No escribe letra ni audio.
nulo: se barajan entre sí las estrofas distintas de cada canción, con las copias exactas atadas; la misma baraja sirve para las 33 combinaciones, así que el máximo queda corregido.
"""
import importlib.util, json, pathlib, sys
import numpy as np
from scipy import stats

ST = pathlib.Path(__file__).resolve().parent / 'sound'
spec = importlib.util.spec_from_file_location('son', ST / '04_arcs_and_alignment.py'); son = importlib.util.module_from_spec(spec); spec.loader.exec_module(son)
B, rng = 4999, np.random.default_rng(20261229)


def rank(v): r = stats.rankdata(v); return r - r.mean()


def resid(y, Z):
    if Z is None: return y - y.mean()
    A = np.c_[np.ones(len(y)), Z]
    return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]


def corr(a, b): return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


mir, neu, lyr = dict(np.load(son.SCRATCH_OUT / 'mir_features.npz')), son.load_neural_data(), son.load_lyric_embeddings_per_track()
spans_map = json.loads((ST / '01_audit_and_vocal_results.json').read_text())['vocal_analysis']['stanza_spans']
raw = json.loads((son.CACHE_DIR / 'stanzas.json').read_text())
D = {}
for n, title in son.TRACKS:
    p = f't{n:02d}_'; ss = sorted([s for s in raw if s['album'] == son.ALBUM_TITLE and int(s['n']) == n], key=lambda s: int(s['stanza']))
    tok = [set(s['tokens']) for s in ss]; M = len(ss); iu, ju = np.triu_indices(M, 1); bl = lyr[n]['blocks']
    jac = np.array([len(tok[i] & tok[j]) / max(1, len(tok[i] | tok[j])) for i, j in zip(iu, ju)])
    info = spans_map[str(n)]; kinds = dict(full=[(s['start'], s['end_full']) for s in info], capped=[(s['start'], s['end_capped']) for s in info], vad=[(s['start'], s['end_vad']) for s in info])
    dur = np.log([max(.5, b - a) for a, b in kinds['vad']]); nl = np.log([s['n_lines'] for s in ss]); nt = np.log([max(1, len(s['tokens'])) for s in ss])
    ft, ws = mir[p + 'frame_times'], mir[p + 'win_starts']; nw = min(len(ws), len(mir[p + 'win_centers']), len(neu[p + 'clap_w_mix']), len(neu[p + 'mert_w_mix'])); ws = ws[:nw]
    A = {}
    for k, sp in kinds.items():
        mf, ch = son.block_mean_ssm(mir[p + 'frame_mfcc'], ft, sp, center=True), son.block_mean_ssm(mir[p + 'frame_chroma'], ft, sp)
        A[k, 'mfcc'], A[k, 'chroma_bloque'], A[k, 'mezcla'], A[k, 'chroma_orden'] = mf, ch, .5 * (mf + ch), son.diag_aligned_ssm(mir[p + 'frame_chroma'], ft, sp)
        for stem in ('mix', 'nv'):
            if stem == 'nv' and k == 'full': continue
            pool = lambda w: son.cosine_sim_matrix(son.overlap_pool_windows(w, ws, 5.0, sp))
            A[k, f'clap_{stem}'] = pool(neu[p + f'clap_w_{stem}'][:nw])
            for L in (2, 6, 11): A[k, f'mert_L{L}_{stem}'] = pool(neu[p + f'mert_w_{stem}'][:nw, L - 1, :])
    D[title] = dict(T=son.cosine_sim_matrix(lyr[n]['emb']), A={k: v[iu, ju] for k, v in A.items()}, iu=iu, ju=ju, bl=bl, jac=jac,
                    Z=np.c_[abs(dur[iu] - dur[ju]), dur[iu] + dur[ju], abs(nl[iu] - nl[ju]), abs(nt[iu] - nt[ju]), nt[iu] + nt[ju], ju - iu, np.log(ju - iu)])


def run(keys, copias, control, B=B):
    """copias: 'todas' no quita ninguna; 'exactas' quita pares con texto idéntico; 'parecidas' también los que comparten >= 50 % de las palabras."""
    obs, nul = {k: [] for k in keys}, {k: np.zeros(B) for k in keys}; n = []
    for t, d in D.items():
        m = d['bl'][d['iu']] != d['bl'][d['ju']] if copias != 'todas' else np.ones(len(d['iu']), bool)
        if copias == 'parecidas': m &= d['jac'] < .5
        Z = np.apply_along_axis(rank, 0, d['Z'][m]) if control else None; n.append(int(m.sum()))
        x = resid(rank(d['T'][d['iu'], d['ju']][m]), Z); y = {k: resid(rank(d['A'][k][m]), Z) for k in keys}
        for k in keys: obs[k].append(corr(x, y[k]))
        ub = np.unique(d['bl']); first = np.array([np.flatnonzero(d['bl'] == b)[0] for b in ub]); pos = np.searchsorted(ub, d['bl']); Tb = d['T'][np.ix_(first, first)]; bi, bj = pos[d['iu'][m]], pos[d['ju'][m]]
        for b in range(B):
            q = rng.permutation(len(ub)); xp = resid(rank(Tb[q[bi], q[bj]]), Z)
            for k in keys: nul[k][b] += corr(xp, y[k])
    for k in keys: nul[k] /= len(D)
    mx = np.max([(nul[k] - nul[k].mean()) / nul[k].std() for k in keys], 0); out = {}
    for k in keys:
        o = float(np.mean(obs[k])); z = (o - nul[k].mean()) / nul[k].std()
        out['|'.join(k)] = dict(por_cancion=[round(v, 3) for v in obs[k]], media=round(o, 3), p=round(float((np.sum(nul[k] >= o) + 1) / (B + 1)), 4), p_max=round(float((np.sum(mx >= z) + 1) / (B + 1)), 4), sin_la_mejor=round(float((np.sum(obs[k]) - max(obs[k])) / 4), 3))
    return dict(pares=n, k=len(keys), r=out)


keys = list(D['Selva Negra']['A']); R = {}
for c in ('exactas', 'parecidas'):
    for z in (False, True):
        R[f'{c}|{"longitud y posicion" if z else "sin control"}'] = r = run(keys, c, z)
        print('\n##', c, 'control' if z else 'sin control', 'pares', r['pares'], 'combinaciones', r['k'])
        for k, v in sorted(r['r'].items(), key=lambda q: -q[1]['media'])[:9]: print(f"{k:24s} {v['media']:+.3f} p {v['p']:.4f} p_max {v['p_max']:.4f} sin la mejor {v['sin_la_mejor']:+.3f}", v['por_cancion'])
        for k in ('full|chroma_bloque', 'vad|chroma_bloque', 'vad|mert_L6_nv'): print('   ->', k, r['r'][k])
json.dump(R, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
