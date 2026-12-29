"""armonia: robustness variants + exploratory tests (run after analyze.py; re-executes it deterministically)."""
import sys
from pathlib import Path
exec(open(Path(__file__).parent / 'analyze.py').read())

V2 = {}
# --- B3: triad-only HMM (maj/min + N), to check the '7' template is not driving anything
T3, L3 = [], []
for r in range(12):
    for q, iv in (('', (0, 4, 7)), ('m', (0, 3, 7))):
        v = np.zeros(12); v[[(r + i) % 12 for i in iv]] = [1, .8, .9]; T3.append(v / np.linalg.norm(v)); L3.append(NOTES[r] + q)
T3 = np.array(T3)
def vit3(C, p_stay=0.7, beta=20.0):
    e = C.sum(0); Cn = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9)
    S = np.vstack([T3 @ Cn, np.where(e < np.percentile(e, 3), 1.0, 0.55)[None]]); K = len(S)
    lE = beta * S; lE -= np.logaddexp.reduce(lE, axis=0, keepdims=True)
    A = np.full((K, K), (1 - p_stay) / (K - 1)); np.fill_diagonal(A, p_stay); lA = np.log(A)
    n = C.shape[1]; Dv = lE[:, 0].copy(); P = np.zeros((K, n), int)
    for t in range(1, n):
        M = Dv[:, None] + lA; P[:, t] = M.argmax(0); Dv = M.max(0) + lE[:, t]
    p = [int(Dv.argmax())]
    for t in range(n - 1, 0, -1): p.append(P[p[-1], t])
    return [L3[k] if k < len(L3) else 'N' for k in p[::-1]]
for n in SONGS:
    C = np.load(AUD / f'{n}.npz')['chroma'].astype(float)[:, :len(D[n]['ch']['B'])]
    D[n]['B3'] = vit3(C); EV[n]['B3'] = events(D[n]['B3'])
    pa = [parse(a) for a in D[n]['As']]; pb = [parse(b) for b in D[n]['B3']]
    ok = [i for i in range(len(pa)) if pa[i] and pb[i]]
    V2.setdefault('agreement_B3_vs_essentia_smoothed', {})[SH[n]] = round(float(np.mean([pa[i] == pb[i] for i in ok])), 3)
    pB = [parse(b) for b in D[n]['ch']['B']]
    V2.setdefault('agreement_B3_vs_B_root', {})[SH[n]] = round(float(np.mean([bool(pB[i] and pb[i] and pB[i][0] == pb[i][0]) for i in range(len(pb))])), 3)
alltok['B3'] = set()
for n in SONGS: alltok['B3'] |= set(tok_int(EV[n]['B3']))
for n in SONGS:
    D[n]['ic_B3_LTM'] = ic_series(n, 'B3', 'LTM')
    c3 = np.zeros(len(D[n]['B3'])); c3[[i for i, _ in EV[n]['B3'][1:]]] = 1; D[n]['chg_B3'] = c3
V2['H1_B3_LTM_sum'] = rot_test('ic_B3_LTM')
V2['H1_B3_changes'] = rot_test('chg_B3')

# --- chorus = repeat_of chains only (no embedding merge) -> Déjame has no chorus
saved = {n: D[n]['chorus'] for n in SONGS}
for n in SONGS:
    st = D[n]['st']; rep = {r['repeat_of'] for r in st if r['repeat_of'] is not None}
    D[n]['chorus'] = {r['stanza'] for r in st if r['repeat_of'] is not None or r['stanza'] in rep}
V2['chorus_repeat_only_sets'] = {SH[n]: sorted(D[n]['chorus']) for n in SONGS}
V2['H1_repeatonly_LTM_sum'] = rot_test('ic_LTM')
for n in SONGS: D[n]['chorus'] = saved[n]

# --- exploratory (post hoc, after seeing lag profile): last 4 beats before chorus entry
W_saved = W
W = 4
V2['EXPL_last4_LTM'] = rot_test('ic_LTM'); V2['EXPL_last4_changes'] = rot_test('chg_series')
W = W_saved

# --- IC per chord event (surprise net of harmonic rhythm): mean IC of events in 16-beat pre-chorus window vs song event mean
def pe_test(key, nperm=5000):
    def st_(rot):
        v = []
        for n in SONGS:
            s = D[n][key]; c = D[n]['chg'].copy(); c[EV[n]['B'][0][0]] = 0
            if rot: k = rng.integers(W, len(s) - W); s = np.roll(s, k); c = np.roll(c, k)
            base = s[c > 0].mean()
            for b in entries(n):
                m = c[b - W:b] > 0
                if m.any(): v.append(s[b - W:b][m].mean() - base)
        return np.mean(v), len(v)
    obs, k = st_(False); null = np.array([st_(True)[0] for _ in range(nperm)])
    return dict(obs_bits_per_event=round(float(obs), 3), p_one_sided=round(float((1 + (null >= obs).sum()) / (nperm + 1)), 4), n=k)
V2['H1_IC_per_event_LTM'] = pe_test('ic_LTM')

# --- EXPL: harmonic surprise lives in instrumental passages? (post hoc, seen in surprise_location)
def instr_test(key, chgkey='chg', excl_edges=True, nperm=5000):
    def st_(rot):
        num = den = 0; vals = []
        for n in SONGS:
            s = D[n][key].copy(); c = D[n][chgkey].copy(); bt = D[n]['beat_type'].copy()
            if excl_edges:   # drop intro (before first stanza) and outro (after last stanza span)
                t0 = np.array(D[n]['ch']['t0']); keep = (t0 >= D[n]['sp'][0][0]) & (t0 < D[n]['sp'][-1][1])
            else: keep = np.ones(len(s), bool)
            if rot: k = rng.integers(W, len(s) - W); s = np.roll(s, k); c = np.roll(c, k); keep_s = keep
            ev = (c > 0) & keep & (s > 0)
            si = s[ev & (bt == 'instr')]; sv = s[ev & (bt != 'instr')]
            if len(si) > 2 and len(sv) > 2: vals.append(si.mean() - sv.mean())
        return float(np.mean(vals)), len(vals)
    obs, k = st_(False); null = np.array([st_(True)[0] for _ in range(nperm)])
    return dict(obs_instr_minus_vocal_bits_per_event=round(obs, 3), p_one_sided=round(float((1 + (null >= obs).sum()) / (nperm + 1)), 4), songs=k)
V2['EXPL_instr_vs_vocal_IC_LTM_noedges'] = instr_test('ic_LTM')
V2['EXPL_instr_vs_vocal_IC_LTM_all'] = instr_test('ic_LTM', excl_edges=False)
V2['EXPL_instr_vs_vocal_IC_B3_noedges'] = instr_test('ic_B3_LTM', 'chg_B3')
V2['EXPL_instr_vs_vocal_IC_STM_noedges'] = instr_test('ic_STM')
# is the instrumental surprise just chord-detection noise? essentia/B agreement by section
agsec = {}
for n in SONGS:
    pa = [parse(a) for a in D[n]['As']]; pb = [parse(b) for b in D[n]['B3']]; bt = D[n]['beat_type']
    agsec[SH[n]] = {ty: round(float(np.mean([pa[i] == pb[i] for i in range(len(pa)) if pa[i] and pb[i] and bt[i] == ty])), 3) for ty in ('verse', 'chorus', 'instr')}
V2['agreement_by_section_B3_vs_essentia'] = agsec

# --- EXPL: harmonic rhythm chorus vs verse, null = rotate section labels against chord-change series
def hr_test(nperm=5000):
    out = {}
    def d_(n, k):
        c = np.roll(D[n]['chg'], k); bt = D[n]['beat_type']
        return 4 * (c[bt == 'chorus'].mean() - c[bt == 'verse'].mean())
    pooled_obs = []; pooled_null = np.zeros(nperm)
    for n in SONGS:
        obs = d_(n, 0); null = np.array([d_(n, rng.integers(W, len(D[n]['chg']) - W)) for _ in range(nperm)])
        out[SH[n]] = dict(chorus_minus_verse_changes_per4=round(float(obs), 3), p_two_sided=round(float((1 + (np.abs(null - null.mean()) >= abs(obs - null.mean())).sum()) / (nperm + 1)), 4))
        pooled_obs.append(obs); pooled_null += null
    out['pooled_mean'] = dict(obs=round(float(np.mean(pooled_obs)), 3), p_one_sided=round(float((1 + (pooled_null / 5 >= np.mean(pooled_obs)).sum()) / (nperm + 1)), 4))
    return out
V2['EXPL_HR_chorus_vs_verse'] = hr_test()

# --- Selva: is the verse I (major/7) vs chorus i? raw chroma D vs D# share, verse vs chorus beats
n = 'Selva Negra'; C = np.load(AUD / f'{n}.npz')['chroma'].astype(float)[:, :len(D[n]['ch']['B'])]
Cn = C / (C.sum(0, keepdims=True) + 1e-9); bt = D[n]['beat_type']
V2['selva_chroma_share'] = {ty: {NOTES[k]: round(float(Cn[k, bt == ty].mean()), 3) for k in (11, 2, 3, 9, 10, 4, 6, 7)} for ty in ('verse', 'chorus', 'instr')}
# bootstrap by stanza for D minus D# share, verse vs chorus
t0 = np.array(D[n]['ch']['t0'])
per = []
for (a, b), r in zip(D[n]['sp'], D[n]['st']):
    m = (t0 >= a) & (t0 < b)
    per.append((r['stanza'] in D[n]['chorus'], float(Cn[2, m].mean() - Cn[3, m].mean())))
vv = np.array([x for c, x in per if not c]); cc = np.array([x for c, x in per if c])
bs = [rng.choice(cc, len(cc)).mean() - rng.choice(vv, len(vv)).mean() for _ in range(5000)]
V2['selva_D_minus_Dsharp_chorus_minus_verse'] = dict(diff=round(float(cc.mean() - vv.mean()), 3), ci95=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                                                     n_verse_stanzas=len(vv), n_chorus_stanzas=len(cc), verse_mean=round(float(vv.mean()), 3), chorus_mean=round(float(cc.mean()), 3))
# B3 degree runs, Selva verse vs chorus
ton = READ[n][0]
V2['selva_B3_degree_share'] = {ty: Counter(degree(*parse(x), ton) for x, t in zip(D[n]['B3'], bt) if t == ty and parse(x)).most_common(5) for ty in ('verse', 'chorus')}
V2['n_tests_variants'] = 12
json.dump(V2, open(OUT / 'variants.json', 'w'), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(json.dumps(V2, ensure_ascii=False, indent=0, default=str))
