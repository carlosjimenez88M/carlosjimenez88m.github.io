"""armonia: harmonic language, information content, and H1 (surprise precedes chorus). Numbers only."""
import json, re, unicodedata, math
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).parent; MA = HERE.parents[1]; ROOT = MA.parents[1]
AUD = MA / 'outputs/audio'; CACHE = ROOT / '.research-cache/mana-angeles'; OUT = HERE / 'out'
NOTES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
norm = lambda s: re.sub(r'[^a-z ]', '', ''.join(c for c in unicodedata.normalize('NFKD', s.lower()) if not unicodedata.combining(c)))
slug = lambda s: re.sub(r'[^a-z]+', '_', ''.join(c for c in unicodedata.normalize('NFKD', s.lower()) if not unicodedata.combining(c))).strip('_')
rng = np.random.default_rng(7)
SONGS = ['Como Un Perro Enloquecido', 'Selva Negra', 'Hundido en Un Rincón', 'El Reloj Cucú', 'Déjame Entrar']
SH = {'Como Un Perro Enloquecido': 'Perro', 'Selva Negra': 'Selva', 'Hundido en Un Rincón': 'Hundido', 'El Reloj Cucú': 'Reloj', 'Déjame Entrar': 'Dejame'}

def parse(c):
    if c == 'N': return None
    m = re.match(r'^([A-G][#b]?)(.*)$', c); r = NOTES.index(m.group(1)); q = m.group(2)
    return r, {'': 'M', 'm': 'm', '7': '7'}.get(q, 'M')

# ---------- key readings
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
def key_rank(cm):
    r = [(np.corrcoef(cm, np.roll(MAJ, k))[0, 1], k, 'maj') for k in range(12)] + [(np.corrcoef(cm, np.roll(MIN, k))[0, 1], k, 'min') for k in range(12)]
    return sorted(r, reverse=True)[:4]
# fixed readings: solid ones from brief; ambiguous ones -> two readings
READ = {'El Reloj Cucú': [(4, 'maj')], 'Selva Negra': [(11, 'min')], 'Déjame Entrar': [(9, 'min')],
        'Hundido en Un Rincón': [(4, 'maj'), (9, 'maj')], 'Como Un Perro Enloquecido': [(4, 'maj'), (11, 'maj')]}
ROM = ['I', 'bII', 'II', 'bIII', 'III', 'IV', '#IV', 'V', 'bVI', 'VI', 'bVII', 'VII']
def degree(r, q, ton):
    d = (r - ton[0]) % 12; s = ROM[d]
    return (s.lower() if q == 'm' else s) + ('7' if q == '7' else '')
def function(r, q, ton):
    d = (r - ton[0]) % 12
    if ton[1] == 'maj':
        if (d, q) in [(0, 'M'), (0, '7'), (9, 'm'), (4, 'm')]: return 'T'
        if (d, q) in [(5, 'M'), (2, 'm'), (5, 'm'), (8, 'M'), (5, '7')]: return 'S'
        if (d, q) in [(7, 'M'), (7, '7'), (11, 'm'), (4, 'M'), (4, '7')]: return 'D'   # III/III7 = V/vi
        if (d, q) in [(10, 'M'), (7, 'm'), (3, 'M')]: return 'Mod'
        return 'O'
    else:
        if (d, q) in [(0, 'm'), (3, 'M')]: return 'T'
        if (d, q) in [(5, 'm'), (5, 'M'), (5, '7'), (2, 'm'), (8, 'M')]: return 'S'
        if (d, q) in [(7, 'M'), (7, '7'), (7, 'm'), (11, 'M')]: return 'D'
        if (d, q) in [(10, 'M'), (10, '7'), (0, 'M'), (0, '7')]: return 'Mod'
        return 'O'

# ---------- Witten-Bell interpolated n-gram, order <=2
class WB:
    def __init__(self, V, order=2):
        self.V = V; self.o = order; self.c = defaultdict(Counter)
    def add(self, seq):
        for i, w in enumerate(seq):
            for k in range(self.o + 1):
                if i - k < 0: break
                self.c[tuple(seq[i - k:i])][w] += 1
    def dist(self, ctx):
        p = np.full(len(self.V), 1.0 / len(self.V))
        for k in range(0, self.o + 1):
            if k > len(ctx): break
            h = tuple(ctx[len(ctx) - k:]) if k else ()
            cnt = self.c.get(h)
            if not cnt: continue
            n = sum(cnt.values()); t = len(cnt)
            v = np.zeros(len(self.V))
            for w, x in cnt.items(): v[self.V[w]] = x
            p = (v + t * p) / (n + t)
        return p

def ent_from_dist(p): p = p[p > 0]; return float(-(p * np.log2(p)).sum())

# ---------- data
rows = json.loads((CACHE / 'stanzas.json').read_text())
E = np.load(CACHE / 'stanza_emb.npy'); idx = json.loads((CACHE / 'stanza_emb_index.json').read_text())
emb = {(i['album'], i['n'], i['stanza']): E[k] / np.linalg.norm(E[k]) for k, i in enumerate(idx)}
lyr = json.loads((CACHE / 'lyrics.json').read_text())
D = {}
for name in SONGS:
    ch = json.load(open(OUT / f'chords_{slug(name)}.json'))
    z = np.load(AUD / f'{name}.npz')
    st = sorted([r for r in rows if r['album'].startswith('Cuando') and norm(r['title']) == norm(name)], key=lambda r: r['stanza'])
    lk = [k for k in lyr if k.startswith('Cuando') and norm(k.split('|')[2]) == norm(name)][0]
    lt = sorted(float(m.group(1)) * 60 + float(m.group(2)) for m in re.finditer(r'\[(\d+):(\d+\.\d+)\]\s*\S', lyr[lk]['synced']))
    D[name] = dict(ch=ch, st=st, lt=np.array(lt), cm=z['chroma'].astype(float).mean(1))

res = {'keys': {}, 'agreement': {}, 'songs': {}}
for name in SONGS:
    res['keys'][SH[name]] = [[NOTES[k] + ' ' + q, round(float(r), 3)] for r, k, q in key_rank(D[name]['cm'])]

# ---------- 1. agreement A vs B
for name in SONGS:
    A = D[name]['ch']['A']; B = D[name]['ch']['B']
    pa = [parse(a) for a in A]; pb = [parse(b) for b in B]
    pb3 = [(x[0], 'M' if x[1] == '7' else x[1]) if x else None for x in pb]
    ok = [i for i in range(len(A)) if pa[i] and pb3[i]]
    full = np.mean([pa[i] == pb3[i] for i in ok]); root = np.mean([pa[i][0] == pb3[i][0] for i in ok])
    # A smoothed with 5-beat majority
    As = [Counter([a for a in A[max(0, i - 2):i + 3] if a != 'N']).most_common(1)[0][0] if any(a != 'N' for a in A[max(0, i - 2):i + 3]) else 'N' for i in range(len(A))]
    pas = [parse(a) for a in As]
    fulls = np.mean([pas[i] == pb3[i] for i in ok if pas[i]])
    chance = np.mean([np.mean([pa[(i + s) % len(A)] == pb3[i] for i in ok if pa[(i + s) % len(A)]]) for s in range(32, len(A) - 32, 7)])
    D[name]['As'] = As
    res['agreement'][SH[name]] = dict(n_beats=len(ok), full_label=round(float(full), 3), root_only=round(float(root), 3),
                                    full_label_A_smoothed5=round(float(fulls), 3), chance_full_circshift=round(float(chance), 3))

# ---------- helper: events, spans
def events(labels):
    ev = []  # (beat_index, (root,q))
    prev = None
    for i, c in enumerate(labels):
        p = parse(c)
        if p is None: continue
        if p != prev: ev.append((i, p)); prev = p
    return ev
def tok_int(ev):
    out = []
    for j, (i, (r, q)) in enumerate(ev):
        out.append(('S', q) if j == 0 else ((r - ev[j - 1][1][0]) % 12, q))
    return out
def tok_deg(ev, ton): return [degree(r, q, ton) for i, (r, q) in ev]

def groups(name):
    st = D[name]['st']; key = lambda r: r['stanza'] if r['repeat_of'] is None else r['repeat_of']
    par = {r['stanza']: key(r) for r in st}
    al, n = st[0]['album'], st[0]['n']
    uniq = [r['stanza'] for r in st if r['repeat_of'] is None and (al, n, r['stanza']) in emb]
    for a in uniq:
        for b in uniq:
            if a < b and float(emb[(al, n, a)] @ emb[(al, n, b)]) >= 0.85: par[b] = par.get(a, a) if par[a] == a else par[a]
    root = lambda s: s if par[s] == s else root(par[s])
    g = {r['stanza']: root(r['stanza']) for r in st}
    sizes = Counter(g.values())
    chorus = {s for s, gg in g.items() if sizes[gg] >= 2}
    return g, chorus

def spans(name):
    st = D[name]['st']; lt = D[name]['lt']
    starts = [r['start'] for r in st]
    dl = np.diff(lt); med = float(np.median(dl[(dl > 0.5) & (dl < 10)]))
    out = []
    for j, r in enumerate(st):
        nxt = starts[j + 1] if j + 1 < len(st) else r['start'] + r['n_lines'] * med + med
        out.append((r['start'], min(nxt, r['start'] + r['n_lines'] * med)))
    return out, med

# ---------- 2/3. per-song language, entropy, loop, harmonic rhythm
alltok = defaultdict(set)
EV = {}
for name in SONGS:
    EV[name] = {'B': events(D[name]['ch']['B']), 'As': events(D[name]['As'])}
for name in SONGS:
    for meth in ('B', 'As'):
        alltok[meth] |= set(tok_int(EV[name][meth]))

def cond_entropy(seq, k):
    if k == 0:
        c = Counter(seq); n = sum(c.values()); return -sum(v / n * math.log2(v / n) for v in c.values())
    ctx = Counter(); joint = Counter()
    for i in range(k, len(seq)):
        ctx[tuple(seq[i - k:i])] += 1; joint[tuple(seq[i - k:i + 1])] += 1
    n = sum(joint.values())
    return -sum(v / n * math.log2(v / ctx[j[:-1]]) for j, v in joint.items())

for name in SONGS:
    ch = D[name]['ch']; B = ch['B']; t0 = np.array(ch['t0']); nb = len(B)
    ev = EV[name]['B']; ton = READ[name][0]
    degs = tok_deg(ev, ton)
    sp, med = spans(name); g, chorus = groups(name)
    beat_type = np.array(['instr'] * nb, dtype=object)
    for (a, b), r in zip(sp, D[name]['st']):
        m = (t0 >= a) & (t0 < b); beat_type[m] = 'chorus' if r['stanza'] in chorus else 'verse'
    # harmonic rhythm: changes per 4 beats by section type
    chg = np.zeros(nb); chg[[i for i, _ in ev[1:]]] = 1
    hr = {ty: round(float(chg[beat_type == ty].mean() * 4), 3) for ty in ('verse', 'chorus', 'instr') if (beat_type == ty).any()}
    # loop period: agreement of beat labels at lag L
    lab = np.array(B)
    ag = {L: float(np.mean(lab[:-L] == lab[L:])) for L in range(2, 65)}
    best = sorted(ag.items(), key=lambda x: -x[1])[:4]
    def loop_in(mask):
        idxs = np.flatnonzero(mask); s = set(idxs)
        a = {L: np.mean([lab[i] == lab[i + L] for i in idxs if i + L in s]) for L in range(4, 65) if sum(1 for i in idxs if i + L in s) > 20}
        return sorted(a.items(), key=lambda x: -x[1])[:3]
    # entropy (degree tokens and interval tokens)
    ti = tok_int(ev)
    Hs = {}
    for nm, seq in (('deg', degs), ('int', ti[1:])):
        h = [cond_entropy(seq, k) for k in (0, 1, 2)]
        sh = np.array([[cond_entropy([seq[q] for q in rng.permutation(len(seq))], k) for k in (1, 2)] for _ in range(300)])
        Hs[nm] = dict(H0=round(h[0], 3), H1=round(h[1], 3), H2=round(h[2], 3),
                      H1_shuffled=round(float(sh[:, 0].mean()), 3), H2_shuffled=round(float(sh[:, 1].mean()), 3), n_events=len(seq), alphabet=len(set(seq)))
    # degree histogram (by beats) & function shares, both readings
    rd = {}
    for ton_ in READ[name]:
        cnt = Counter(); fcnt = Counter()
        for c in B:
            p = parse(c)
            if p: cnt[degree(*p, ton_)] += 1; fcnt[function(*p, ton_)] += 1
        tot = sum(cnt.values())
        rd[NOTES[ton_[0]] + ' ' + ton_[1]] = dict(top_degrees=[[k, round(v / tot, 3)] for k, v in cnt.most_common(8)],
                                                 function_share={k: round(v / tot, 3) for k, v in fcnt.most_common()})
    # degree n-gram loops by section (compressed degrees)
    sec_runs = {}
    for ty in ('verse', 'chorus', 'instr'):
        dd = [degree(*p, ton) for (i, p) in ev if beat_type[i] == ty]
        bi = Counter(zip(dd, dd[1:], dd[2:], dd[3:]))
        sec_runs[ty] = dict(top_4grams=[[' '.join(k), v] for k, v in bi.most_common(3)],
                            distinct_chords=len(set(dd)), H0_deg=round(cond_entropy(dd, 0), 3) if dd else None,
                            beats=int((beat_type == ty).sum()))
    res['songs'][SH[name]] = dict(tonic_readings=rd, harmonic_rhythm_changes_per4beats=hr, loop_lag_beats_top=[[L, round(a, 3)] for L, a in best],
                                  loop_by_section={ty: [[L, round(float(a), 3)] for L, a in loop_in(beat_type == ty)] for ty in ('verse', 'chorus', 'instr')},
                                  entropy=Hs, sections=sec_runs, line_dur_s=round(med, 2),
                                  chorus_stanzas=sorted(chorus), n_stanzas=len(D[name]['st']))
    D[name].update(beat_type=beat_type, chg=chg, sp=sp, chorus=chorus, g=g)

# ---------- IC series (LTM LOSO, STM, both)
def ic_series(name, meth='B', model='LTM', order=2):
    V = {w: i for i, w in enumerate(sorted(alltok[meth], key=str))}; V['<unk>'] = len(V)
    nb = len(D[name]['ch']['B']); ev = EV[name][meth]; seq = [w if w in V else '<unk>' for w in tok_int(ev)]
    ltm = WB(V, order)
    for o in SONGS:
        if o != name: ltm.add(tok_int(EV[o][meth]))
    stm = WB(V, order); s = np.zeros(nb); ent = np.zeros(nb)
    for j, w in enumerate(seq):
        ctx = seq[max(0, j - order):j]
        pl = ltm.dist(ctx); ps = stm.dist(ctx)
        if model == 'LTM': p = pl
        elif model == 'STM': p = ps
        else:
            hl, hs = ent_from_dist(pl) / np.log2(len(V)), ent_from_dist(ps) / np.log2(len(V))
            wl, ws = hl ** -1, hs ** -1; p = (wl * pl + ws * ps) / (wl + ws)
        s[ev[j][0]] = -np.log2(p[V[w]]); ent[ev[j][0]] = ent_from_dist(p)
        stm.add_one = None
        stm.c  # incremental update
        for k in range(order + 1):
            if j - k < 0: break
            stm.c[tuple(seq[j - k:j])][w] += 1
    s[ev[0][0]] = 0.0  # first event uninformative
    return s

for name in SONGS:
    for model in ('LTM', 'STM', 'BOTH'):
        D[name]['ic_' + model] = ic_series(name, 'B', model)
    D[name]['ic_As_LTM'] = ic_series(name, 'As', 'LTM')
    res['songs'][SH[name]]['mean_IC_per_event_LTM'] = round(float(D[name]['ic_LTM'][D[name]['ic_LTM'] > 0].mean()), 3)
    res['songs'][SH[name]]['mean_IC_per_event_STM'] = round(float(D[name]['ic_STM'][D[name]['ic_STM'] > 0].mean()), 3)

# ---------- H1 test
W = 16
def entries(name, which='chorus'):
    st = D[name]['st']; ch = D[name]['chorus']; t0 = np.array(D[name]['ch']['t0']); out = []
    for j, r in enumerate(st):
        isc = r['stanza'] in ch; prevc = j > 0 and st[j - 1]['stanza'] in ch
        if (which == 'chorus' and isc and not prevc) or (which == 'verse' and not isc and (j == 0 or prevc or True) and not isc):
            b = int(np.searchsorted(t0, r['start']))
            if b >= W: out.append(b)
    return out
def stat(series_by_song, ent_by_song, agg='sum'):
    vals = []
    for name, s in series_by_song.items():
        base = s.mean() if agg == 'sum' else None
        for b in ent_by_song[name]:
            w = s[b - W:b]
            vals.append(w.mean() - base if agg == 'sum' else w.max())
    return float(np.mean(vals)), len(vals)
def rot_test(key, which='chorus', agg='sum', nperm=10000):
    ser = {n: D[n][key] for n in SONGS}; ent = {n: entries(n, which) for n in SONGS}
    obs, k = stat(ser, ent, agg)
    if agg == 'max':  # max needs a baseline: compare with rotated
        pass
    null = np.empty(nperm)
    for i in range(nperm):
        rs = {n: np.roll(s, rng.integers(W, len(s) - W)) for n, s in ser.items()}
        null[i] = stat(rs, ent, agg)[0]
    sd = null.std()
    return dict(obs=round(obs, 4), null_mean=round(float(null.mean()), 4), z=round(float((obs - null.mean()) / sd), 2),
                p_one_sided=round(float((1 + (null >= obs).sum()) / (nperm + 1)), 4), n_entries=k,
                ci95_obs_minus_null=[round(float(obs - np.percentile(null, 97.5)), 4), round(float(obs - np.percentile(null, 2.5)), 4)])
for n in SONGS: D[n]['chg_series'] = D[n]['chg'].astype(float)
H = {}
H['PRIMARY_LTM_sum_before_chorus'] = rot_test('ic_LTM')
H['dumb_changes_before_chorus'] = rot_test('chg_series')
H['STM_sum_before_chorus'] = rot_test('ic_STM')
H['BOTH_sum_before_chorus'] = rot_test('ic_BOTH')
H['LTM_max_before_chorus'] = rot_test('ic_LTM', agg='max')
H['LTM_sum_before_verse_entries'] = rot_test('ic_LTM', which='verse')
H['essentia_smoothed_LTM_before_chorus'] = rot_test('ic_As_LTM')
# residual: IC beyond change rate -> IC per event (mean of nonzero) in window vs song
def per_event(name_key):
    for n in SONGS:
        s = D[n][name_key]; D[n][name_key + '_pe'] = s
H['n_tests'] = 7
# per-song breakdown of primary
per = {}
for n in SONGS:
    s = D[n]['ic_LTM']; c = D[n]['chg']
    per[SH[n]] = [dict(beat=b, t=round(D[n]['ch']['t0'][b], 1), ic_rate_window=round(float(s[b - W:b].mean()), 3), ic_rate_song=round(float(s.mean()), 3),
                       changes_window=int(c[b - W:b].sum()), changes_song_per16=round(float(c.mean() * 16), 2)) for b in entries(n)]
H['per_entry'] = per
# lag profile: mean IC rate (z by song) in 4-beat bins from -32 to +32 around chorus entries
prof = {}
for key in ('ic_LTM', 'chg_series'):
    rowsp = []
    for n in SONGS:
        s = D[n][key]; z = (s - s.mean()) / s.std()
        for b in entries(n):
            r_ = [float(z[b + o:b + o + 4].mean()) if 0 <= b + o and b + o + 4 <= len(s) else np.nan for o in range(-32, 32, 4)]
            rowsp.append(r_)
    prof[key] = dict(bins_start_beat=list(range(-32, 32, 4)), mean_z=[round(float(x), 3) for x in np.nanmean(rowsp, 0)])
H['lag_profile'] = prof
res['H1'] = H

# ---------- where is harmonic surprise? share of top-decile IC events by section type & pre-chorus
loc = {}
for n in SONGS:
    s = D[n]['ic_LTM']; bt = D[n]['beat_type'].copy()
    for b in entries(n): bt[b - W:b] = np.where(bt[b - W:b] == 'chorus', 'chorus', 'prechorus16')
    evi = np.flatnonzero(s > 0); thr = np.percentile(s[evi], 90); top = evi[s[evi] >= thr]
    loc[SH[n]] = {ty: dict(beat_share=round(float((bt == ty).mean()), 3), top10_share=round(float((bt[top] == ty).mean()), 3)) for ty in ('verse', 'chorus', 'instr', 'prechorus16')}
res['surprise_location'] = loc

# ---------- text novelty vs harmonic surprise per stanza
tx = {'stanza_level': {}}
allr = []
for n in SONGS:
    st = D[n]['st']; al, nn = st[0]['album'], st[0]['n']
    key = lambda r: r['stanza'] if r['repeat_of'] is None else r['repeat_of']
    V = [emb.get((al, nn, key(r))) for r in st]
    nov = [np.nan] + [1 - max(float(V[j] @ V[i]) for i in range(j)) for j in range(1, len(st))]
    t0 = np.array(D[n]['ch']['t0'])
    def stanza_vals(s, n=n, t0=t0):
        inside = []; before = []
        for (a, b) in D[n]['sp']:
            m = (t0 >= a) & (t0 < b); inside.append(float(s[m].mean()) if m.any() else np.nan)
            k = int(np.searchsorted(t0, a)); before.append(float(s[max(0, k - W):k].mean()) if k > 0 else np.nan)
        return np.array(inside), np.array(before)
    D[n]['nov'] = np.array(nov); D[n]['stanza_vals'] = stanza_vals
    ins, bef = stanza_vals(D[n]['ic_LTM'])
    tx['stanza_level'][SH[n]] = [dict(stanza=r['stanza'], start=round(r['start'], 1), chorus=r['stanza'] in D[n]['chorus'],
                                      text_novelty=None if np.isnan(nv) else round(nv, 3), harm_ic_inside=round(a, 3), harm_ic_16before=round(b, 3))
                                 for r, nv, a, b in zip(st, nov, ins, bef)]
def tx_stat(series_key, which, rot=None):
    xs, ys = [], []
    for n in SONGS:
        s = D[n][series_key]
        if rot is not None: s = np.roll(s, rot[n])
        ins, bef = D[n]['stanza_vals'](s); v = ins if which == 'inside' else bef
        m = ~np.isnan(D[n]['nov']) & ~np.isnan(v)
        if m.sum() < 4: continue
        from scipy.stats import rankdata
        xs += list((rankdata(D[n]['nov'][m]) - 0.5) / m.sum()); ys += list((rankdata(v[m]) - 0.5) / m.sum())
    return float(np.corrcoef(xs, ys)[0, 1])
for which in ('inside', 'before'):
    obs = tx_stat('ic_LTM', which)
    null = np.array([tx_stat('ic_LTM', which, {n: rng.integers(W, len(D[n]['ic_LTM']) - W) for n in SONGS}) for _ in range(2000)])
    tx[f'rank_corr_text_novelty_vs_harm_{which}'] = dict(r=round(obs, 3), p_two_sided=round(float((1 + (np.abs(null) >= abs(obs)).sum()) / 2001), 4),
                                                       null_sd=round(float(null.std()), 3))
res['text_vs_harmony'] = tx
res['n_tests_total'] = 7 + 2

# ---------- Selva in degrees: verse vs refrain
n = 'Selva Negra'; ton = READ[n][0]; B = D[n]['ch']['B']; bt = D[n]['beat_type']
sel = {}
for ty in ('verse', 'chorus', 'instr'):
    c = Counter(degree(*parse(x), ton) for x, t in zip(B, bt) if t == ty and parse(x))
    tot = sum(c.values())
    sel[ty] = dict(degree_share=[[k, round(v / tot, 3)] for k, v in c.most_common(7)], changes_per4=res['songs']['Selva']['harmonic_rhythm_changes_per4beats'].get(ty))
# per-stanza degree runs (compressed) for Selva
t0 = np.array(D[n]['ch']['t0']); runs = []
for (a, b), r in zip(D[n]['sp'], D[n]['st']):
    m = np.flatnonzero((t0 >= a) & (t0 < b))
    seq = [degree(*parse(B[i]), ton) for i in m if parse(B[i])]
    cr = [x for k, x in enumerate(seq) if k == 0 or x != seq[k - 1]]
    runs.append(dict(stanza=r['stanza'], chorus=r['stanza'] in D[n]['chorus'], group=D[n]['g'][r['stanza']], beats=len(m), run=' '.join(cr[:12])))
sel['stanza_runs'] = runs
res['selva'] = sel
json.dump(res, open(OUT / 'results.json', 'w'), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o))

# ---------- figure data: beat-level strip
import csv
with open(OUT / 'harmonic_strip.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['song', 'beat', 't0', 't1', 'chord_B', 'chord_essentia_smoothed', 'degree', 'function', 'degree_alt', 'function_alt', 'section', 'stanza', 'is_chorus_entry', 'ic_ltm', 'ic_stm', 'ic_both', 'chord_change'])
    for n in SONGS:
        ch = D[n]['ch']; t0 = np.array(ch['t0']); stz = np.full(len(t0), -1)
        for (a, b), r in zip(D[n]['sp'], D[n]['st']): stz[(t0 >= a) & (t0 < b)] = r['stanza']
        ent = set(entries(n)); R = READ[n]
        for i, c in enumerate(ch['B']):
            p = parse(c)
            dg = degree(*p, R[0]) if p else 'N'; fn = function(*p, R[0]) if p else 'N'
            dga = degree(*p, R[1]) if p and len(R) > 1 else ''; fna = function(*p, R[1]) if p and len(R) > 1 else ''
            w.writerow([SH[n], i, ch['t0'][i], ch['t1'][i], c, D[n]['As'][i], dg, fn, dga, fna, D[n]['beat_type'][i], int(stz[i]), int(i in ent),
                        round(float(D[n]['ic_LTM'][i]), 3), round(float(D[n]['ic_STM'][i]), 3), round(float(D[n]['ic_BOTH'][i]), 3), int(D[n]['chg'][i])])
print(json.dumps({k: res[k] for k in ('keys', 'agreement')}, indent=0, ensure_ascii=False))
print(json.dumps(res['H1'], ensure_ascii=False)[:3000])
