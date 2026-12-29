"""forma: LRC timestamps as a temporal score of song form (35 songs, 3 albums).
Reads the private cache; writes only numbers/labels (no lyrics) to agents/forma/out/.
Usage: .venv/bin/python agents/forma/form.py [--gap 4] [--kmult 1.0] [--tag base]
"""
import json, re, sys, itertools, argparse
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[4]
CACHE = ROOT / '.research-cache/mana-angeles'
OUT = Path(__file__).resolve().parent / 'out'; OUT.mkdir(exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument('--gap', type=float, default=4.0)
ap.add_argument('--kmult', type=float, default=1.0)
ap.add_argument('--match', type=float, default=0.5)
ap.add_argument('--kcap', type=float, default=0.6)
ap.add_argument('--exact', action='store_true')
ap.add_argument('--tag', default='base')
ap.add_argument('--nperm', type=int, default=20000)
args = ap.parse_args()
rng = np.random.default_rng(20261223)

TAG = {'Cuando los ángeles lloran': 'ang', '¿Dónde jugarán los niños?': 'nin', 'Falta amor': 'fal'}
TS = re.compile(r'^\[(\d+):(\d+(?:\.\d+)?)\]\s*(.*)$')

def toks(s):
    return re.findall(r"[a-záéíóúüñ]+", s.lower().replace('’', "'"))

STRONG = set('aeoáéóíú')
def syl_word(w):
    w = re.sub(r'qu(?=[eiéí])', 'q', w); w = re.sub(r'gu(?=[eiéí])', 'g', w)
    w = re.sub(r'y$', 'i', w)              # final y is vocalic
    w = re.sub(r'(?<=[^aeiouáéíóúü])y(?=[^aeiouáéíóúü]|$)', 'i', w)
    w = w.replace('h', '')                 # silent h does not block hiatus/diphthong
    n = 0
    for run in re.findall(r'[aeiouáéíóúü]+', w):
        s = sum(c in STRONG for c in run)
        n += max(1, s)
    return max(n, 1) if w else 0
def syl(line):
    return sum(syl_word(w) for w in toks(line))

def line_sim(a, b):
    A, B = set(a), set(b)
    return len(A & B) / max(1, len(A | B))
def stanza_sim(sa, sb):
    """share of lines of the shorter stanza having a near-identical line (Jaccard>=.6) in the other"""
    if len(sa) > len(sb): sa, sb = sb, sa
    hit = sum(any(line_sim(x, y) >= 0.6 for y in sb) for x in sa)
    return hit / max(1, len(sa))

L = json.loads((CACHE / 'lyrics.json').read_text())
songs, blocks, lines_out = [], [], []
for key, r in L.items():
    alb = TAG[r['album']]; n = int(r['n']); dur = float(r['itunes_seconds'])
    syn = [TS.match(x) for x in r['synced'].splitlines()]
    syn = [(int(m[1]) * 60 + float(m[2]), m[3].strip()) for m in syn if m]
    blanks = [t for t, s in syn if not s]
    sl = [(t, s) for t, s in syn if s]
    stz = [[x.strip() for x in st.splitlines() if x.strip()]
           for st in re.split(r'\n\s*\n', r['plain'].strip()) if st.strip()]
    sid = [i for i, st in enumerate(stz) for _ in st]
    assert len(sid) == len(sl)
    t = np.array([x[0] for x in sl]); S = np.array([syl(x[1]) for x in sl], float)
    assert np.all(np.diff(t) >= 0), key
    nxt = np.append(t[1:], dur)
    ioi = nxt - t
    k = np.median(ioi[:-1] / np.maximum(S[:-1], 1)) if len(t) > 2 else 0.25
    k = min(k, args.kcap)
    dcap = args.kmult * k * S + 1.0
    end = np.minimum(nxt, t + dcap)
    for b in blanks:                       # explicit blank stamp = end of vocal phrase
        j = np.searchsorted(t, b, side='right') - 1
        if j >= 0 and t[j] < b < end[j]: end[j] = b
    # sung coverage, merged; gaps < args.gap absorbed into sung sections
    segs = []
    for a, b in zip(t, end):
        if segs and a - segs[-1][1] < args.gap: segs[-1][1] = max(segs[-1][1], b)
        else: segs.append([a, b])
    gaps = []
    prev = 0.0
    for a, b in segs:
        if a - prev >= args.gap or prev == 0.0: gaps.append((prev, a, 'intro' if prev == 0.0 else 'inner'))
        prev = b
    if dur - prev > 0: gaps.append((prev, dur, 'outro'))
    gaps = [g for g in gaps if g[1] - g[0] > 0]
    intro = t[0]; outro = max(0.0, dur - segs[-1][1])
    inner = [g[1] - g[0] for g in gaps if g[2] == 'inner']
    instr = intro + outro + sum(inner)
    sung = dur - instr
    # form labels
    toks_lines = [[toks(x) for x in st] for st in stz]
    norm = [' '.join(sum(tl, [])) for tl in toks_lines]
    labels, rep, reps_of = [], [], []
    firsts = []  # (label, index)
    for i, tl in enumerate(toks_lines):
        best, bj = 0, None
        for lab, j in firsts:
            s = 1.0 if norm[i] == norm[j] else (0 if args.exact else stanza_sim(tl, toks_lines[j]))
            if s > best: best, bj = s, (lab, j)
        if bj and best >= (1.0 if args.exact else args.match):
            labels.append(bj[0] + ("" if norm[i] == norm[bj[1]] else "'")); rep.append(True); reps_of.append(bj[1])
        else:
            lab = chr(ord('A') + len(firsts)); firsts.append((lab, i)); labels.append(lab); rep.append(False); reps_of.append(None)
    st_t0 = np.array([t[sid.index(i)] for i in range(len(stz))])
    st_t1 = np.array([end[len(sid) - 1 - sid[::-1].index(i)] for i in range(len(stz))])
    recurring = {l.rstrip("'") for l, rp in zip(labels, rep) if rp}
    first_rep = st_t0[rep.index(True)] if any(rep) else np.nan
    first_chorus = min([st_t0[i] for i, l in enumerate(labels) if l in recurring], default=np.nan)
    new_after60 = sum((not rp) and st_t0[i] >= 0.6 * dur for i, rp in enumerate(rep))
    # delivery evolution: syllables/s over continuous lines (IOI not containing a gap), slope vs relative time
    cont = (ioi <= dcap + 0.5) & (np.arange(len(t)) < len(t) - 1)
    rate = S / np.maximum(end - t, 0.5)
    rel = t / dur
    slope = np.polyfit(rel[cont], rate[cont], 1)[0] if cont.sum() > 5 else np.nan
    half = rel < 0.5
    songs.append(dict(album=alb, n=n, title=r['title'], dur=dur, n_lines=len(t), n_stanzas=len(stz),
        n_unique=len(firsts), repeat_share=float(np.mean(rep)), intro=round(intro, 2), outro=round(outro, 2),
        inner_gap_total=round(sum(inner), 2), n_inner_gaps=len(inner), max_inner_gap=round(max(inner, default=0), 2),
        instr=round(instr, 2), sung=round(sung, 2), instr_share=instr / dur,
        first_repeat_s=first_rep, first_repeat_frac=first_rep / dur, first_chorus_s=first_chorus,
        first_chorus_frac=first_chorus / dur, new_after60=new_after60,
        lines_per_min=60 * len(t) / sung, syl_total=int(S.sum()), syl_per_s=S.sum() / sung,
        syl_per_s_h1=S[half].sum() / max(1e-9, (end - t)[half].sum()),
        syl_per_s_h2=S[~half].sum() / max(1e-9, (end - t)[~half].sum()),
        rate_slope=slope, k_s_per_syl=k, form=''.join(l if len(l) == 1 else l for l in labels),
        form_seq=' '.join(labels)))
    for i in range(len(stz)):
        blocks.append(dict(album=alb, n=n, kind='stanza', t0=round(st_t0[i], 2), t1=round(st_t1[i], 2),
                           label=labels[i], is_repeat=rep[i], stanza=i))
    for g in gaps:
        blocks.append(dict(album=alb, n=n, kind='gap_' + g[2], t0=round(g[0], 2), t1=round(g[1], 2),
                           label='', is_repeat=False, stanza=-1))
    for i in range(len(t)):
        lines_out.append(dict(album=alb, n=n, line=i, stanza=sid[i], t=t[i], end=round(end[i], 2), syl=int(S[i])))

D = pd.DataFrame(songs)
B = pd.DataFrame(blocks).sort_values(['album', 'n', 't0'])
D.to_csv(OUT / f'songs_{args.tag}.csv', index=False)
B.to_csv(OUT / f'form_blocks_{args.tag}.csv', index=False)
pd.DataFrame(lines_out).to_csv(OUT / f'lines_{args.tag}.csv', index=False)

# ---------------- Q1 album contrasts ----------------
def hedges(a, b):
    na, nb = len(a), len(b); sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp * (1 - 3 / (4 * (na + nb) - 9)) if sp > 0 else np.nan
METRICS = [('instr_share', +1), ('first_repeat_frac', +1), ('outro', +1), ('new_after60', -1), ('dur', +1), ('syl_per_s', 0)]
EXTRA = ['intro', 'inner_gap_total', 'sung', 'instr', 'first_chorus_frac', 'n_unique', 'n_stanzas', 'repeat_share',
         'lines_per_min', 'rate_slope', 'first_repeat_s']
def contrast(col, grpA, grpB, direction, nperm):
    sub = D[D.album.isin(grpA + grpB)].copy()
    x = sub[col].to_numpy(float); isA = sub.album.isin(grpA).to_numpy()
    ok = ~np.isnan(x); x, isA = x[ok], isA[ok]
    obs = x[isA].mean() - x[~isA].mean()
    perm = np.array([(lambda m: x[m].mean() - x[~m].mean())(rng.permutation(isA)) for _ in range(nperm)])
    if direction > 0: p = (1 + (perm >= obs).sum()) / (nperm + 1)
    elif direction < 0: p = (1 + (perm <= obs).sum()) / (nperm + 1)
    else: p = (1 + (np.abs(perm) >= abs(obs)).sum()) / (nperm + 1)
    a, b = x[isA], x[~isA]
    bd, bg = [], []
    for _ in range(4000):
        ra, rb = rng.choice(a, len(a)), rng.choice(b, len(b))
        bd.append(ra.mean() - rb.mean()); bg.append(hedges(ra, rb))
    return dict(metric=col, A='+'.join(grpA), B='+'.join(grpB), nA=len(a), nB=len(b), meanA=a.mean(), meanB=b.mean(),
                diff=obs, diff_lo=np.percentile(bd, 2.5), diff_hi=np.percentile(bd, 97.5),
                g=hedges(a, b), g_lo=np.nanpercentile(bg, 2.5), g_hi=np.nanpercentile(bg, 97.5), p=p,
                direction=direction)
rows = []
for col, d in METRICS:
    rows.append(contrast(col, ['ang'], ['nin', 'fal'], d, args.nperm) | {'family': 'primary'})
    for o in ['nin', 'fal']:
        rows.append(contrast(col, ['ang'], [o], d, args.nperm // 4) | {'family': 'secondary'})
for col in EXTRA:
    rows.append(contrast(col, ['ang'], ['nin', 'fal'], 0, args.nperm // 4) | {'family': 'descriptive'})
Q1 = pd.DataFrame(rows)
prim = Q1.family == 'primary'
ps = Q1.loc[prim, 'p'].to_numpy(); order = np.argsort(ps); holm = np.empty_like(ps); run = 0
for r_, i in enumerate(order): run = max(run, min(1, (len(ps) - r_) * ps[i])); holm[i] = run
Q1.loc[prim, 'p_holm'] = holm
Q1.to_csv(OUT / f'q1_contrasts_{args.tag}.csv', index=False)

# dumb predictor: does instr_share just follow duration?
import numpy.linalg as la
X = np.column_stack([np.ones(len(D)), D.dur, (D.album == 'ang').astype(float)])
beta = la.lstsq(X, D.instr_share, rcond=None)[0]
# permutation for album coefficient controlling for dur (Freedman-Lane)
X0 = X[:, :2]; b0 = la.lstsq(X0, D.instr_share, rcond=None)[0]; res0 = D.instr_share - X0 @ b0
cnt = 0
for _ in range(5000):
    yp = X0 @ b0 + rng.permutation(res0.to_numpy())
    if la.lstsq(X, yp, rcond=None)[0][2] >= beta[2]: cnt += 1
dumb = dict(beta_ang_given_dur=beta[2], beta_dur_per_min=beta[1] * 60, p_freedman_lane=(cnt + 1) / 5001)

# decomposition of extra length
dec = {}
for c in ['dur', 'sung', 'instr', 'intro', 'inner_gap_total', 'outro']:
    dec[c] = {a: float(D[D.album == a][c].mean()) for a in ['ang', 'nin', 'fal']}

# ---------------- Q2 template ----------------
def lev(a, b):
    m, n = len(a), len(b); d = np.arange(n + 1)
    for i in range(1, m + 1):
        prev, d[0] = d[0], i
        for j in range(1, n + 1):
            cur = d[j]; d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1])); prev = cur
    return d[n]
def canon(seq):  # strip primes; relabel by first appearance
    seq = [s.rstrip("'") for s in seq]; mp = {}
    return [mp.setdefault(s, chr(65 + len(mp))) for s in seq]
def nlev(a, b): return lev(a, b) / max(len(a), len(b))
seqs = [canon(s.split()) for s in D.form_seq]
N = len(seqs); Dm = np.array([[nlev(seqs[i], seqs[j]) for j in range(N)] for i in range(N)])
meand = Dm.sum(1) / (N - 1)
med = int(np.argmin(meand))
# also N/R binary (new vs repeat) sequences
nr = [['R' if "'" in x or x in s.split()[:i] else 'N' for i, x in enumerate(s.split())] for s in D.form_seq]
# null 1: shuffle stanza order within each song, keep label multisets
off = ~np.eye(N, dtype=bool)
obs_mean = Dm[off].mean()
nullm = []
for _ in range(300):
    sh = [canon(list(rng.permutation(s))) for s in seqs]
    Dn = np.array([[nlev(sh[i], sh[j]) if j > i else 0 for j in range(N)] for i in range(N)])
    nullm.append(Dn[np.triu_indices(N, 1)].mean())
nullm = np.array(nullm)
# null 2: within-album vs between-album distance
alb = D.album.to_numpy()
def wb(lbl):
    same = (lbl[:, None] == lbl[None, :]) & off; diff = lbl[:, None] != lbl[None, :]
    return Dm[same].mean() - Dm[diff].mean()
obs_wb = wb(alb); null_wb = np.array([wb(rng.permutation(alb)) for _ in range(10000)])
# album-level mean distance to the global medoid
D['dist_to_medoid'] = Dm[med]; D['mean_form_dist'] = meand; D['canon_form'] = [''.join(s) for s in seqs]
D[['album', 'n', 'title', 'canon_form', 'dist_to_medoid', 'mean_form_dist']].drop(columns='title').to_csv(
    OUT / f'q2_form_distances_{args.tag}.csv', index=False)
q2 = dict(medoid=dict(album=D.album[med], n=int(D.n[med]), title=D.title[med], form=''.join(seqs[med])),
          mean_pair_dist=obs_mean, shuffled_null_mean=float(nullm.mean()), shuffled_null_sd=float(nullm.std()),
          p_less_than_shuffled=float((1 + (nullm <= obs_mean).sum()) / (len(nullm) + 1)),
          within_minus_between=obs_wb, p_within_lt_between=float((1 + (null_wb <= obs_wb).sum()) / 10001),
          by_album_mean_dist_to_medoid={a: float(D[D.album == a].dist_to_medoid.mean()) for a in ['ang', 'nin', 'fal']},
          outliers=D.sort_values('mean_form_dist', ascending=False)[['album', 'n', 'title', 'canon_form', 'mean_form_dist']].head(6).to_dict('records'),
          most_typical=D.sort_values('mean_form_dist')[['album', 'n', 'title', 'canon_form', 'mean_form_dist']].head(6).to_dict('records'))
# Q2b: does ang differ in distance to medoid? permutation
q2['ang_vs_rest_dist_to_medoid'] = contrast('dist_to_medoid', ['ang'], ['nin', 'fal'], 0, 5000)

# ---------------- Q3 track order ----------------
FEATS = ['syl_per_s', 'instr_share', 'dur', 'first_chorus_frac', 'lines_per_min']
q3 = {}
for a in ['ang', 'nin', 'fal']:
    sub = D[D.album == a].sort_values('n')
    Z = sub[FEATS].to_numpy(float)
    Z = np.where(np.isnan(Z), np.nanmean(Z, 0), Z)
    Z = (Z - Z.mean(0)) / Z.std(0)
    def stat(Zo): return np.linalg.norm(np.diff(Zo, axis=0), axis=1).sum()
    def stat1(z): return np.abs(np.diff(z)).sum()
    obs = stat(Z); perms = [rng.permutation(len(Z)) for _ in range(100000)]
    null = np.array([stat(Z[p]) for p in perms])
    res = dict(obs=obs, null_mean=null.mean(), z=(obs - null.mean()) / null.std(),
               p_more_contrast=float((1 + (null >= obs).sum()) / (len(null) + 1)), per_feature={})
    for fi, f in enumerate(FEATS):
        nf = np.array([stat1(Z[p, fi]) for p in perms[:20000]]); o = stat1(Z[:, fi])
        res['per_feature'][f] = dict(obs=o, null_mean=nf.mean(), p_more=float((1 + (nf >= o).sum()) / 20001),
                                     p_less=float((1 + (nf <= o).sum()) / 20001))
    # lag-1 autocorrelation of syl_per_s along order
    q3[a] = res

summary = dict(params=vars(args), dumb_predictor=dumb, decomposition_means=dec, q2=q2, q3=q3,
               q1_primary=Q1[prim][['metric', 'meanA', 'meanB', 'diff', 'diff_lo', 'diff_hi', 'g', 'g_lo', 'g_hi', 'p', 'p_holm']].to_dict('records'),
               n_tests=dict(q1_primary=6, q1_secondary=12, q2=3, q3=3))
(OUT / f'summary_{args.tag}.json').write_text(json.dumps(summary, indent=1, default=float, ensure_ascii=False))
print(json.dumps(summary, indent=1, default=lambda o: round(float(o), 4), ensure_ascii=False)[:6000])
