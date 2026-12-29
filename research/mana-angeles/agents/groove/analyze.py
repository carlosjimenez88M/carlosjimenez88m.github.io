"""groove: microtiming, swing, patterns, syncopation, intensity arc, Perro tempo-vs-section.
Reads out/feat_*.npz (extract.py). Writes out/groove.json, out/fingerprint.csv, out/tempo_curve.csv, out/bar_table.csv.
Hypotheses fixed before looking (written here first):
 H1 snare sits later than kick (laid back) in every song: snare-kick mean offset > 0 ms, block-bootstrap CI excludes 0.
 H2 the four steady songs are click-locked (no cumulative wander > 20 ms from a single straight grid); Perro is not.
 H3 per-hit jitter of the steady songs is human-sized (>=5 ms SD) and positively autocorrelated (lag-1 > 0), not drum-machine white noise.
 H4 percussive intensity rises across each song (slope > 0 vs block-permutation null, blocks of 8 bars).
 H5 fills (bars far from the modal kick/snare pattern) concentrate in the bar before section boundaries (circular-shift null).
 H6 Perro: detrended tempo is higher in chorus segments (circular-shift null) and segment means explain more than random boundaries.
"""
import json, numpy as np, unicodedata, csv
from pathlib import Path
from scipy.stats import theilslopes
H = Path(__file__).resolve().parent; ROOT = H.parents[1]
rng = np.random.default_rng(7)
SONGS = ['Como Un Perro Enloquecido', 'Selva Negra', 'Hundido en Un Rincón', 'El Reloj Cucú', 'Déjame Entrar']
summ = json.load(open(ROOT / 'outputs/audio/summary.json'))
sections = json.load(open(ROOT / 'agents/musicology/out/sections.json'))
def slug(s): return unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower().replace(' ', '_')
LHL_W = np.array([0, -4, -3, -4, -2, -4, -3, -4, -1, -4, -3, -4, -2, -4, -3, -4])

def pick(env, hop, sr, delta, wait_ms=45):
    e = env / (np.percentile(env, 99) + 1e-9)
    w = lambda ms: max(1, int(round(ms / 1000 * sr / hop)))
    pk = librosa_peak(e, w(15), w(15), w(80), w(80), delta, w(wait_ms))
    # parabolic refinement
    t = []
    for p in pk:
        if 0 < p < len(e) - 1:
            a, b, c = e[p - 1], e[p], e[p + 1]; d = a - 2 * b + c
            off = 0.5 * (a - c) / d if d != 0 else 0
        else: off = 0
        t.append((p + np.clip(off, -.5, .5)) * hop / sr)
    return np.array(t), e[pk]
import librosa
def librosa_peak(e, a, b, c, d, delta, wait): return librosa.util.peak_pick(e, pre_max=a, post_max=b, pre_avg=c, post_avg=d, delta=delta, wait=wait)

def smooth_grid(bt, half=8):
    idx = np.arange(len(bt)); g = np.empty(len(bt)); per = np.empty(len(bt))
    for i in idx:
        lo, hi = max(0, i - half), min(len(bt), i + half + 1)
        p = np.polyfit(idx[lo:hi], bt[lo:hi], 1); g[i] = np.polyval(p, i); per[i] = p[0]
    return g, per
def frac_index(t, g):
    """fractional beat index for times t given grid g (linear extrapolation at ends)."""
    i = np.interp(t, g, np.arange(len(g)))
    lo = t < g[0]; hi = t > g[-1]
    i[lo] = (t[lo] - g[0]) / (g[1] - g[0]); i[hi] = len(g) - 1 + (t[hi] - g[-1]) / (g[-1] - g[-2])
    return i
def block_boot_mean(x, bars, B=2000, blk=8):
    ub = np.unique(bars); blocks = [ub[k:k + blk] for k in range(0, len(ub), blk)]
    groups = [x[np.isin(bars, b)] for b in blocks]
    est = []
    for _ in range(B):
        s = rng.integers(0, len(groups), len(groups)); v = np.concatenate([groups[k] for k in s])
        est.append(v.mean() if len(v) else np.nan)
    return [float(np.nanpercentile(est, 2.5)), float(np.nanpercentile(est, 97.5))]
def dfa_alpha(x):
    y = np.cumsum(x - x.mean()); ns = np.unique(np.logspace(np.log10(4), np.log10(len(x) // 4), 12).astype(int)); F = []
    for n in ns:
        k = len(y) // n; seg = y[:k * n].reshape(k, n); tt = np.arange(n)
        res = [s - np.polyval(np.polyfit(tt, s, 1), tt) for s in seg]; F.append(np.sqrt(np.mean(np.square(res))))
    return float(np.polyfit(np.log(ns), np.log(F), 1)[0])
def lhl(pat):  # pat: (nbars,16) bool; wraps to next bar downbeat
    out = []
    for b in range(len(pat)):
        nxt = pat[b + 1] if b + 1 < len(pat) else np.zeros(16, bool)
        seq = np.concatenate([pat[b], nxt[:1]]); w = np.concatenate([LHL_W, [0]]); s = 0
        notes = np.where(seq[:16])[0]
        for k, n in enumerate(notes):
            end = notes[k + 1] if k + 1 < len(notes) else 17
            rest = [j for j in range(n + 1, min(end, 17)) if not seq[j]]
            if rest:
                wr = max(w[j] for j in rest)
                if wr > w[n]: s += wr - w[n]
        out.append(s)
    return np.array(out, float)

def analyse(name, level='ref', delta=0.2, keep_detail=True, pctl=75):
    z = np.load(H / f'out/feat_{slug(name)}.npz'); hop, sr = int(z['hop']), int(z['sr'])
    bt = z[f'beats_{level}'].astype(float)
    ibi = np.diff(bt); bad = np.mean(np.abs(ibi / np.median(ibi) - 1) > 0.2)
    g, per = smooth_grid(bt)
    on = {b: pick(z[f'env_{b}'], hop, sr, delta) for b in ('kick', 'snare', 'hat', 'full')}
    # bar phase: choose offset o (0..3) maximising snare accent on beats 2,4 vs 1,3 and kick on beat 1
    def env_at(b, tt):
        e = z[f'env_{b}'] / np.percentile(z[f'env_{b}'], 99); w = int(0.02 * sr / hop)
        fi = np.round(tt * sr / hop).astype(int)
        return np.array([e[max(0, f - w):f + w + 1].max() if 0 <= f < len(e) else np.nan for f in fi])
    gs = np.interp(np.arange(0, len(g) - 1, 0.25), np.arange(len(g)), g)  # 16th-note grid times
    acc = {b: env_at(b, gs) for b in ('kick', 'snare', 'hat')}
    best = None
    for o in range(4):
        n16 = (len(gs) - 4 * o) // 16
        A = {b: np.nanmean(acc[b][4 * o:4 * o + 16 * n16].reshape(n16, 16), 0) for b in acc}
        sc = (A['snare'][[4, 12]].mean() - A['snare'][[0, 8]].mean()) + (A['kick'][0] - A['kick'][[4, 12]].mean())
        if best is None or sc > best[0]: best = (sc, o, A)
    _, o, prof = best
    nb = (len(g) - 1 - o) // 4
    # per-onset positions
    res = {'level': level, 'bpm_median': float(60 / np.median(per)), 'beats': len(bt), 'frac_bad_ibi': float(bad), 'bar_offset_beats': o}
    det = {}
    for b, (t, h) in on.items():
        u = frac_index(t, g) - o           # beat index from first downbeat
        q = np.round(u * 4) / 4            # nearest 16th
        dev_beats = u - q
        bi = np.clip(np.round(q).astype(int) + o, 0, len(per) - 1)
        dev_ms = dev_beats * per[bi] * 1000
        bar = np.floor(q / 4).astype(int); pos = np.round((q % 4) * 4).astype(int) % 16
        m = (bar >= 0) & (bar < nb)
        det[b] = dict(t=t[m], u=u[m], dev_ms=dev_ms[m], bar=bar[m], pos=pos[m], h=h[m])
    # microtiming on beats (pos multiple of 4) and backbeat
    K, S, Hh = det['kick'], det['snare'], det['hat']
    kb = K['pos'] % 4 == 0; sb = np.isin(S['pos'], [4, 12])
    res['kick_on_beat_mean_ms'] = float(K['dev_ms'][kb].mean()); res['snare_backbeat_mean_ms'] = float(S['dev_ms'][sb].mean())
    # paired per-bar difference snare(backbeat) - kick(on beats)
    bars = np.arange(nb); dk = np.array([K['dev_ms'][kb & (K['bar'] == i)].mean() if np.any(kb & (K['bar'] == i)) else np.nan for i in bars])
    ds = np.array([S['dev_ms'][sb & (S['bar'] == i)].mean() if np.any(sb & (S['bar'] == i)) else np.nan for i in bars])
    d = ds - dk; mm = ~np.isnan(d)
    res['snare_minus_kick_ms'] = float(np.mean(d[mm])); res['snare_minus_kick_ci'] = block_boot_mean(d[mm], bars[mm]); res['n_bars_paired'] = int(mm.sum())
    hb = Hh['pos'] % 4 == 0
    hbb = np.isin(Hh['pos'], [4, 12])
    dh = np.array([Hh['dev_ms'][hbb & (Hh['bar'] == i)].mean() if np.any(hbb & (Hh['bar'] == i)) else np.nan for i in bars])
    d2 = ds - dh; m2 = ~np.isnan(d2)
    res['snare_minus_hat_backbeat_ms'] = float(np.mean(d2[m2])); res['snare_minus_hat_ci'] = block_boot_mean(d2[m2], bars[m2])
    res['hat_on_beat_mean_ms'] = float(Hh['dev_ms'][hb].mean()) if hb.any() else None
    # dispersion
    res['jitter_sd_ms'] = {b: float(np.std(det[b]['dev_ms'][np.abs(det[b]['dev_ms']) < 40])) for b in det}
    res['jitter_mad_ms'] = {b: float(1.4826 * np.median(np.abs(det[b]['dev_ms'] - np.median(det[b]['dev_ms'])))) for b in det}
    # click test: single straight line through all beats vs smoothed grid
    idx = np.arange(len(bt)); p = np.polyfit(idx, bt, 1); wander = (g - np.polyval(p, idx)) * 1000; n5 = len(bt) // 20
    res['wander_from_straight_grid_ms'] = {'max_abs_all': float(np.max(np.abs(wander[8:-8]))), 'max_abs_body': float(np.max(np.abs(wander[n5:-n5]))), 'sd_body': float(np.std(wander[n5:-n5]))}
    # per-beat full-band deviation series from STRAIGHT grid for autocorr / DFA (only beats with an onset within 30 ms)
    tf = det['full']['t']; straight = np.polyval(p, idx); ser = []
    for x in straight:
        j = np.argmin(np.abs(tf - x)) if len(tf) else None
        ser.append((tf[j] - x) * 1000 if j is not None and abs(tf[j] - x) < 0.03 else np.nan)
    ser = np.array(ser)[n5:-n5]; sv = ser[~np.isnan(ser)]
    sl = ser[:-1], ser[1:]; mk = ~np.isnan(sl[0]) & ~np.isnan(sl[1])
    res['beat_dev_straight'] = {'sd_ms': float(np.std(sv)), 'lag1': float(np.corrcoef(sl[0][mk], sl[1][mk])[0, 1]),
                                'dfa_alpha': dfa_alpha(sv), 'dfa_alpha_shuffled': float(np.mean([dfa_alpha(rng.permutation(sv)) for _ in range(20)])), 'n': int(len(sv))}
    # swing: hats + full at 8th offbeat, phase within beat
    sw = {}
    from scipy.stats import gaussian_kde
    for b in ('hat', 'full'):
        ph = det[b]['u'] % 1; m8 = (ph > 0.40) & (ph < 0.70)
        ph16 = (det[b]['u'] * 2) % 1; m16 = (ph16 > 0.40) & (ph16 < 0.70)
        xs = np.linspace(.40, .70, 301)
        md8 = float(xs[np.argmax(gaussian_kde(ph[m8])(xs))]); md16 = float(xs[np.argmax(gaussian_kde(ph16[m16])(xs))])
        boot = []
        bars_ = det[b]['bar'][m8]; ub = np.unique(bars_); blocks = [ub[k:k + 8] for k in range(0, len(ub), 8)]
        grp = [ph[m8][np.isin(bars_, bl)] for bl in blocks]
        for _ in range(500):
            v = np.concatenate([grp[k] for k in rng.integers(0, len(grp), len(grp))]); boot.append(np.median(v))
        lo, hi = np.percentile(boot, [2.5, 97.5]); med = float(np.median(ph[m8]))
        sw[b] = {'offbeat8_phase_mode': md8, 'offbeat8_phase_median': med, 'swing8_ratio_median': med / (1 - med),
                 'swing8_ratio_ci': [float(lo / (1 - lo)), float(hi / (1 - hi))], 'offbeat8_late_ms': (med - 0.5) * 60000 / res['bpm_median'],
                 'n8': int(m8.sum()), 'offbeat16_phase_median': float(np.median(ph16[m16])), 'n16': int(m16.sum())}
        near = lambda c: float(np.mean(np.min(np.abs(((ph[:, None] - np.array(c)[None] + .5) % 1) - .5), 1) < 1 / 48))
        sw[b]['share_near_triplet'] = near([1 / 3, 2 / 3]); sw[b]['share_near_16th_8th'] = near([.25, .5, .75])
    res['swing'] = sw
    # patterns: accent (band envelope max +-20 ms) at the 16 positions of each bar, binarised at a song-specific percentile
    nb16 = min(nb, (len(gs) - 4 * o) // 16)
    A = {b: acc[b][4 * o:4 * o + 16 * nb16].reshape(nb16, 16) for b in ('kick', 'snare', 'hat')}
    nb = nb16
    pat = {b: A[b] > np.nanpercentile(A[b], pctl) for b in A}
    ks = np.hstack([pat['kick'], pat['snare']])
    keys = [''.join('1' if v else '0' for v in r) for r in ks]
    vals, cnt = np.unique(keys, return_counts=True); pr = cnt / cnt.sum()
    modal = np.array([c == '1' for c in vals[np.argmax(cnt)]])
    ham = (ks != modal).sum(1)
    V = np.hstack([A['kick'], A['snare']]); V = np.nan_to_num(V); mu = V.mean(0)
    corr = np.array([np.corrcoef(v, mu)[0, 1] if v.std() > 0 else 0 for v in V])
    res['patterns'] = {'n_bars': int(nb), 'binarise_pctl': pctl, 'n_distinct': int(len(vals)), 'entropy_bits': float(-(pr * np.log2(pr)).sum()),
                       'entropy_max_bits': float(np.log2(nb)), 'modal_share': float(pr.max()),
                       'modal_kick': vals[np.argmax(cnt)][:16], 'modal_snare': vals[np.argmax(cnt)][16:],
                       'onset_prob_kick': pat['kick'].mean(0).round(3).tolist(), 'onset_prob_snare': pat['snare'].mean(0).round(3).tolist(),
                       'onset_prob_hat': pat['hat'].mean(0).round(3).tolist(),
                       'hamming_to_modal_median': float(np.median(ham)), 'share_within4_of_modal': float(np.mean(ham <= 4)),
                       'bar_corr_to_mean_profile_median': float(np.median(corr))}
    union = pat['kick'] | pat['snare']
    sy = lhl(union); res['lhl_kick_snare_mean'] = float(sy.mean()); res['lhl_with_hat_mean'] = float(lhl(union | pat['hat']).mean())
    ham = 1 - corr  # fill score: dissimilarity to the song's mean bar
    # bar times & intensity
    bar_t0 = np.interp(np.arange(nb) * 4 + o, np.arange(len(g)), g); bar_t1 = np.interp(np.arange(nb) * 4 + o + 4, np.arange(len(g)), g)
    fr = lambda t: int(t * sr / hop)
    I = np.array([10 * np.log10(np.mean(z['rms_perc'][fr(a):fr(c)] ** 2) + 1e-12) for a, c in zip(bar_t0, bar_t1)])
    Im = np.array([10 * np.log10(np.mean(z['rms_full'][fr(a):fr(c)] ** 2) + 1e-12) for a, c in zip(bar_t0, bar_t1)])
    bar_bpm = 240 / (bar_t1 - bar_t0)
    if keep_detail:
        res['_detail'] = dict(det=det, prof=prof, bar_t0=bar_t0, bar_t1=bar_t1, I=I, Im=Im, ham=ham, lhl=sy, bar_bpm=bar_bpm, g=g, per=per, bt=bt, pat=pat)
    return res

def slope_null(y, blk=8, B=5000):
    x = np.linspace(0, 1, len(y)); s0 = np.polyfit(x, y, 1)[0]
    blocks = [y[k:k + blk] for k in range(0, len(y), blk)]; null = []
    for _ in range(B):
        yy = np.concatenate([blocks[k] for k in rng.permutation(len(blocks))]); null.append(np.polyfit(x, yy, 1)[0])
    null = np.array(null); return float(s0), float(np.mean(null >= s0)), float(np.mean(np.abs(null) >= abs(s0)))

OUT = {}; fp_rows = []; bar_rows = []; tests = 0
for name in SONGS:
    levels = ['ref'] + (['half'] if name in ('Como Un Perro Enloquecido', 'Hundido en Un Rincón') else [])
    OUT[name] = {}
    for lvl in levels:
        r = analyse(name, lvl, 0.2)
        # robustness over thresholds
        rob = {}
        for dl, pc in ((0.1, 75), (0.4, 75), (0.2, 65), (0.2, 85)):
            rr = analyse(name, lvl, dl, keep_detail=False, pctl=pc)
            rob[f'delta{dl}_p{pc}'] = {k: rr[k] for k in ('snare_minus_kick_ms', 'snare_minus_hat_backbeat_ms', 'jitter_mad_ms', 'lhl_kick_snare_mean')} | {
                'swing8_hat': rr['swing']['hat']['swing8_ratio_median'], 'offbeat8_late_ms_hat': rr['swing']['hat']['offbeat8_late_ms'], 'beat_dev_lag1': rr['beat_dev_straight']['lag1'], 'entropy_bits': rr['patterns']['entropy_bits'], 'n_distinct': rr['patterns']['n_distinct']}
        r['robust_delta'] = rob
        D = r.pop('_detail')
        if lvl == 'ref':
            yz = (D['I'] - D['I'].mean()) / D['I'].std(); ymz = (D['Im'] - D['Im'].mean()) / D['Im'].std()
            r['intensity'] = {'last_third_minus_first_third_db': float(np.mean(D['I'][-len(D['I']) // 3:]) - np.mean(D['I'][:len(D['I']) // 3]))}
            for trim in (0, 0.10, 0.15):
                k0 = int(trim * len(yz)); yy = yz[k0:len(yz) - k0] if k0 else yz; ym = ymz[k0:len(ymz) - k0] if k0 else ymz
                for blk in (8, 16):
                    s_, p1, p2 = slope_null(yy, blk); tests += 1
                    r['intensity'][f'perc_trim{trim}_blk{blk}'] = {'slope_sd_per_song': s_, 'p_one_sided_up': p1, 'p_two_sided': p2}
                r['intensity'][f'mix_trim{trim}'] = slope_null(ym, 16)[:2]
            # fills before boundaries
            bnd = np.array(summ[name]['novelty_peaks_s'])
            fill = D['ham'] >= np.quantile(D['ham'], 0.9)  # bottom 10% correlation to mean bar
            def pre_rate(shift):
                bb = (bnd + shift - D['bar_t0'][0]) % (D['bar_t1'][-1] - D['bar_t0'][0]) + D['bar_t0'][0]
                pre = np.zeros(len(fill), bool)
                for x in bb:
                    k = np.searchsorted(D['bar_t0'], x - 0.25 * (D['bar_t1'][0] - D['bar_t0'][0])) - 1  # bar ending at/just before boundary
                    if 0 <= k < len(pre): pre[k] = True
                return fill[pre].mean() if pre.any() else np.nan, pre
            obs, pre = pre_rate(0.0)
            null = np.array([pre_rate(rng.uniform(5, D['bar_t1'][-1] - 5))[0] for _ in range(2000)])
            r['fills'] = {'fill_rate_pre_boundary': float(obs), 'fill_rate_all': float(fill.mean()), 'p_circshift': float(np.mean(null >= obs)), 'n_boundaries': int(pre.sum())}
            tests += 1
            r['fills']['_pre'] = pre; r['fills']['_fill'] = fill
            # fingerprint (accent profile + onset phase histogram 48 bins of bar)
            for b in ('kick', 'snare', 'hat'):
                ph = (D['det'][b]['u'] % 4) / 4; hist, _ = np.histogram(ph, bins=48, range=(0, 1))
                for k in range(48): fp_rows.append([name, b, k, round(k / 48 * 360 + 3.75, 2), int(hist[k]), round(hist[k] / max(1, hist.sum()), 5)])
            r['accent_profile16'] = {b: np.round(D['prof'][b], 3).tolist() for b in D['prof']}
            for i in range(len(D['bar_t0'])):
                bar_rows.append([name, i, round(D['bar_t0'][i], 3), round(D['bar_bpm'][i], 3), round(D['I'][i], 2), round(float(D['ham'][i]), 3), int(D['lhl'][i]),
                                 int(r['fills']['_fill'][i]), int(r['fills']['_pre'][i])])
            del r['fills']['_pre'], r['fills']['_fill']
            if name == 'Como Un Perro Enloquecido': PERRO = D
        OUT[name][lvl] = r
        print(name, lvl, json.dumps({k: v for k, v in r.items() if k not in ('accent_profile16', 'patterns', 'robust_delta')}, default=float)[:1500])
        print('   patterns', {k: r['patterns'][k] for k in ('n_bars', 'n_distinct', 'entropy_bits', 'modal_share', 'share_within4_of_modal', 'bar_corr_to_mean_profile_median', 'modal_kick', 'modal_snare')})
        print('   robust', r['robust_delta'])

# ---- Perro tempo vs sections
D = PERRO; segs = sections['Como Un Perro Enloquecido']['segments']
CH = [(68.5, 91.2), (125.1, 150.3)]
mid = (D['bar_t0'] + D['bar_t1']) / 2; bpm = D['bar_bpm']
okb = (mid > 3.2) & (mid < 252.0)
x = mid / 60; tr = np.polyfit(x[okb], bpm[okb], 1); resid = bpm - np.polyval(tr, x)
def chorus_effect(shift):
    L = (mid[okb] + shift - 3.2) % (252.0 - 3.2) + 3.2
    ch = np.zeros(len(L), bool)
    for a, b in CH: ch |= (L >= a) & (L < b)
    return resid[okb][ch].mean() - resid[okb][~ch].mean()
obs = chorus_effect(0); null = np.array([chorus_effect(rng.uniform(10, 238)) for _ in range(5000)])
seg_b = np.array([s['t0'] for s in segs if 3.2 <= s['t0'] < 252.0] + [252.0])
def seg_r2(bounds):
    lab = np.searchsorted(bounds, mid[okb], side='right'); rr = resid[okb]
    means = {l: rr[lab == l].mean() for l in np.unique(lab)}; fit = np.array([means[l] for l in lab])
    return 1 - np.sum((rr - fit) ** 2) / np.sum((rr - rr.mean()) ** 2)
r2 = seg_r2(seg_b)
gaps = np.diff(seg_b); null_r2 = []
for _ in range(2000):
    sh = rng.uniform(0, 248.8); bb = np.sort((seg_b[:-1] - 3.2 + sh) % 248.8 + 3.2); null_r2.append(seg_r2(np.append(bb, 252.0)))
null_r2 = np.array(null_r2)
seg_tab = []
for s in segs:
    m = (mid >= s['t0']) & (mid < s['t1'])
    if m.sum(): seg_tab.append({'t0': s['t0'], 't1': s['t1'], 'bpm_mean': round(float(bpm[m].mean()), 2), 'resid_mean': round(float(resid[m].mean()), 2),
                                'n_bars': int(m.sum()), 'chorus': any(a <= s['t0'] < b for a, b in CH), 'stanza_start': bool(s['stanzas_starting'])})
# acceleration within vs across: within-segment slope (pooled) vs between
ts = theilslopes(bpm[okb], x[okb])
# lag-1 autocorr of bar tempo residual (continuous wander has high r1)
rr = resid[okb]; r1 = float(np.corrcoef(rr[:-1], rr[1:])[0, 1])
OUT['perro_tempo_sections'] = {'trend_bpm_per_min': float(tr[0]), 'theilsen': [float(ts[0]), float(ts[2]), float(ts[3])],
    'chorus_minus_other_bpm_detrended': float(obs), 'p_circshift_two_sided': float(np.mean(np.abs(null) >= abs(obs))),
    'segment_means_r2': float(r2), 'null_r2_median': float(np.median(null_r2)), 'p_r2': float(np.mean(null_r2 >= r2)),
    'bar_tempo_resid_lag1': r1, 'bar_bpm_sd': float(np.std(bpm[okb])), 'segments': seg_tab}
tests += 2
OUT['n_tests_hypothesis'] = tests
with open(H / 'out/tempo_curve.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['song', 'bar', 't0_s', 'bar_bpm', 'perc_db', 'dissim_to_mean_bar', 'lhl', 'fill', 'pre_boundary'])
    w.writerows(bar_rows)
with open(H / 'out/fingerprint.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['song', 'band', 'bin48', 'angle_deg_center', 'count', 'share']); w.writerows(fp_rows)
json.dump(OUT, open(H / 'out/groove.json', 'w'), indent=1, ensure_ascii=False, default=float)
print(json.dumps(OUT['perro_tempo_sections'], indent=1)[:3000])
