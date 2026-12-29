"""armonia: re-run chords on the accompaniment stem (htdemucs no_vocals, cache) to rule out the voice driving chroma.
Same beat grid as outputs/audio. Writes derived chroma (.npy) and out/novocals.json."""
from pathlib import Path
import librosa
exec(open(Path(__file__).parent / 'variants.py').read().replace("print(json.dumps(V2", "0 and print(json.dumps(V2"))
SR, HOP = 22050, 512
NV = {}
for n in SONGS:
    f = OUT / f'chroma_novocals_{slug(n)}.npy'
    if not f.exists():
        y, _ = librosa.load(CACHE / 'stems/htdemucs' / n / 'no_vocals.wav', sr=SR, mono=True)
        yh = librosa.effects.harmonic(y)
        C = librosa.feature.chroma_cqt(y=yh, sr=SR, hop_length=HOP)
        bt = np.load(AUD / f'{n}.npz')['beat_times'][1:].astype(float)
        fr = librosa.time_to_frames(bt, sr=SR, hop_length=HOP)
        np.save(f, librosa.util.sync(C, fr, aggregate=np.median).astype(np.float32))
    C = np.load(f)[:, :len(D[n]['B3'])]
    D[n]['NV'] = vit3(C); EV[n]['NV'] = events(D[n]['NV'])
    pa = [parse(a) for a in D[n]['NV']]; pb = [parse(b) for b in D[n]['B3']]; pe = [parse(a) for a in D[n]['As']]
    NV.setdefault('agree_novocals_vs_fullmix_B3', {})[SH[n]] = round(float(np.mean([pa[i] == pb[i] for i in range(len(pa)) if pa[i] and pb[i]])), 3)
    NV.setdefault('agree_novocals_vs_essentia', {})[SH[n]] = round(float(np.mean([pa[i] == pe[i] for i in range(len(pa)) if pa[i] and pe[i]])), 3)
    c = np.zeros(len(D[n]['NV'])); c[[i for i, _ in EV[n]['NV'][1:]]] = 1; D[n]['chg_NV'] = c
alltok['NV'] = set()
for n in SONGS: alltok['NV'] |= set(tok_int(EV[n]['NV']))
for n in SONGS: D[n]['ic_NV_LTM'] = ic_series(n, 'NV', 'LTM')
NV['H1_primary_window16_NV_LTM'] = rot_test('ic_NV_LTM'); NV['H1_window16_NV_changes'] = rot_test('chg_NV')
W = 4; NV['EXPL_last4_NV_LTM'] = rot_test('ic_NV_LTM'); NV['EXPL_last4_NV_changes'] = rot_test('chg_NV'); W = 16
for n in SONGS: D[n]['chg_full'] = D[n]['chg']; D[n]['chg'] = D[n]['chg_NV']
NV['EXPL_HR_chorus_vs_verse_NV'] = hr_test()
NV['HR_by_section_NV'] = {SH[n]: {ty: round(float(D[n]['chg_NV'][D[n]['beat_type'] == ty].mean() * 4), 3) for ty in ('verse', 'chorus', 'instr')} for n in SONGS}
for n in SONGS: D[n]['chg'] = D[n]['chg_full']
# Selva degrees on accompaniment
n = 'Selva Negra'; bt = D[n]['beat_type']
NV['selva_NV_degree_share'] = {ty: Counter(degree(*parse(x), READ[n][0]) for x, t in zip(D[n]['NV'], bt) if t == ty and parse(x)).most_common(6) for ty in ('verse', 'chorus', 'instr')}
t0 = np.array(D[n]['ch']['t0']); runs = []
for (a, b), r in zip(D[n]['sp'], D[n]['st']):
    m = np.flatnonzero((t0 >= a) & (t0 < b)); seq = [degree(*parse(D[n]['NV'][i]), READ[n][0]) for i in m if parse(D[n]['NV'][i])]
    runs.append([r['stanza'], r['stanza'] in D[n]['chorus'], ' '.join(x for k, x in enumerate(seq) if k == 0 or x != seq[k - 1])])
NV['selva_NV_stanza_runs'] = runs
# entropy per section on accompaniment, all songs
NV['H0_deg_by_section_NV'] = {}
for n in SONGS:
    bt = D[n]['beat_type']; ev = EV[n]['NV']
    NV['H0_deg_by_section_NV'][SH[n]] = {ty: dict(H0=round(cond_entropy([degree(*p, READ[n][0]) for i, p in ev if bt[i] == ty], 0), 2),
                                                  distinct=len({p for i, p in ev if bt[i] == ty})) for ty in ('verse', 'chorus', 'instr')}
# text novelty vs harmony on NV
for n in SONGS: D[n]['ic_LTM_full'] = D[n]['ic_LTM']; D[n]['ic_LTM'] = D[n]['ic_NV_LTM']
obs = tx_stat('ic_LTM', 'inside'); null = np.array([tx_stat('ic_LTM', 'inside', {n: rng.integers(W, len(D[n]['ic_LTM']) - W) for n in SONGS}) for _ in range(2000)])
NV['text_novelty_vs_harm_inside_NV'] = dict(r=round(obs, 3), p=round(float((1 + (np.abs(null) >= abs(obs)).sum()) / 2001), 4))
for n in SONGS: D[n]['ic_LTM'] = D[n]['ic_LTM_full']
json.dump(NV, open(OUT / 'novocals.json', 'w'), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(json.dumps(NV, ensure_ascii=False, default=str))
# add NV chords to the strip
import pandas as pd
df = pd.read_csv(OUT / 'harmonic_strip.csv')
df['chord_novocals'] = np.concatenate([D[n]['NV'] for n in SONGS])
df['ic_ltm_novocals'] = np.round(np.concatenate([D[n]['ic_NV_LTM'] for n in SONGS]), 3)
df.to_csv(OUT / 'harmonic_strip.csv', index=False)
