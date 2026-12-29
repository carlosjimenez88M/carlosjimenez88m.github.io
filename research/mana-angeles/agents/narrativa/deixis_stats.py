"""Estadística de deixis por canción (agente narrativa). Lee out/stanza_deixis.csv (persona.py).

A priori (fijado antes de ver números de esta ronda):
  H1a  Ángeles > controles en proporción de estrofas cantadas con 2ª persona (modo ADDR).
  H1b  Ángeles > controles en proporción de estrofas cantadas con imperativo.
  H2   giro yo->nosotros (1ª plural ausente en la 1ª mitad y presente en la 2ª) más frecuente en
       canciones sociales/ecológicas (lista fijada por tema: ang 2,6,7,8,11; nin 5; fal 6).
Exploratorio (declarado): narración (NARR), preguntas, negación, vocativos, giro 3ª->2ª,
  tipo de destinatario (codificado a mano, post hoc, tras leer las letras).
Prueba: permutación de etiquetas de disco entre las 35 canciones (unilateral para H1, bilateral
  para exploratorios), bootstrap por canción para IC, GEE logística (cluster=canción) como variante.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import fisher_exact
import statsmodels.api as sm
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent; OUT = HERE / 'out'
rng = np.random.default_rng(20261223)
d = pd.read_csv(OUT / 'stanza_deixis.csv')
d['addr'] = (d['mode'] == 'ADDR').astype(int)
d['narr'] = (d['mode'] == 'NARR').astype(int)
d['has_imp'] = (d['imp'] > 0).astype(int)
d['has_q'] = (d['q'] > 0).astype(int)
d['has_voc'] = (d['voc'] > 0).astype(int)
d['has_we'] = (d['p1p'] > 0).astype(int)
d['has_2p'] = (d['p2p'] > 0).astype(int)
d['song'] = d['album'] + '-' + d['n'].astype(str)

SOCIAL = {('ang', 2), ('ang', 6), ('ang', 7), ('ang', 8), ('ang', 11), ('nin', 5), ('fal', 6)}
SOCIAL_BROAD = SOCIAL | {('nin', 6), ('nin', 12), ('fal', 9)}
# Destinatario dominante de la 2ª persona, codificado a mano tras leer (POST HOC):
ADDRESSEE = {
 'ang': {1: 'amante', 2: 'no-humano', 3: 'amante', 4: 'no-humano', 5: 'amante', 6: 'ninguno', 7: 'no-humano/oyente',
         8: 'ninguno', 9: 'amante', 10: 'amante', 11: 'oyente', 12: 'oyente'},
 'nin': {1: 'amante', 2: 'amante', 3: 'amante', 4: 'amante', 5: 'ninguno', 6: 'amante', 7: 'oyente', 8: 'amante',
         9: 'amante', 10: 'amante', 11: 'amante', 12: 'oyente'},
 'fal': {1: 'otro-humano', 2: 'ninguno', 3: 'amante', 4: 'amante', 5: 'ninguno', 6: 'ninguno', 7: 'ninguno', 8: 'ninguno',
         9: 'ninguno', 10: 'amante', 11: 'amante'}}

def song_table(df):
    rows = []
    for (alb, n), g in df.groupby(['album', 'n'], sort=False):
        u = g[~g.is_copy]
        h = len(u) // 2
        first, second = u.iloc[:max(h, 1)], u.iloc[h:]
        k3 = max(1, len(u) // 3)
        r = dict(album=alb, n=n, title=g.title.iloc[0], n_sung=len(g), n_unique=len(u),
                 addr=g.addr.mean(), imp=g.has_imp.mean(), narr=g.narr.mean(), q=g.has_q.mean(),
                 voc=g.has_voc.mean(), we=g.has_we.mean(),
                 neg100=100 * g.neg.sum() / g.tok.sum(),
                 addr_u=u.addr.mean(), imp_u=u.has_imp.mean(), narr_u=u.narr.mean(),
                 addr_shift=u.iloc[-k3:].addr.mean() - u.iloc[:k3].addr.mean(),
                 open_mode=u.iloc[0]['mode'], close_mode=g.iloc[-1]['mode'],
                 third_to_second=int(u.iloc[:k3].addr.mean() == 0 and u.iloc[-k3:].addr.mean() > 0),
                 yo_to_we=int(first.has_we.sum() == 0 and second.has_we.sum() > 0),
                 we_any=int(u.has_we.sum() > 0),
                 social=int((alb, n) in SOCIAL), social_broad=int((alb, n) in SOCIAL_BROAD),
                 addressee=ADDRESSEE[alb][n])
        r['nonromantic_addr'] = int(r['addressee'] in ('no-humano', 'no-humano/oyente', 'oyente', 'otro-humano'))
        rows.append(r)
    return pd.DataFrame(rows)

S = song_table(d)
S.to_csv(OUT / 'song_deixis.csv', index=False)

def perm_test(vals, is_ang, n_perm=20000, side='greater'):
    obs = vals[is_ang].mean() - vals[~is_ang].mean()
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(is_ang); null[i] = vals[p].mean() - vals[~p].mean()
    if side == 'greater': pv = (np.sum(null >= obs) + 1) / (n_perm + 1)
    else: pv = (np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1)
    # bootstrap CI over songs within group
    a, c = vals[is_ang], vals[~is_ang]
    bs = [rng.choice(a, len(a)).mean() - rng.choice(c, len(c)).mean() for _ in range(5000)]
    return dict(ang=round(a.mean(), 3), ctrl=round(c.mean(), 3), diff=round(obs, 3),
                ci95=[round(np.percentile(bs, 2.5), 3), round(np.percentile(bs, 97.5), 3)], p=round(pv, 4), side=side)

res = {'n_songs': {a: int((S.album == a).sum()) for a in ('ang', 'nin', 'fal')}}
is_ang = (S.album == 'ang').values
tests = {}
for name, col, side in [('H1a_addr_sung', 'addr', 'greater'), ('H1b_imp_sung', 'imp', 'greater'),
                        ('H1a_addr_unique', 'addr_u', 'greater'), ('H1b_imp_unique', 'imp_u', 'greater'),
                        ('X_narr_sung', 'narr', 'two'), ('X_q_sung', 'q', 'two'), ('X_voc_sung', 'voc', 'two'),
                        ('X_neg100', 'neg100', 'two'), ('X_addr_shift', 'addr_shift', 'two'),
                        ('X_we_sung', 'we', 'two')]:
    tests[name] = perm_test(S[col].values.astype(float), is_ang, side=side)
    # also vs each control separately
    for ctl in ('nin', 'fal'):
        m = S.album.isin(['ang', ctl]).values
        tests[name]['vs_' + ctl] = perm_test(S[col].values[m].astype(float), is_ang[m], n_perm=5000, side=side)['p']
res['tests'] = tests

# GEE logistic at stanza level (sung), cluster = song
gee = {}
for y in ('addr', 'has_imp', 'narr'):
    m = smf.gee(f'{y} ~ C(album, Treatment("nin"))', 'song', d, family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci = m.conf_int()
    gee[y] = {k: dict(OR=round(float(np.exp(m.params[k])), 2), ci=[round(float(np.exp(ci.loc[k, 0])), 2), round(float(np.exp(ci.loc[k, 1])), 2)],
                      p=round(float(m.pvalues[k]), 4)) for k in m.params.index if k != 'Intercept'}
    d['is_ang'] = (d.album == 'ang').astype(int)
    m2 = smf.gee(f'{y} ~ is_ang', 'song', d, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci2 = m2.conf_int()
    gee[y]['ang_vs_pooled'] = dict(OR=round(float(np.exp(m2.params['is_ang'])), 2),
                                   ci=[round(float(np.exp(ci2.loc['is_ang', 0])), 2), round(float(np.exp(ci2.loc['is_ang', 1])), 2)],
                                   p=round(float(m2.pvalues['is_ang']), 4))
res['gee_sung'] = gee

# H2: yo->nosotros vs social
def fisher(col, grp):
    t = pd.crosstab(S[grp], S[col]).reindex(index=[1, 0], columns=[1, 0], fill_value=0)
    o, p = fisher_exact(t.values, alternative='greater')
    return dict(table_social_rows=t.values.tolist(), OR=None if not np.isfinite(o) else round(float(o), 2), p=round(float(p), 4))
res['H2_yo_to_we_vs_social'] = fisher('yo_to_we', 'social')
res['H2_yo_to_we_vs_social_broad'] = fisher('yo_to_we', 'social_broad')
res['H2_we_any_vs_social'] = fisher('we_any', 'social')
res['yo_to_we_songs'] = S[S.yo_to_we == 1][['album', 'n', 'title']].values.tolist()
res['we_any_songs'] = S[S.we_any == 1][['album', 'n', 'title']].values.tolist()
res['third_to_second_songs'] = S[S.third_to_second == 1][['album', 'n', 'title']].values.tolist()
res['X_third_to_second_vs_social'] = fisher('third_to_second', 'social')

# post hoc: non-romantic addressee
ct = pd.crosstab(S.album == 'ang', S.nonromantic_addr).reindex(index=[True, False], columns=[1, 0], fill_value=0)
o, p = fisher_exact(ct.values, alternative='two-sided')
res['POSTHOC_nonromantic_addressee'] = dict(ang=f"{ct.values[0,0]}/12", ctrl=f"{ct.values[1,0]}/23", OR=round(float(o), 2), p_two=round(float(p), 4),
                                            by_album=S.groupby('album').addressee.value_counts().unstack(fill_value=0).to_dict('index'))
# among songs that address someone at all
S2 = S[S.addressee != 'ninguno']
ct2 = pd.crosstab(S2.album == 'ang', S2.nonromantic_addr).reindex(index=[True, False], columns=[1, 0], fill_value=0)
o2, p2 = fisher_exact(ct2.values)
res['POSTHOC_nonromantic_among_addressing'] = dict(table=ct2.values.tolist(), OR=round(float(o2), 2), p_two=round(float(p2), 4))

# Interlocution maps: speaker x addressee (unique stanzas) and mode transitions (sung order)
maps = {}
for alb, g in d.groupby('album'):
    u = g[~g.is_copy]
    sa = pd.crosstab(u.speaker, u.addressee).reindex(index=['yo', 'nosotros', '∅'], columns=['tú', 'ustedes', '∅'], fill_value=0)
    modes = ['NONE', 'NARR', 'SELF', 'WE', 'ADDR']
    T = pd.DataFrame(0, index=modes, columns=modes)
    for _, s in g.groupby('n'):
        seq = s['mode'].tolist()
        for a, b in zip(seq[:-1], seq[1:]): T.loc[a, b] += 1
    maps[alb] = dict(speaker_x_addressee=sa.to_dict('index'), mode_transitions_sung=T.to_dict('index'),
                     mode_share_unique=(u['mode'].value_counts(normalize=True).round(3).to_dict()),
                     open_mode=S[S.album == alb].open_mode.value_counts().to_dict(),
                     close_mode=S[S.album == alb].close_mode.value_counts().to_dict())
res['interlocution_maps'] = maps
rows = []
for alb, m in maps.items():
    for sp, dd in m['speaker_x_addressee'].items():
        for ad, v in dd.items(): rows.append(dict(album=alb, kind='speaker_x_addressee', src=sp, dst=ad, count=v))
    for a, dd in m['mode_transitions_sung'].items():
        for b, v in dd.items(): rows.append(dict(album=alb, kind='mode_transition', src=a, dst=b, count=v))
pd.DataFrame(rows).to_csv(OUT / 'fig_interlocution_map.csv', index=False)
# composition check: is the Ángeles NARR excess explained by having more social songs?
ols = smf.ols('narr ~ social + C(album, Treatment("nin"))', S).fit()
res['X_narr_composition_ols'] = {k: dict(b=round(float(ols.params[k]), 3), ci=[round(float(x), 3) for x in ols.conf_int().loc[k]], p=round(float(ols.pvalues[k]), 4)) for k in ols.params.index}
res['narr_by_social_album'] = S.groupby(['album', 'social']).narr.agg(['mean', 'count']).round(3).reset_index().values.tolist()
res['social_songs_per_album'] = S.groupby('album').social.sum().to_dict()
res['n_tests'] = dict(confirmatory=3, confirmatory_variants=2, exploratory=8, posthoc=2)
json.dump(res, open(OUT / 'deixis_results.json', 'w'), indent=1, ensure_ascii=False, default=str)
print(json.dumps({k: v for k, v in res.items() if k != 'interlocution_maps'}, indent=1, ensure_ascii=False, default=str))
print(S[['album', 'n', 'title', 'addr', 'imp', 'narr', 'addr_shift', 'open_mode', 'close_mode', 'yo_to_we', 'addressee']].to_string())
