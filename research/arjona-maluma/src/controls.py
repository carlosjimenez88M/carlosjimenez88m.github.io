"""Controls that could undo the reading of measures.json. Each one is a function the skeptic agent can call by name."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import corpus as C, embed as E, measure as Q

S, A, M, K, year = Q.S, Q.A, Q.M, Q.K, Q.year
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
T = C.songs(True)


def axis(pole, model='bge', clean=True, songs=None):
    """Where each Maluma song falls between Maluma's other releases (0) and the pole (1). No third artist sets the centre."""
    V, songs = E.song_vectors(model, clean), songs or M
    out = []
    for i in songs:
        rest = [j for j in M if Q.release[j] != Q.release[i]]
        a, b = V[rest].mean(0), V[pole].mean(0)
        out.append(float((V[i] - a) @ (b - a) / ((b - a) @ (b - a))))
    return out


def two_poles():
    "Position between the rest of Maluma and Arjona, and between the rest of Maluma and Mana, without centring on three artists."
    return {f'{m} {"clean" if c else "full"} {n}': Q.trend(axis(p, m, c), M) for m in E.MODELS for c in (True, False) for n, p in (('Arjona', A), ('Mana', K))}


def no_guests():
    "The same on the 86 Maluma songs without a guest."
    I = [i for i in M if not S[i]['guest']]
    return {f'{m} {n}': Q.trend(axis(p, m, True, I), I) for m in E.MODELS for n, p in (('Arjona', A), ('Mana', K))}


def drop_one_release():
    "The slope toward each pole when one Maluma release is left out at a time: the range."
    out = {}
    for n, p in (('Arjona', A), ('Mana', K)):
        v = dict(zip(M, axis(p))); r = []
        for d in sorted({Q.release[i] for i in M}):
            I = [i for i in M if Q.release[i] != d]; r.append((Q.stats.spearmanr(year[I], [v[i] for i in I]).statistic, d[1]))
        out[n] = dict(lowest=[round(float(min(r)[0]), 3), min(r)[1]], highest=[round(float(max(r)[0]), 3), max(r)[1]])
    return out


def length():
    "Whether song length explains it: Spearman of the position with the number of distinct words, and the trend of the residual."
    n = np.array([len(T[i]['tokens']) for i in M], float); out = {}
    for name, p in (('Arjona', A), ('Mana', K)):
        v = np.array(axis(p)); b = np.polyfit(np.log(n), v, 1); out[name] = dict(with_length=round(float(Q.stats.spearmanr(n, v).statistic), 3), trend_without_length=Q.trend(v - np.polyval(b, np.log(n)), M))
    return out


def matched_years():
    "Arjona and Mana songs are older than Maluma's. Arjona by era, as the pole."
    return {e: Q.trend(axis([i for i in A if a <= year[i] <= b]), M) for e, a, b in (('1993-2000', 1993, 2000), ('2002-2010', 2002, 2010), ('2011-2017', 2011, 2017), ('2020-2025', 2020, 2025))}


def same_size_poles():
    "Arjona has 199 songs and Mana 94: 200 random poles of 60 songs each, and how often the slope toward Arjona beats the one toward Mana."
    rng = np.random.default_rng(3); V = E.song_vectors('bge', True); d = []
    for _ in range(200):
        r = [Q.stats.spearmanr(year[M], V[M] @ unit(V[rng.choice(p, 60, replace=False)].mean(0) - V[M].mean(0))).statistic for p in (A, K)]
        d.append(r[0] - r[1])
    return dict(median_difference=round(float(np.median(d)), 3), share_arjona_higher=round(float(np.mean(np.array(d) > 0)), 3))


GROUPS = {                                             # chosen after seeing the words Maluma gains: exploratory
    'street and body': 'culo culito puta hijueputa chimba mierda perreo bellaca bellaquita borracho tragos trago sudando cama',
    'Colombian speech': 'chimba hijueputa parce parcero gonorrea marica bacano guaro',
    'romantic love': 'corazón amor beso besos alma ojos sueños sueño soñar',
    'time and memory': 'historia futuro pasado recuerdo recuerdos nostalgia memoria reloj rutina tristeza soledad olvido vida morir vivir'}


def word_groups():
    "Share of songs with a word from each group, by Maluma release, next to Arjona and Mana. The trend's p assumes the group was fixed beforehand; it was not."
    docs, out = [set(s['tokens']) for s in T], {}
    for g, w in GROUPS.items():
        hit = np.array([bool(set(w.split()) & d) for d in docs], float)
        by = {f'{y} {al}': round(float(hit[[i for i in M if Q.release[i][1] == al]].mean()), 2) for y, al in sorted({(int(year[i]), Q.release[i][1]) for i in M})}
        t = Q.trend(hit[M], M); out[g] = dict(words=w, Arjona=round(float(hit[A].mean()), 2), Mana=round(float(hit[K].mean()), 2), rho=t['rho'], p_up=t['p'], **by)
    return out


def unseen_release():
    "Less circular: the words that separate Maluma before and since 2020 are learned without one release, and that release is scored with them."
    import words as W
    from collections import Counter
    docs, v = {i: Counter(set(T[i]['tokens'])) for i in M}, {}
    for r in {Q.release[i] for i in M}:
        early, late = (sum((docs[i] for i in M if Q.release[i] != r and (year[i] >= 2020) == f), Counter()) for f in (False, True))
        z = W.log_odds({'early': early, 'late': late})
        for i in M:
            if Q.release[i] == r: v[i] = float(np.mean([z['late'].get(w, 0) - z['early'].get(w, 0) for w in docs[i]]))
    by = {f'{y} {al}': round(float(np.mean([v[i] for i in M if Q.release[i][1] == al])), 3) for y, al in sorted({(int(year[i]), Q.release[i][1]) for i in M})}
    return dict(trend=Q.trend([v[i] for i in M], M), by_release=by)


def since_2020():
    "The slope toward Arjona from 2020 on, where the curve turns. 'cut' chooses the strongest starting year and repeats that choice in every shuffle."
    I, out = [i for i in M if year[i] >= 2020], {}
    for m in E.MODELS:
        v = axis(A, m); d = dict(zip(M, v)); out[m] = dict(since_2020=Q.trend([d[i] for i in I], I), cut=Q.best_cut(v, M), mean_2012_15=round(float(np.mean([d[i] for i in M if year[i] <= 2015])), 3), mean_2023_26=round(float(np.mean([d[i] for i in M if year[i] >= 2023])), 3))
    return out


CONTROLS = {f.__name__: f for f in (two_poles, no_guests, drop_one_release, length, matched_years, same_size_poles, word_groups, unseen_release, since_2020)}
if __name__ == '__main__':
    out = {}
    for k in sys.argv[1:] or CONTROLS:
        out[k] = CONTROLS[k](); print(k); [print('   ', n, v) for n, v in out[k].items()]
    if not sys.argv[1:]: (C.R / 'out/controls.json').write_text(json.dumps(out, indent=1))
