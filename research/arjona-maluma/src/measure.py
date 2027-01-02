"""The three predictions in HYPOTHESES.md, their controls, and the exploratory counts. Writes out/measures.json."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
sys.path.insert(0, str(Path(__file__).parent))
import corpus as C, embed as E, words as W

B, rng = 10000, np.random.default_rng(20270101)
S = C.songs()
A, M, K = ([i for i, s in enumerate(S) if s['artist'] == a] for a in ('arjona', 'maluma', 'mana'))
year = np.array([s['year'] for s in S], float)
release = [(s['artist'], s['album']) for s in S]


def trend(values, idx, draws=2000):
    """Spearman with the year; p by shuffling years among releases, one-sided upward."""
    idx, v = list(idx), np.array(values, float)
    names = sorted({release[i] for i in idx}, key=lambda r: (min(year[i] for i in idx if release[i] == r), r[1]))
    y = np.array([next(year[i] for i in idx if release[i] == r) for r in names])
    pos = np.array([names.index(release[i]) for i in idx]); rng = np.random.default_rng(20270101)
    z = lambda X: (X - X.mean(-1, keepdims=True)) / X.std(-1, keepdims=True)
    rv, rho = z(stats.rankdata(v)), lambda Y: z(stats.rankdata(Y[..., pos], axis=-1)) @ rv / len(v)
    obs, null = rho(y), rho(np.array([rng.permutation(y) for _ in range(draws)]))
    return dict(rho=round(float(obs), 3), p=round(float((1 + (null >= obs - 1e-12).sum()) / (draws + 1)), 4), p_down=round(float((1 + (null <= obs + 1e-12).sum()) / (draws + 1)), 4), per_decade=round(float(np.polyfit(y[pos], v, 1)[0] * 10), 4), n=len(idx), releases=len(names))


def holm(ps):
    order, out, top = np.argsort(ps), [0] * len(ps), 0
    for k, i in enumerate(order): top = max(top, min(1, ps[i] * (len(ps) - k))); out[i] = round(float(top), 4)
    return out


def centred(V):
    """Mean of the three artists, each with the same weight, removed: what is left is what sets a song apart."""
    X = V - np.mean([V[g].mean(0) for g in (A, M, K)], 0)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def toward(V, target):
    c = V[target].mean(0)
    return V @ (c / np.linalg.norm(c))


def word_score(log):
    return {w: z for w, z in log['arjona'].items()}


def leave_one_out(S=S):
    """Mean weighted log odds (Arjona against Maluma) of the distinct words of each Maluma song, learned without its release."""
    docs = {i: Counter(set(S[i]['tokens'])) for i in A + M}          # a word counts once per song
    all_a = sum((docs[i] for i in A), Counter())
    out = {}
    for album in {release[i] for i in M}:
        rest = sum((docs[i] for i in M if release[i] != album), Counter())
        both = W.log_odds({'arjona': all_a, 'maluma': rest}); z = {w: both['arjona'].get(w, 0) - both['maluma'].get(w, 0) for w in all_a | rest}
        for i in M:
            if release[i] == album: out[i] = np.mean([z[w] for w in docs[i] if w in z])
    return [out[i] for i in M]


def best_cut(values, idx):
    """The strongest upward trend from some release onward, and how often shuffled releases give one as strong."""
    idx, v = list(idx), np.array(values, float)
    names = sorted({release[i] for i in idx}, key=lambda r: (min(year[i] for i in idx if release[i] == r), r[1]))
    y = np.array([next(year[i] for i in idx if release[i] == r) for r in names]); pos = np.array([names.index(release[i]) for i in idx])
    cuts = sorted({c for c in y if (y >= c).sum() >= 4})
    best = lambda yy: max(((stats.spearmanr(yy[pos][yy[pos] >= c], v[yy[pos] >= c]).statistic, c) for c in cuts))
    rng = np.random.default_rng(20270101); obs = best(y); null = np.array([best(rng.permutation(y))[0] for _ in range(3000)])
    return dict(from_year=int(obs[1]), rho=round(float(obs[0]), 3), p_after_choosing=round(float((1 + (null >= obs[0]).sum()) / 3001), 4))


def main():
    res = {'songs': {k: len(g) for k, g in (('arjona', A), ('maluma', M), ('mana', K))}, 'stanzas': sum(len(s['stanzas']) for s in S)}
    solo = [i for i in M if not S[i]['guest']]
    for model in E.MODELS:
        X = centred(E.song_vectors(model))
        a, k = toward(X, A), toward(X, K)
        res[model] = {'P1 toward Arjona': trend(a[M], M), 'toward Mana': trend(k[M], M), 'P2 Arjona minus Mana': trend((a - k)[M], M),
                      'P1 solo': trend(a[solo], solo), 'P2 solo': trend((a - k)[solo], solo), 'Arjona toward Maluma': trend(toward(X, M)[A], A)}
        if model == 'bge':
            res['series'] = [dict(id=S[i]['id'], artist=S[i]['artist'], album=S[i]['album'], year=S[i]['year'], title=S[i]['title'], guest=S[i]['guest'], to_arjona=round(float(a[i]), 4), to_mana=round(float(k[i]), 4), to_maluma=round(float(toward(X, M)[i]), 4)) for i in range(len(S))]
    clean = C.songs(True)
    for model in E.MODELS:                                  # the same, without ad-libs, English, names and producers' tags
        X = centred(E.song_vectors(model, True)); a, k = toward(X, A), toward(X, K)
        late, late_solo = [i for i in M if year[i] >= 2020], [i for i in solo if year[i] >= 2020]
        res[model + ' clean'] = {'P1 toward Arjona': trend(a[M], M), 'toward Mana': trend(k[M], M), 'P2 Arjona minus Mana': trend((a - k)[M], M), 'cut Arjona': best_cut(a[M], M), 'cut Mana': best_cut(k[M], M),
                                 '2020+ Arjona': trend(a[late], late), '2020+ Mana': trend(k[late], late), '2020+ difference': trend((a - k)[late], late), '2020+ Arjona, solo': trend(a[late_solo], late_solo), '2020+ Mana, solo': trend(k[late_solo], late_solo)}
        if model == 'bge':
            for r, x, y in zip(res['series'], a, k): r['to_arjona_clean'], r['to_mana_clean'] = round(float(x), 4), round(float(y), 4)
    wc = leave_one_out(clean)
    res['words clean'] = {'P3 log odds': trend(wc, M), 'cut': best_cut(wc, M), '2020+': trend([x for x, i in zip(wc, M) if year[i] >= 2020], [i for i in M if year[i] >= 2020]), '2020+ solo': trend([x for x, i in zip(wc, M) if i in set(late_solo)], late_solo)}
    for x, i in zip(wc, M): next(r for r in res['series'] if r['id'] == S[i]['id'])['word_score_clean'] = round(float(x), 4)
    w = leave_one_out()
    res['words'] = {'P3 log odds': trend(w, M), 'P3 solo': trend([x for x, i in zip(w, M) if i in set(solo)], solo)}
    for x, i in zip(w, M): next(r for r in res['series'] if r['id'] == S[i]['id'])['word_score'] = round(float(x), 4)
    by = defaultdict(list)
    for r in res['series']:
        if r['artist'] == 'maluma': by[(r['year'], r['album'])].append(r)
    res['by_release'] = [dict(year=y, album=al, songs=len(v), **{k: round(float(np.mean([r[k] for r in v])), 3) for k in ('to_arjona', 'to_mana', 'word_score', 'to_arjona_clean', 'to_mana_clean', 'word_score_clean')}) for (y, al), v in sorted(by.items())]
    X = centred(E.song_vectors('bge')); a, k = toward(X, A)[M], toward(X, K)[M]     # the three predictions, as written: 10,000 draws and Holm
    three = {'P1': trend(a, M, B), 'P2': trend(a - k, M, B), 'P3': trend(w, M, B)}
    for d, h in zip(three.values(), holm([d['p'] for d in three.values()])): d['p_holm'] = h
    res['preregistered'] = three
    (C.R / 'out/measures.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    for k in res:
        if k not in ('series', 'by_release', 'songs', 'stanzas'):
            for n, v in res[k].items(): print(f'{k:13} {n:24}', v)
    for r in res['by_release']: print(r)


if __name__ == '__main__': main()
