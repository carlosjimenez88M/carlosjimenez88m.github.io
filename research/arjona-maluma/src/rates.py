"""How many songs of each release use the words that set Arjona apart (Silge's Bayesian blues, with releases as states). Writes out/rates.json."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
sys.path.insert(0, str(Path(__file__).parent))
import corpus as C, words as W, measure as Q

STOP = set((C.R / 'src/stopwords.txt').read_text().split())


def main():
    S = C.songs(True); docs = [Counter(set(s['tokens'])) for s in S]
    g = lambda who: sum((d for d, s in zip(docs, S) if s['artist'] == who), Counter())
    z = W.log_odds({'arjona': g('arjona'), 'maluma': g('maluma')}); ga, gm = g('arjona'), g('maluma')
    diff = {w: z['arjona'].get(w, 0) - z['maluma'].get(w, 0) for w in ga | gm if w not in STOP and len(w) > 2}
    top = {'arjona': [w for w in sorted(diff, key=lambda w: -diff[w]) if ga[w] >= 10][:40], 'maluma': [w for w in sorted(diff, key=lambda w: diff[w]) if gm[w] >= 10][:40]}
    out = {'words': {k: [(w, round(diff[w], 1), ga[w], gm[w]) for w in v] for k, v in top.items()}, 'each_word': [], 'rate': {}}
    for k, v in top.items():
        print(k, ' '.join(f'{w}({ga[w]}/{gm[w]})' for w in v))
        rows = []
        for who in ('arjona', 'maluma'):
            by = defaultdict(list)
            for d, s in zip(docs, S):
                if s['artist'] == who: by[(s['year'], s['album'])].append(sum(w in d for w in v) >= (3 if k == 'arjona' else 3))
            n, N = np.array([sum(x) for x in by.values()]), np.array([len(x) for x in by.values()])
            a, b = W.beta_prior(n, N)
            for (y, al), x, m in sorted(zip(by, n, N)):
                lo, hi = stats.beta.ppf([.025, .975], a + x, b + m - x)
                rows.append(dict(artist=who, year=y, album=al, songs=int(m), with_words=int(x), raw=round(x / m, 3), rate=round(float((a + x) / (a + b + m)), 3), lo=round(float(lo), 3), hi=round(float(hi), 3)))
        out['rate'][k] = rows
        for r in rows: print(r) if r['artist'] == 'maluma' else None
        print('arjona', [(r['year'], r['rate']) for r in rows if r['artist'] == 'arjona'])
    # every frequent word inside Maluma, before 2020 and since, with a beta prior shared by all words
    e = [d for d, s in zip(docs, S) if s['artist'] == 'maluma' and s['year'] < 2020]; l = [d for d, s in zip(docs, S) if s['artist'] == 'maluma' and s['year'] >= 2020]
    early, late = sum(e, Counter()), sum(l, Counter()); zz = W.log_odds({'early': early, 'late': late})
    d2 = {w: zz['late'].get(w, 0) - zz['early'].get(w, 0) for w in early | late if early[w] + late[w] >= 8 and w not in STOP}
    o = sorted(d2, key=lambda w: d2[w]); na = sum(s['artist'] == 'arjona' for s in S)
    f = lambda w: f'{w} {early[w]/len(e):.0%}→{late[w]/len(l):.0%} (A {ga[w]/na:.0%})'
    print('MALUMA PIERDE', ' | '.join(f(w) for w in o[:28])); print('MALUMA GANA', ' | '.join(f(w) for w in o[::-1][:28]))
    out['maluma_change'] = [dict(word=w, before=round(early[w]/len(e), 3), since=round(late[w]/len(l), 3), arjona=round(ga[w]/na, 3), z=round(d2[w], 2)) for w in o]
    (C.R / 'out/rates.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__': main()
