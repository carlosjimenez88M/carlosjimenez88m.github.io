"""Is 2020 a real change in Maluma's words, or would any split of his releases look like one?
Every release is scored with words learned without it. All 462 ways to call 6 of the 11 releases 'late' are compared with the real one."""
import json, sys
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import corpus as C

ALL = C.songs(True)
KINDS = {'all': 'every Maluma song', 'solo': 'without songs with guests', 'shared words': 'only words Arjona or Mana also use, so that spellings like "vamo" do not count'}


def setup(kind):
    global R, D, BY, rel
    T = [s for s in ALL if s['artist'] == 'maluma' and not (kind == 'solo' and s['guest'])]
    known = {w for s in ALL if s['artist'] != 'maluma' for w in s['tokens']}
    keep = lambda s: {w for w in s['tokens'] if kind != 'shared words' or w in known}
    R = sorted({(s['year'], s['album']) for s in T}); vocab = {w: k for k, w in enumerate(sorted({w for s in T for w in keep(s)}))}
    D = np.zeros((len(T), len(vocab)))
    for i, s in enumerate(T): D[i, [vocab[w] for w in keep(s)]] = 1
    rel = np.array([R.index((s['year'], s['album'])) for s in T]); BY = np.array([D[rel == k].sum(0) for k in range(len(R))])


def z(a, b):
    """tidylo's weighted log odds of two groups, first minus second."""
    t = a + b; ya, yb = np.where(a > 0, a + t, 0), np.where(b > 0, b + t, 0); y = ya + yb
    with np.errstate(all='ignore'):
        f = lambda v: np.where(v > 0, (np.log(v / (v.sum() - v)) - np.log(y / (y.sum() - y))) / np.sqrt(1 / v + 1 / y), 0)
        return np.nan_to_num(f(ya) - f(yb))


def gap(late):
    late = np.array([k in late for k in range(len(R))]); v = []
    for k in range(len(R)):
        o = np.arange(len(R)) != k; s = z(BY[late & o].sum(0), BY[~late & o].sum(0)); d = D[rel == k]
        v.append(float(((d @ s) / d.sum(1)).mean()))
    v = np.array(v); return float(v[late].mean() - v[~late].mean()), v


def main():
    res = {}
    for kind, what in KINDS.items():
        setup(kind); real = tuple(k for k, (y, _) in enumerate(R) if y >= 2020); g, v = gap(real); C_ = list(combinations(range(len(R)), len(real)))
        every = [gap(c)[0] for c in C_]; order = sorted(zip(every, C_), reverse=True)
        res[kind] = dict(what=what, gap=round(g, 3), splits=len(every), rank=int(sum(x >= g - 1e-12 for x in every)), median=round(float(np.median(every)), 3), runner_up=[round(order[1][0], 3), [R[k][1] for k in order[1][1]]], by_release={f'{y} {a}': round(float(x), 3) for (y, a), x in zip(R, v)})
    (C.R / 'out/split2020.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    for k, r in res.items(): print(k, r['gap'], 'rank', r['rank'], 'of', r['splits'], 'median', r['median'], r['runner_up'])


if __name__ == '__main__': main()
