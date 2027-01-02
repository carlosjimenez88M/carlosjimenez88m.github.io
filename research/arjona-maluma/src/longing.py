"""Exploratory: which single option of the context cards changes most over Maluma's releases, corrected for having looked at all of them. Writes out/longing.json."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats
sys.path.insert(0, str(Path(__file__).parent))
import corpus as C, measure as Q
from context import FIELDS, READER, SECOND

d = json.loads((C.R / 'out/context.json').read_text()); S, M = Q.S, Q.M


def scan(I):
    """rho with the year for every option that 5% to 95% of the songs have; p compares each with the largest |rho| of all options in 10,000 shuffles of the releases."""
    card = [d[READER][S[i]['id']] for i in I]; opts = [(f, v) for f in FIELDS for v in sorted({c[f] for c in card}) if .05 <= np.mean([c[f] == v for c in card]) <= .95]
    X = np.array([[c[f] == v for f, v in opts] for c in card], float); z = lambda A: (A - A.mean(0)) / A.std(0); Xr = z(np.apply_along_axis(stats.rankdata, 0, X))
    names = sorted({Q.release[i] for i in I}); y = np.array([next(Q.year[i] for i in I if Q.release[i] == r) for r in names]); pos = np.array([names.index(Q.release[i]) for i in I])
    rho = lambda yy: z(stats.rankdata(yy[pos])) @ Xr / len(I); obs, rng = rho(y), np.random.default_rng(20270102); null = np.array([rho(rng.permutation(y)) for _ in range(10000)])
    top = np.abs(null).max(1)
    return sorted([dict(field=f, option=v, rho=round(float(r), 3), p=round(float((1 + (np.abs(null[:, n]) >= abs(r) - 1e-12).sum()) / 10001), 4), p_all_options=round(float((1 + (top >= abs(r) - 1e-12).sum()) / 10001), 4)) for n, ((f, v), r) in enumerate(zip(opts, obs))], key=lambda o: o['p_all_options'])


if __name__ == '__main__':
    out = {'all': scan(M), 'no_guests': scan([i for i in M if not S[i]['guest']])}
    miss = lambda i, m=READER: d[m].get(S[i]['id'], {}).get('situation') == 'missing someone'
    rel = sorted({(int(Q.year[i]), Q.release[i][1]) for i in M}); out['missing_by_release'] = {f'{y} {a}': [sum(miss(i) for i in M if Q.release[i][1] == a), sum(Q.release[i][1] == a for i in M)] for y, a in rel}
    both = [i for i in range(len(S)) if S[i]['id'] in d[SECOND]]; out['second_reader'] = dict(both=sum(miss(i) and miss(i, SECOND) for i in both), only_first=sum(miss(i) and not miss(i, SECOND) for i in both), only_second=sum(miss(i, SECOND) and not miss(i) for i in both), songs=len(both))
    out['songs'] = [dict(title=S[i]['title'], year=int(Q.year[i]), album=Q.release[i][1], register=d[READER][S[i]['id']]['register_']) for i in M if miss(i) and Q.year[i] >= 2023]
    reg = lambda I: {v: round(float(np.mean([d[READER][S[i]['id']]['register_'] == v for i in I if miss(i)])), 2) for v in ('figurative or literary', 'plain conversational', 'street or explicit')}
    out['register_when_missing'] = {'Arjona': reg(Q.A), 'Maluma 2023-26': reg([i for i in M if Q.year[i] >= 2023])}
    (C.R / 'out/longing.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for k in ('all', 'no_guests'): print(k); [print('  ', o) for o in out[k][:6]]
    for k in list(out)[2:]: print(k, json.dumps(out[k], ensure_ascii=False))
