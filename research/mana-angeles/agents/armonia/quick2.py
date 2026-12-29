import sys; from pathlib import Path
exec(open(Path(__file__).parent / 'variants.py').read().replace("print(json.dumps(V2", "0 and print(json.dumps(V2"))
W = 4; print('last4 IC per event', pe_test('ic_LTM'))
out = {}
prof1 = []; profc = []; nov_off = []; rows_ = []
for n in SONGS:
    z = np.load(AUD / f'{n}.npz'); nov = z['novelty'].astype(float)[:len(D[n]['chg'])]
    s = D[n]['ic_LTM']; zs = (s - s.mean()) / s.std(); c = D[n]['chg']
    for b in entries(n):
        prof1.append([zs[b + o] for o in range(-8, 8)]); profc.append([c[b + o] for o in range(-8, 8)])
        w = nov[b - 8:b + 8]; nov_off.append(int(np.argmax(w)) - 8)
        ch_off = [o for o in range(-8, 8) if c[b + o] > 0]
        big = [(o, round(float(s[b + o]), 2), D[n]['ch']['B'][b + o]) for o in range(-4, 0) if s[b + o] > 0]
        rows_.append((SH[n], round(D[n]['ch']['t0'][b], 1), 'nov_peak_off', int(np.argmax(w)) - 8, 'changes -4..-1', big))
print('per-beat IC z (-8..7)', np.round(np.mean(prof1, 0), 2).tolist())
print('per-beat change prob', np.round(np.mean(profc, 0), 2).tolist())
print('novelty peak offsets (beats rel. LRC entry)', nov_off, 'median', np.median(nov_off))
for r in rows_: print(r)
