import sys; from pathlib import Path
exec(open(Path(__file__).parent / 'variants.py').read().replace("print(json.dumps(V2", "0 and print(json.dumps(V2"))
print('alphabet', {k: len(v) for k, v in alltok.items()}, 'log2', {k: round(np.log2(len(v)+1), 2) for k, v in alltok.items()})
for n in SONGS:
    s = D[n]['ic_B3_LTM']; s2 = D[n]['ic_LTM']
    # unigram LOSO baseline: order 0 model
    print(SH[n], 'B3 LTM', round(s[s > 0].mean(), 2), 'B LTM', round(s2[s2 > 0].mean(), 2), 'B3 n_events', len(EV[n]['B3']))
for n in SONGS: D[n]['ic_B3_LTM0'] = ic_series(n, 'B3', 'LTM', order=0); D[n]['ic_B3_STM'] = ic_series(n, 'B3', 'STM')
print({SH[n]: round(D[n]['ic_B3_LTM0'][D[n]['ic_B3_LTM0'] > 0].mean(), 2) for n in SONGS})
W = 4
print('last4 B3 LTM', rot_test('ic_B3_LTM')); print('last4 B3 changes', rot_test('chg_B3')); print('last4 STM', rot_test('ic_STM'))
print('last4 verse entries LTM', rot_test('ic_LTM', which='verse'))
W = 8; print('last8 LTM', rot_test('ic_LTM'))
