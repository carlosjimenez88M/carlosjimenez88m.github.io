"""Speech-act profile per album via spaCy morphology (album-agnostic, no hand lexicon):
share of unique stanzas with an imperative verb (Mood=Imp), with a question mark, with 2nd-person
address (Person=2 on verbs/pronouns), and 3rd-person narrative (no 1st/2nd person at all).
Song-level counts + permutation test of album labels on per-song imperative share. Numbers only."""
import json
from pathlib import Path
import numpy as np, spacy
HERE = Path(__file__).resolve().parent; CACHE = HERE.parents[3] / '.research-cache/mana-angeles'
nlp = spacy.load('es_core_news_md'); rng = np.random.default_rng(20261222)
st = [r for r in json.load(open(CACHE / 'stanzas.json')) if r['repeat_of'] is None]
TAG = {'Cuando los ángeles lloran': 'ang', '¿Dónde jugarán los niños?': 'nin', 'Falta amor': 'fal'}
song = {}
for r in st:
    doc = nlp(r['text'].replace('\n', '. '))
    imp = any('Imp' in t.morph.get('Mood') for t in doc if t.pos_ in ('VERB', 'AUX'))
    p2 = any('2' in t.morph.get('Person') for t in doc); p1 = any('1' in t.morph.get('Person') for t in doc)
    s = song.setdefault((TAG[r['album']], r['n']), {'k': 0, 'imp': 0, 'q': 0, 'p2': 0, 'third_only': 0})
    s['k'] += 1; s['imp'] += imp; s['q'] += ('?' in r['text']); s['p2'] += p2; s['third_only'] += (not p1 and not p2)
res = {}
for t in ('ang', 'nin', 'fal'):
    S = {n: v for (tt, n), v in song.items() if tt == t}
    res[t] = {m: {'songs_with': sum(v[m] > 0 for v in S.values()), 'mean_song_share': round(np.mean([v[m] / v['k'] for v in S.values()]), 3)}
              for m in ('imp', 'q', 'p2', 'third_only')}
    res[t]['per_song_imp_share'] = {n: round(v['imp'] / v['k'], 2) for n, v in sorted(S.items())}
a = np.array([v['imp'] / v['k'] for (t, n), v in song.items() if t == 'ang'])
c = np.array([v['imp'] / v['k'] for (t, n), v in song.items() if t != 'ang'])
obs = a.mean() - c.mean(); pool = np.r_[a, c]
perm = [rng.permutation(pool) for _ in range(10000)]
res['imp_contrast_vs_pooled_controls'] = {'diff': round(obs, 3), 'p_perm_2s': round((sum(abs(p[:12].mean() - p[12:].mean()) >= abs(obs) for p in perm) + 1) / 10001, 4)}
json.dump(res, open(HERE / 'out/speech_acts.json', 'w'), indent=1); print(json.dumps(res, indent=0))
