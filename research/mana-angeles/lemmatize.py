"""Lemmatize unique stanzas; keep content words plus meaning-bearing function words."""
import json, collections
from pathlib import Path
import spacy
ROOT = Path(__file__).resolve().parents[2]; CACHE = ROOT / '.research-cache/mana-angeles'
HERE = Path(__file__).parent
rows = json.loads((CACHE / 'stanzas.json').read_text())
nlp = spacy.load('es_core_news_md')
KEEP_FN = {'no', 'sin', 'nunca', 'nada', 'dónde', 'donde', 'cómo', 'qué', 'ya', 'más', 'siempre', 'jamás', 'nadie'}
FIX = json.loads((HERE / 'lemma_fixes.json').read_text()) if (HERE / 'lemma_fixes.json').exists() else {}
for r in rows:
    doc = nlp(r['text'].replace('\n', ' . '))
    lem = []
    for t in doc:
        w = t.text.lower()
        if not w.isalpha(): continue
        if w in FIX:
            if FIX[w]: lem.append(FIX[w])
            continue
        if w in KEEP_FN: lem.append(w.replace('donde', 'dónde') if w == 'donde' else w); continue
        if t.pos_ in ('NOUN', 'VERB', 'ADJ', 'PROPN', 'ADV') and not t.is_stop:
            lem.append(t.lemma_.lower())
        elif t.pos_ in ('NOUN', 'VERB', 'ADJ') and len(w) > 3:
            lem.append(t.lemma_.lower())
    r['lemmas'] = lem
(CACHE / 'stanzas.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1))
U = [r for r in rows if r['repeat_of'] is None]
df = collections.Counter(); forms = collections.defaultdict(collections.Counter)
for r in U:
    for l in set(r['lemmas']): df[(r['album'][0], l)] += 1
for r in U:
    doc = nlp(r['text'].replace('\n', ' . '))
for k, v in sorted(df.items(), key=lambda x: -x[1]):
    if v >= 3: print(k[0], v, k[1])
