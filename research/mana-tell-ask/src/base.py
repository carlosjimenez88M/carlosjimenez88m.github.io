"""Estrofas y palabras de 1990, 1992 y 1995 -> private/base/{stanzas.json, tidy_lemmas.csv}, que leen redes_post.R, check_exceso.py, alcance.py y los scripts del audio.
Uso: .venv-ud/bin/python src/base.py      después de collect_ids.py

Las estrofas y los lemas los sacan prep_text.py y lemmatize.py, del estudio anterior, que trabajan en .research-cache/mana-angeles/. No pisa lo que ya haya ahí.
La tabla lleva una fila por palabra de cada estrofa distinta. Entrada y salida privadas.
"""
import csv, json, pathlib, shutil, subprocess, sys

R = pathlib.Path(__file__).resolve().parents[1]
P, A, K = R / 'private/base', R.parent / 'mana-angeles', R.parents[1] / '.research-cache/mana-angeles'
TAG = {'Cuando los ángeles lloran': 'ang', '¿Dónde jugarán los niños?': 'nin', 'Falta amor': 'fal'}

K.mkdir(parents=True, exist_ok=True)
if not (K / 'stanzas.json').exists() or 'lemmas' not in json.loads((K / 'stanzas.json').read_text())[0]:
    if not (K / 'lyrics.json').exists(): shutil.copy(P / 'lyrics.json', K)
    for f in ('prep_text.py', 'lemmatize.py'): subprocess.run([sys.executable, str(A / f)], check=True, stdout=subprocess.DEVNULL)
E = json.loads((K / 'stanzas.json').read_text())
if not (K / 'tidy_lemmas.csv').exists():
    with open(K / 'tidy_lemmas.csv', 'w', newline='') as h:
        w = csv.writer(h, lineterminator='\n'); w.writerow('album,tag,n,title,stanza,unit,start,lemma'.split(','))
        for r in E:
            if r['repeat_of'] is None:
                g = TAG[r['album']]; w.writerows([r['album'], g, r['n'], r['title'], r['stanza'], f"{g}-{r['n']:02d}-{r['stanza']:02d}", r['start'], l] for l in r['lemmas'])
for f in ('stanzas.json', 'tidy_lemmas.csv'): shutil.copy(K / f, P)
print(len(E), 'estrofas,', sum(r['repeat_of'] is None for r in E), 'distintas')
