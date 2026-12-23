"""Pre-specified image families (chosen from close reading of Ángeles, so Ángeles counts are
descriptive, not a test; the controls are the only out-of-sample part). Exact-ish token regexes.
Reports song spread on unique stanzas. Numbers only."""
import json, re
from pathlib import Path
HERE = Path(__file__).resolve().parent; CACHE = HERE.parents[3] / '.research-cache/mana-angeles'
st = json.load(open(CACHE / 'stanzas.json'))
FAM = {'agua_llanto': r'(llov\w*|lluev\w*|lluvia\w*|llor\w*|llanto|inund\w*|ahog\w*|mojad\w*|ríos?|mar|mares|lágrimas?|nublad\w*)',
       'encierro_entrada': r'(rincón|rincones|entrar|cajón|cadenas?|encaden\w*|atad[oa]s?|casa|nido|hogar|hormiguero|alberca|máscara|antifaz|cárcel|jaula|encerr\w*|puertas?)',
       'cielo_astro': r'(ángel(es)?|cielos?|estrellas?|sol|luz|luna)'}
out = {}
for a in ['Cuando los ángeles lloran', '¿Dónde jugarán los niños?', 'Falta amor']:
    rows = [r for r in st if r['album'] == a and r['repeat_of'] is None]; out[a] = {}
    for f, rx in FAM.items():
        R = re.compile('^' + rx + '$')
        hit = sorted({r['n'] for r in rows if any(R.match(t) for t in r['tokens'])})
        stz = sum(any(R.match(t) for t in r['tokens']) for r in rows)
        out[a][f] = {'songs': hit, 'n_songs': len(hit), 'n_tracks': len({r['n'] for r in rows}),
                     'share_unique_stanzas': round(stz / len(rows), 3)}
    print(a, out[a])
json.dump(out, open(HERE / 'out/image_families.json', 'w'), ensure_ascii=False, indent=1)
