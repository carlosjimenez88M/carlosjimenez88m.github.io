"""¿Hablan el bosque y el amor perdido el idioma de la lluvia y el llanto? Canciones de cada disco que lo nombran. Uso: lluvia.py <salida.json>

estricta: formas de lluvia, llover, llanto, llorar y lágrima.
amplia:   además mares, ríos, inundaciones y ahogos. Se ajustó después de leer las letras, así que solo sirve para ver si el resultado depende de la lista."""
import json, re, sys
sys.path.insert(0, 'src')
import tags, contraste as Q, corpus as C

LISTAS = {'estricta': r'lluvi|llov|lluev|llant|llor|lagrim',
          'amplia': r'lluvi|llov|lluev|llant|llor|lagrim|\bmar(es)?\b|\brios?\b|inund|ahog|diluvi|tormenta'}
S, _ = Q.carga('base', 'ext')
R = {}
for nombre, patron in LISTAS.items():
    for s, x in S.items():
        d = R.setdefault(nombre, {}).setdefault(C.YEAR[s[:3]], dict(canciones=0, la_nombran=0, cuales=[]))
        d['canciones'] += 1
        if any(re.search(patron, C.strip(l['text'])) for l in x['lines']):
            d['la_nombran'] += 1
            d['cuales'].append(s)
    print(nombre, {a: f"{d['la_nombran']} de {d['canciones']}" for a, d in sorted(R[nombre].items())}, R[nombre][1995]['cuales'])
json.dump(R, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
