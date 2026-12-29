"""De qué hablan las biografías al final: secciones de Wikipedia que caen en el último quinto del texto medido. Uso: secciones.py <salida.json>
Guarda solo recuentos y títulos de sección. Se hizo al revisar el texto, para comprobar una frase."""
import collections, json, re, sys
sys.path.insert(0, 'src')
import vecinos as V, vecinos2 as W

H = re.compile(r'^(=+)\s*(.+?)\s*=+\s*$', re.M)
LEG = re.compile('legado|recono|homenaj|influ|impacto|memoria|cultura|historiog|valorac|posteridad|fama|imagen|distinc|honor', re.I)
VIDA = re.compile('personal|privada|familia|descend|matrim|muerte|fallec|últimos', re.I)
T = [x['title'] for x in json.load(open('private/art/lyrics.json')).values()]
n = leg = vida = 0; top = collections.Counter()
for t in T:
    x = V.api('es.wikipedia.org', action='query', prop='extracts', explaintext=1, titles=t)['query']['pages'][0].get('extract', '')
    m = W.FIN.search(x); y = x[:m.start()] if m else x
    h = [(a.start(), a.group(2)) for a in H.finditer(y)]
    s = [b for (a, b), z in zip(h, h[1:] + [(len(y), '')]) if z[0] > len(y) * .8]
    n += 1; leg += any(LEG.search(b) for b in s); vida += any(VIDA.search(b) for b in s); top.update({b.lower() for b in s})
R = dict(artículos=n, con_legado_o_reconocimiento=leg, con_vida_personal_o_muerte=vida, títulos_más_repetidos=top.most_common(20))
json.dump(R, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1); print(R)
