"""Comprueba que las cifras del artículo, en español y en inglés, salen de los resultados guardados. Uso: python src/cifras.py

Cada fila: frase en español, frase en inglés y los valores que esas cifras redondean. No repite ningún análisis: lee out/, data/ y los resultados
del estudio anterior en ../mana-angeles, y busca las dos frases en content/post.
"""
import ast, csv, json, pathlib, re, sys
R = pathlib.Path(__file__).resolve().parents[1]; P = R.parents[1] / 'content/post'
J = lambda f: json.loads((R / 'out' / f'{f}.json').read_text())
A = lambda f: json.loads((R.parent / 'mana-angeles/agents' / f).read_text())
es, en = ((P / f'2026-12-29-mana-first-tell-then-ask{x}.md').read_text() for x in ('.es', ''))
O, V, W, N, B = J('ocupa'), J('vecinos'), J('vecinos2'), J('redes_post'), J('remate_verbo')['grupos']
M, M35, M59, BIO = O['Maná'], O['Maná primeras (35)'], O['Maná nuevas (59)'], O['biografías (artículo)']
q = lambda o, k, i: 100 * sum(o['quintos'][c][i] for c in (('orden', 'futuro') if k == 'adelante' else (k,)))
pts = lambda o, k: o['cambio'][k]['puntos']
S = list(csv.DictReader((R / 'data/songs.csv').open())); giro = {s['id']: float(s['z_giro']) for s in S if s['z_giro']}
puesto = lambda k, i: sorted((-float(s[k]), s['id']) for s in S if s[k]).index((-float(next(s for s in S if s['id'] == i)[k]), i)) + 1
def rho(a, b):
    r = lambda v: [sum(x < y for x in v) + (sum(x == y for x in v) - 1) / 2 for y in v]
    x, y = r(a), r(b); mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((i - mx) * (j - my) for i, j in zip(x, y)) / (sum((i - mx) ** 2 for i in x) * sum((j - my) ** 2 for j in y)) ** .5
G = [s for s in S if s['z_giro']]; con = lambda k: rho([float(s[k]) for s in G], [float(s['z_giro']) for s in G])
U = J('acople_umbral'); ac = lambda paso, m: U[paso]['sin_control']['r'][f'vad|{m}']['media']; PASOS = ('con todas las copias', 'solo copias exactas', '>= 50% de palabras', 'alguna línea en común')
E, C6, C7 = J('check_exceso')['ang'], J('confirmacion2')['H6'], J('confirmacion2')['H7']
TE = A('stats/out/network_stratified.json'); SEL = A('armonia/out/selva_metric.json')['Selva']; L = J('lluvia'); NO = J('nosotros'); X = J('redes_pruebas_94')['mrqap']['densa']
soc = [s for s in S if s['tema_1'] in 'Ss']; nos = lambda a, b: [sum(int(s['verbos_nosotros']) > 0 for s in soc if a <= int(s['anio']) <= b), sum(a <= int(s['anio']) <= b for s in soc)]
def kappa(ids):
    t = J('temas_94'); a, b = zip(*[(t[i]['c1'].upper(), t[i]['c2']) for i in ids]); po = sum(x == y for x, y in zip(a, b)) / len(a)
    pe = sum(a.count(c) * b.count(c) for c in set(a) | set(b)) / len(a) ** 2; return (po - pe) / (1 - pe)
uno = sum('|' not in e['canciones'] for e in N['palabras']['uniones'])
PARES = next(ast.literal_eval(n.value) for n in ast.parse((R / 'src/eje_giro.py').read_text()).body if isinstance(n, ast.Assign) and n.targets[0].id == 'PARES')
F = [
 ('el 27 % de los verbos del primer quinto está en pasado; en el último quinto queda el 9 %', "27% of the verbs in the first fifth of a lyric are in the past tense. By the last fifth it's 9%", [q(M, 'pasado', 0), q(M, 'pasado', -1)]),
 ('del 13 % al 28 %', 'from 13% to 28%', [q(M, 'adelante', 0), q(M, 'adelante', -1)]),
 ('bajan del 31 al 7 por ciento y las órdenes, ruegos y futuros suben del 10 al 28', 'fall from 31 to 7 percent and orders, pleas and futures rise from 10 to 28', [q(M35, 'pasado', 0), q(M35, 'pasado', -1), q(M35, 'adelante', 0), q(M35, 'adelante', -1)]),
 ('baja del 24 al 11 y las peticiones suben del 14 al 27', 'falls from 24 to 11 and the requests rise from 14 to 27', [q(M59, 'pasado', 0), q(M59, 'pasado', -1), q(M59, 'adelante', 0), q(M59, 'adelante', -1)]),
 ('(p = 0,004 y p = 0,026, corregidos)', '(p = 0.004 and p = 0.026, corrected)', [C6['p_holm'], C7['p_holm']]),
 ('pasan del 8 % al 16 % de los verbos', 'go from 8% to 16% of the verbs', [q(M, 'orden', 0), q(M, 'orden', -1)]),
 ('van del 5 % al 12 %', 'go from 5% to 12%', [q(M, 'futuro', 0), q(M, 'futuro', -1)]),
 ('ganan 4 puntos en lugar de 15', 'gain 4 points instead of 15', [M['sin_4_ultimas']['adelante']['puntos'], pts(M, 'adelante')]),
 ('no se distingue del azar (p = 0,23)', "can't be told from chance (p = 0.23)", [B['nuevas']['sin_ultimo']['adelante']['p']]),
 ('En 90 letras se puede medir ese giro, de contar a pedir: 63 lo dan, 25', 'can be measured in 90 lyrics: 63 make it, 25', [len(giro), sum(x > 0 for x in giro.values()), sum(x < 0 for x in giro.values())]),
 ('en 128 canciones de pop y balada y en 128 de rock', 'in 128 pop songs and ballads and in 128 rock songs', [O['pop']['textos'], O['rock']['textos']]),
 ('297 biografías en español, 109 cartas y 19 discursos', '297 biographies, 109 letters and 19 speeches', [BIO['textos'], O['cartas']['textos'], O['discursos']['textos']]),
 ('el pasado pierde 13 puntos, no muy lejos de los 16 que pierde en Maná', 'the past loses 13 points, not far from the 16 it loses in Maná', [-pts(BIO, 'pasado'), -pts(M, 'pasado')]),
 ('el pasado pierde 16 puntos y las órdenes, ruegos y futuros ganan 15; en las biografías de Wikipedia el pasado pierde 13 y el presente gana 11', 'the past loses 16 points and orders, pleas and futures gain 15; in Wikipedia biographies the past loses 13 and the present gains 11', [-pts(M, 'pasado'), pts(M, 'adelante'), -pts(BIO, 'pasado'), pts(BIO, 'presente')]),
 ('hay 15 puntos de diferencia', "requests gain 15 points more", [O['menos biografías (artículo)']['Maná']['adelante']['dif']]),
 ('66 palabras de 116 estrofas distintas, con corrección por las 2.145 parejas', '66 words from 116 distinct stanzas, corrected for the 2,145 possible pairs', [N['palabras']['lemas'], N['palabras']['estrofas'], N['palabras']['pares']]),
 ('En el disco de 1995 quedan 28', 'On the 1995 album 28 are left', [len(N['palabras']['uniones'])]),
 ('Veinticinco de las 28 uniones viven dentro', 'Twenty-five of the 28 links live inside', [uno == 25 and 28]),
 ('de las 28 uniones quedan seis', 'six of the 28 links are left', [TE['ang_collapsed']['fisher_sig'] == 6 and TE['ang_unique']['fisher_sig']]),
 ('(q = 0,25)', '(q = 0.25)', [TE['ang_unique']['cross_song_fisher_edges'][2]['q_strat']]),
 ('siguen juntas 23, y por puro azar seguirían 13', '23 are still together; chance alone would keep 13', [100 * N['canciones']['siguen_juntas'], 100 * N['canciones']['siguen_por_azar']]),
 ('tiene el segundo más fuerte de las 90 letras y queda en el puesto 72 de 94', 'has the second-strongest one of the 90 lyrics and ranks 72nd of 94', [puesto('z_giro', 'nin-09') == 2 and len(giro), puesto('deriva_sin_repetir', 'nin-09'), len(S)]),
 ('(correlación de 0,66)', '(a correlation of 0.66)', [con('eje_giro')]),
 ('casi no los sigue (0,19)', 'barely follows them (0.19)', [con('deriva_sin_repetir')]),
 ('se parecían 0,77, y dos pasajes distintos, 0,76', 'scored 0.77 for likeness, and two different passages 0.76', [SEL['textcopies_block_mean'], SEL['otherpairs_block_mean']]),
 ('son 0,90 y 0,79', "it's 0.90 and 0.79", [SEL['textcopies_aligned_mean'], SEL['otherpairs_aligned_mean']]),
 ('baja de 0,37 a 0,24 en los acordes y de 0,32 a 0,06 en el timbre', 'drops from 0.37 to 0.24 for the chords and from 0.32 to 0.06 for the timbre', [ac(PASOS[0], 'chroma_orden'), ac(PASOS[2], 'chroma_orden'), ac(PASOS[0], 'mert_L6_nv'), ac(PASOS[2], 'mert_L6_nv')]),
 ('va de 0,37 a 0,34, 0,24 y 0,16; con el timbre, de 0,32 a 0,24, 0,06 y −0,07', 'goes from 0.37 to 0.34, 0.24 and 0.16; with timbre, from 0.32 to 0.24, 0.06 and −0.07', [ac(p, m) for m in ('chroma_orden', 'mert_L6_nv') for p in PASOS]),
 ('están en cinco de las doce canciones de 1995, contra cuatro de doce', 'appears in five of the twelve songs from 1995, against four of twelve', [[L['estricta'][a]['la_nombran'] for a in ('1995', '1992')] == [5, 4]]),
 ('son siete y ocho', "it's seven and eight", [[L['amplia'][a]['la_nombran'] for a in ('1995', '1992')] == [7, 8]]),
 ('Nueve de las doce letras van de contar a pedir', 'Nine of the twelve lyrics go from telling to asking', [sum(giro[s['id']] > 0 for s in S if s['id'][:3] == 'ang') == 9]),
 ('entre 1990 y 1997 no hay un solo verbo en «nosotros»; de las diez que van de 2002 a 2015, seis lo tienen', 'there isn\'t one verb with "we" as its subject; of the ten from 2002 to 2015, six have one', [[nos(1990, 1997), nos(2002, 2015)] == [[0, 12], [6, 10]]]),
 ('son 0 de 9 y 5 de 12', "it's 0 of 9 and 5 of 12", NO['Maná 1990-1997 frente a 2002-2015 | segundo codificador']['a'] + NO['Maná 1990-1997 frente a 2002-2015 | segundo codificador']['b']),
 ('una de cada ocho veces', 'one time in eight', [round(1 / J('nosotros2')['banda como unidad (beta-binomial)']['prob_cero_de_9']) == 8]),
 ('Dieciséis pares de frases', 'Sixteen pairs of sentences', [len(PARES) == 16]),
 ('el pasado baja 0,48 y las peticiones suben 0,32', 'the past falls by 0.48 and the requests rise by 0.32', [-C6['est'], C7['est']]),
 ('quedan en 0,29 (p = 0,054) y 0,17 (p = 0,23); en las 94 juntas, en 0,38 (p = 0,002) y 0,23 (p = 0,04)', 'that becomes 0.29 (p = 0.054) and 0.17 (p = 0.23); in all 94, 0.38 (p = 0.002) and 0.23 (p = 0.04)', [abs(B['nuevas']['sin_ultimo'][k][c]) for k in ('pasado', 'adelante') for c in ('z', 'p')] + [len(S)] + [abs(B['todas']['sin_ultimo'][k][c]) for k in ('pasado', 'adelante') for c in ('z', 'p')]),
 ('no lo hizo con claridad (p = 0,09)', "didn't clearly do so (p = 0.09)", [V['cartas']['z']['a2']['p']]),
 ('Con las entradillas de 305 biografías', 'With the lead sections of 305 biographies', [V['biografías']['z']['eje']['n']]),
 ('pasaron del 0,9 % al 1,3 % de los verbos', 'went from 0.9% to 1.3% of the verbs', [100 * W['artículos']['perfil']['adelante'][i] for i in (0, -1)]),
 ('su giro medio es de 0,11', 'their mean turn is 0.11', [J('remate_verbo')['misma_regla_que_las_bandas']['giro']['media']]),
 ('31 vienen de solo dos autores', '31 come from just two authors', [sum(sorted(J('cartas_autor')['con_mas'].values())[-2:])]),
 ('apenas seis de las 2.145 parejas', 'just six of the 2,145 pairs', [J('alcance')['llegan_solas'] == 6 and J('alcance')['parejas']]),
 ('Entre las 301 parejas que podían cruzar canciones, 15 bajan de p = 0,05', 'Among the 301 pairs that could cross songs, 15 fall below p = 0.05', [E['unicas']['pares'], E['unicas']['obs'], .05]),
 ('se esperaban unas cinco', 'about five were expected', [round(E['unicas']['esperado_exacto']) == 5]),
 ('explica un 7 % del parecido', 'explains 7% of the similarity', [100 * X['R2']]),
 ('(κ = 0,81)', '(κ = 0.81)', [kappa([s['id'] for s in S if int(s['anio']) <= 1995])]),
 ('(κ = 0,52)', '(κ = 0.52)', [kappa([s['id'] for s in S if int(s['anio']) > 1995])]),
]
def cifras(t, coma):
    t = re.sub(r'κ|p = |q = ', '', t).replace('−', '-'); t = t.replace('.', '').replace(',', '.') if coma else re.sub(r'(\d),(\d{3})', r'\1\2', t)
    return [x for x in re.findall(r'-?\d+(?:\.\d+)?', t) if x not in ('1990', '1995', '1997', '2002', '2015')]
mal = 0
for a, b, v in F:
    ok = [a in es, b in en]
    for t, c in ((a, 1), (b, 0)):
        n = cifras(t, c); w = [x for x in v if not isinstance(x, bool)]
        ok.append(not any(x is False for x in v) and (len(n) == len(w) if w else True) and all(abs(float(x) - y) <= .51 * 10 ** -len(x.partition('.')[2]) + 1e-3 * (len(x.partition('.')[2]) == 0) * 60 for x, y in zip(n, w)))
    mal += not all(ok); print('bien' if all(ok) else 'MAL ', a[:70], '' if all(ok) else (ok, [round(x, 4) for x in v]))
sys.exit(f'{mal} cifras no cuadran' if mal else print(f'{len(F)} frases comprobadas en los dos idiomas'))
