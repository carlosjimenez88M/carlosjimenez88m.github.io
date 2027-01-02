"""Comprueba que las cifras del artículo, en español y en inglés, salen de los resultados guardados. Uso: python src/cifras.py

Cada fila: frase en español, frase en inglés y los valores que esas cifras redondean. No repite ningún análisis: lee out/, data/ y los resultados
del estudio anterior en ../mana-angeles, y busca las dos frases en content/post.
"""
import ast, csv, json, pathlib, re, sys
R = pathlib.Path(__file__).resolve().parents[1]; P = R.parents[1] / 'content/post'
J = lambda f: json.loads((R / 'out' / f'{f}.json').read_text())
A = lambda f: json.loads((R.parent / 'mana-angeles/agents' / f).read_text())
es, en = ((P / f'2026-12-29-mana-first-tell-then-ask{x}.md').read_text().replace('\u202f%', ' %') for x in ('.es', ''))
O, V, W, N, B = J('ocupa'), J('vecinos'), J('vecinos2'), J('redes_post'), J('remate_verbo')['grupos']
M, M35, M59, BIO = O['Maná'], O['Maná primeras (35)'], O['Maná nuevas (59)'], O['biografías (artículo)']
q = lambda o, k, i: 100 * sum(o['quintos'][c][i] for c in (('orden', 'futuro') if k == 'adelante' else (k,)))
pts = lambda o, k: o['cambio'][k]['puntos']; sin4 = lambda o, k: o['sin_4_ultimas'][k]['puntos']
K, NL, OF = J('comprobaciones'), J('nota_largo'), J('ordenes')
S = list(csv.DictReader((R / 'data/songs.csv').open())); giro = {s['id']: float(s['z_giro']) for s in S if s['z_giro']}
puesto = lambda k, i: sorted((-float(s[k]), s['id']) for s in S if s[k]).index((-float(next(s for s in S if s['id'] == i)[k]), i)) + 1
def rho(a, b):
    r = lambda v: [sum(x < y for x in v) + (sum(x == y for x in v) - 1) / 2 for y in v]
    x, y = r(a), r(b); mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((i - mx) * (j - my) for i, j in zip(x, y)) / (sum((i - mx) ** 2 for i in x) * sum((j - my) ** 2 for j in y)) ** .5
G = [s for s in S if s['z_giro']]; con = lambda k: rho([float(s[k]) for s in G], [float(s['z_giro']) for s in G])
U = J('acople_umbral'); ac = lambda paso, m: U[paso]['sin_control']['r'][f'vad|{m}']['media']; PASOS = ('con todas las copias', 'solo copias exactas', '>= 50% de palabras', 'alguna línea en común')
E, C6, C7 = J('check_exceso')['ang'], J('confirmacion2')['H6'], J('confirmacion2')['H7']
TE = A('stats/out/network_stratified.json'); SEL = A('armonia/out/selva_metric.json')['Selva']; L = J('lluvia'); NO = J('nosotros'); X = J('redes_pruebas_94')['mrqap']
soc = [s for s in S if s['tema_1'] in 'Ss']; nos = lambda a, b: [sum(int(s['verbos_nosotros']) > 0 for s in soc if a <= int(s['anio']) <= b), sum(a <= int(s['anio']) <= b for s in soc)]
def kappa(ids):
    t = J('temas_94'); a, b = zip(*[(t[i]['c1'].upper(), t[i]['c2']) for i in ids]); po = sum(x == y for x, y in zip(a, b)) / len(a)
    pe = sum(a.count(c) * b.count(c) for c in set(a) | set(b)) / len(a) ** 2; return (po - pe) / (1 - pe)
uno = sum('|' not in e['canciones'] for e in N['palabras']['uniones'])
PARES = next(ast.literal_eval(n.value) for n in ast.parse((R / 'src/eje_giro.py').read_text()).body if isinstance(n, ast.Assign) and n.targets[0].id == 'PARES')
RV, CO = J('revision'), J('acople_control')['parecidas|sin control']['r']
QR = lambda e, k, i: RV['forma'][e]['quintos'][k][i]; PR, FO, RC, FA = RV['principio']['1990-2015'], RV['forma']['1990-2015'], RV['recuentos']['1990-2015'], RV['familias']
FUT = RV['ultimo_tercio']['c1 | 1990-1997']['futuros_y_ordenes']; AU = RV['auditoria']
OC = list(csv.DictReader((R / 'data/open_close.csv').open())); LA, LB = ({r['song']: r for r in OC if r['reader'] == x} for x in 'AB')
igual = lambda c: sum(LA[i][c] == LB[i][c] for i in LA); de = lambda L, c, a: sum(r[c] == a for r in L.values())
PI = [i for i in LA if LA[i]['close_act'] == LB[i]['close_act'] == 'asks']; abre = lambda a: sum(LA[i]['open_act'] == LB[i]['open_act'] == a for i in PI)
def kap(c):
    a, b = [LA[i][c] for i in LA], [LB[i][c] for i in LA]; pe = sum(a.count(k) * b.count(k) for k in set(a)) / len(a) ** 2; return (igual(c) / len(a) - pe) / (1 - pe)
def cambia(L): return [sum((r['open_act'] == 'asks') == x and (r['close_act'] == 'asks') != x for r in L.values()) for x in (False, True)]
F = [
 ('Coincidieron en 86 de los 94 comienzos y en 83 de los finales', 'They agreed on 86 of the 94 openings and 83 of the endings', [igual('open_act'), len(LA), igual('close_act')]),
 ('Pedir pasa de 10 y 11 a 30 y 31; contar baja de 17 y 19 a 7; constatar baja de 54 y 52 a 38 y 36', 'Asking goes from 10 and 11 to 30 and 31; telling falls from 17 and 19 to 7; stating falls from 54 and 52 to 38 and 36', [de(L, c, 'asks') for c in ('open_act', 'close_act') for L in (LA, LB)] + [de(LA, 'open_act', 'tells'), de(LB, 'open_act', 'tells'), de(LA, 'close_act', 'tells')] + [de(L, c, 'states') for c in ('open_act', 'close_act') for L in (LA, LB)]),
 ('23 canciones que no abrían pidiendo terminan haciéndolo, y solo tres', "23 songs that didn't open by asking end up doing it, and only three", [cambia(LA) == cambia(LB) == [23, 3] and 23]),
 ('De las 28 letras que los dos lectores ven cerrar con una petición, doce abren constatando cómo está la voz, siete ya abrían pidiendo y solo cinco', 'Of the 28 lyrics both readers see closing with a request, twelve open by stating how the voice is, seven were already asking, and only five', [[abre(a) for a in ('states', 'asks', 'tells')] == [12, 7, 5] and len(PI)]),
 ('De las 28 letras que cierran pidiendo en las dos lecturas, 19', 'Of the 28 lyrics that close by asking in both readings, 19', [len(PI), sum(LA[i]['close_to'] == LB[i]['close_to'] == 'partner' for i in PI)]),
 ('En 33 letras las dos lecturas', 'In 33 lyrics both readings', [sum(LA[i]['close_act'] == LB[i]['close_act'] == 'states' for i in LA)]),
 ('κ = 0,86 al abrir y 0,84 al cerrar; en a quién le habla, de 0,59 y 0,77', 'κ = 0.86 at the opening and 0.84 at the close; on whom it speaks to, 0.59 and 0.77', [kap(c) for c in ('open_act', 'close_act', 'open_to', 'close_to')]),
 ('el primer verso con verbo lo lleva en pasado solo en 34 de las 94, y en 42 de las 88', 'the first line with a verb puts it in the past in only 34 of the 94, and in 42 of the 88', [PR['primer_verbo_en_pasado'], PR['canciones'], FO['canciones_que']['pasado']['igual'], FO['n']]),
 ('baja del 29 al 12 y las peticiones suben del 14 al 34', 'falls from 29 to 12 and the requests rise from 14 to 34', [QR('1997-2006', k, i) for k in ('pasado', 'adelante') for i in (0, -1)]),
 ('baja del 16 al 8 y las peticiones pasan del 15 al 17', 'falls from 16 to 8 and the requests go from 15 to 17', [QR('2011-2015', k, i) for k in ('pasado', 'adelante') for i in (0, -1)]),
 ('(p = 0,044); en la baja del pasado, la diferencia puede ser azar (p = 0,59)', '(p = 0.044); in the fall of the past, the difference could be chance (p = 0.59)', [RV['corte_2006'][k]['p_corregido'] for k in ('adelante', 'pasado')]),
 ('empiezan en el 15 % y terminan en el 17 %, y con 23 canciones la baja del pasado, del 16 % al 8 %', 'start at 15% and end at 17%, and with 23 songs the fall of the past, from 16% to 8%', [QR('2011-2015', 'adelante', 0), QR('2011-2015', 'adelante', -1), RV['forma']['2011-2015']['canciones'], QR('2011-2015', 'pasado', 0), QR('2011-2015', 'pasado', -1)]),
 ('Más de la mitad de los verbos está en presente de principio a fin', 'More than half of the verbs are in the present from start to finish', [min(FO['quintos']['presente']) > 50]),
 ('De las otras 90, 63 van de contar a pedir, cuando por azar serían unas 44; 25 van al revés', 'Of the other 90, 63 go from telling to asking, when chance would give about 44; 25 go the opposite way', [RC['medibles'], RC['van_a_pedir'], RC['por_azar'], RC['al_reves']]),
 ('contra unas 17 por azar', 'against about 17 by chance', [RC['dos_mitades_por_azar']]),
 ('En 128 canciones de pop y balada también baja', 'In 128 pop songs and ballads it falls too', [O['pop']['textos']]),
 ('En 128 de rock en español', 'In 128 rock songs in Spanish', [O['rock']['textos']]),
 ('son el 13 % al principio y el 28 % al final', "they're 13% at the beginning and 28% at the end", [q(M, 'adelante', 0), q(M, 'adelante', -1)]),
 ('las biografías sobre su 1 % (p = 0,35)', 'the biographies show on their 1% (p = 0.35)', [100 * W['artículos']['perfil']['adelante'][0], RV['momios']['adelante']['Maná 1990-2015']['p_frente_a_biografías']]),
 ('es el más alto de 32 combinaciones probadas, y con otros recortes del audio queda en 0,03 o en −0,01', "it's the highest of 32 combinations tried, and with other crops of the audio it comes to 0.03 or −0.01", [32, *sorted((v['media'] for k, v in CO.items() if k.endswith('|chroma_orden') and not k.startswith('vad')), reverse=True)][:3] if max(CO, key=lambda k: CO[k]['media']) == 'vad|chroma_orden' and len(CO) == 32 else [False]),
 ('traen 16 futuros y 7 órdenes, y las de amor, 6 futuros y 32 órdenes', 'have 16 futures and 7 orders, and the love songs 6 futures and 32 orders', FUT['social'] + FUT['amor']),
 ('De 2002 en adelante esa diferencia desaparece', 'From 2002 on that difference disappears', [2002, RV['ultimo_tercio']['c1 | 2002-2015']['futuro_entre_lo_que_se_pide']['p'] > .5][1:]),
 ('los p a una cola son 0,004 y 0,026; a dos colas, 0,008 y 0,053, y con las 16 predicciones del estudio, 0,029 y 0,21', "the one-sided p-values are 0.004 and 0.026; two-sided they're 0.008 and 0.053, and with the study's 16 predictions, 0.029 and 0.21", [FA['6 pruebas, una cola'][h]['holm'] for h in ('H6', 'H7')] + [FA['6 pruebas, dos colas'][h]['holm'] for h in ('H6', 'H7')] + [16] + [FA['16 pruebas, dos colas'][h]['holm'] for h in ('H6', 'H7')]),
 ('el puntaje sería de −0,35', "they'd bring the score to −0.35", [RV['sin_medir']['1997-2015']['pasado']['con_ceros']]),
 ('es de 0,33, 0,75, 1,05, 0,37, 0,80, 1,05, −0,03 y 0,19', 'is 0.33, 0.75, 1.05, 0.37, 0.80, 1.05, −0.03 and 0.19', [v['giro'] for v in RV['discos']['media'].values()]),
 ('p = 0,06 en el pasado, que es el mínimo posible con cinco, y p = 0,19 en las peticiones', 'p = 0.06 for the past, the lowest possible with five, and p = 0.19 for the requests', [RV['discos']['p_cambio_de_signo']['cinco de prueba'][k] for k in ('pasado', 'adelante')]),
 ('releyó a ciegas 915, los del primer quinto y los del último, y cambió de clase el 2,5 %', 'reread 915 of them blind, those in the first and last fifths, and changed the class of 2.5%', [AU['verbos'], AU['clase_cambiada']]),
 ('el pasado pierde 15,7 puntos y las peticiones ganan 16,5', 'the past loses 15.7 points and the requests gain 16.5', [-AU['cambio']['1990-2015 | releído']['pasado']['puntos'], AU['cambio']['1990-2015 | releído']['adelante']['puntos']]),
 ('que el pasado bajara en el rock (p = 0,34)', 'that the past would fall in rock failed too (p = 0.34)', [V['rock']['z']['pasado']['p']]),
 ('el 27 % de los verbos del primer quinto está en pasado; en el último quinto queda el 9 %', "27% of the verbs in the first fifth of a lyric are in the past tense. By the last fifth it's 9%", [q(M, 'pasado', 0), q(M, 'pasado', -1)]),
 ('del 13 % al 28 %', 'from 13% to 28%', [q(M, 'adelante', 0), q(M, 'adelante', -1)]),
 ('bajan del 31 al 7 por ciento y las órdenes, ruegos y futuros suben del 10 al 28', 'fall from 31 to 7 percent and orders, pleas and futures rise from 10 to 28', [q(M35, 'pasado', 0), q(M35, 'pasado', -1), q(M35, 'adelante', 0), q(M35, 'adelante', -1)]),
 ('pasan del 8 % al 16 % de los verbos', 'go from 8% to 16% of the verbs', [q(M, 'orden', 0), q(M, 'orden', -1)]),
 ('van del 5 % al 12 %', 'go from 5% to 12%', [q(M, 'futuro', 0), q(M, 'futuro', -1)]),
 ('ganan 4 puntos en lugar de 15; el pasado, que empieza a retirarse antes, todavía pierde 10 de sus 16', 'gain 4 points instead of 15; the past, which starts to withdraw earlier, still loses 10 of its 16', [sin4(M, 'adelante'), pts(M, 'adelante'), -sin4(M, 'pasado'), -pts(M, 'pasado')]),
 ('las peticiones suben 2 puntos, el pasado baja 3', 'the requests rise 2 points, the past falls 3', [sin4(M59, 'adelante'), -sin4(M59, 'pasado')]),
 ('y las dos cosas pueden ser azar', 'and both changes could be chance', [all(M59['sin_4_ultimas'][k]['ic95'][0] < 0 < M59['sin_4_ultimas'][k]['ic95'][1] for k in ('pasado', 'adelante'))]),
 ('En cuatro letras el giro no se puede medir: en tres', "In four lyrics the turn can't be measured: in three", [sorted((x['pasado'], x['adelante']) for x in K['no_medibles'].values()) == [(0, 0)] * 3 + [(1, 0)]]),
 ('En 30 de esas 63 se ven las dos mitades', 'In 30 of those 63 you can see both halves', [K['mitades']['con_las_dos'], K['mitades']['hacia_pedir']]),
 ('297 biografías en español, 109 cartas y 19 discursos', '297 biographies, 109 letters and 19 speeches', [BIO['textos'], O['cartas']['textos'], O['discursos']['textos']]),
 ('más de la mitad de los artículos trae secciones sobre el legado, los honores o la imagen pública', 'more than half of the articles have sections on legacy, honors or public image', [J('secciones')['con_legado_o_reconocimiento'] > J('secciones')['artículos'] / 2]),
 ('el pasado pierde 13 puntos, no muy lejos de los 16 que pierde en Maná', 'the past loses 13 points, not far from the 16 it loses in Maná', [-pts(BIO, 'pasado'), -pts(M, 'pasado')]),
 ('el pasado pierde 16 puntos y las órdenes, ruegos y futuros ganan 15; en las biografías de Wikipedia el pasado pierde 13 y el presente gana 11', 'the past loses 16 points and orders, pleas and futures gain 15; in Wikipedia biographies the past loses 13 and the present gains 11', [-pts(M, 'pasado'), pts(M, 'adelante'), -pts(BIO, 'pasado'), pts(BIO, 'presente')]),
 ('hay 15 puntos de diferencia', "requests gain 15 points more", [O['menos biografías (artículo)']['Maná']['adelante']['dif']]),
 ('66 palabras de 116 estrofas distintas; la prueba descuenta que se compararon 2.145 parejas', '66 words from 116 distinct stanzas; the test corrects for the 2,145 pairs compared', [N['palabras']['lemas'], N['palabras']['estrofas'], N['palabras']['pares']]),
 ('En el disco de 1995 quedan 28', 'On the 1995 album 28 do', [len(N['palabras']['uniones'])]),
 ('Veinticinco de las 28 uniones viven dentro', 'Twenty-five of the 28 links live inside', [uno == 25 and 28]),
 ('de las 28 uniones quedan seis', 'six of the 28 links are left', [TE['ang_collapsed']['fisher_sig'] == 6 and TE['ang_unique']['fisher_sig']]),
 ('queda en q = 0,25', 'end up at q = 0.25', [TE['ang_unique']['cross_song_fisher_edges'][2]['q_strat']]),
 ('esa pareja sube a q = 1', 'that pair goes up to q = 1', [TE['ang_collapsed']['top_strat'][0]['q_strat']]),
 ('siguen juntas, en promedio, 23; por azar serían 13', 'an average of 23 are still together; by chance it would be 13', [100 * N['canciones']['siguen_juntas'], 100 * N['canciones']['siguen_por_azar']]),
 ('tiene el segundo giro más fuerte de las 90 letras y, por distancia, queda en el puesto 72 de 94', 'has the second-strongest turn of the 90 lyrics and, by distance, ranks 72nd of 94', [puesto('z_giro', 'nin-09') == 2 and len(giro), puesto('deriva_sin_repetir', 'nin-09'), len(S)]),
 ('(correlación de 0,66)', '(a correlation of 0.66)', [con('eje_giro')]),
 ('casi no los sigue (0,19)', 'barely follows them (0.19)', [con('deriva_sin_repetir')]),
 ('les dice que sí con una fuerza parecida', 'about as strongly as it does to the songs', [NL['eje']['canciones - biografías']['p'] > .5 and abs(NL['eje']['canciones - biografías']['dif']) < .1]),
 ('sacaban 0,77 de parecido sobre 1, y el resto de los pasajes, 0,76', 'scored 0.77 out of 1 for similarity, and the rest of the passages 0.76', [SEL['textcopies_block_mean'], 1, SEL['otherpairs_block_mean']]),
 ('son 0,90 y 0,79', "it's 0.90 and 0.79", [SEL['textcopies_aligned_mean'], SEL['otherpairs_aligned_mean']]),
 ('la correlación baja de 0,37 a 0,24 en los acordes y de 0,32 a 0,06 en el timbre', 'the correlation drops from 0.37 to 0.24 for the chords and from 0.32 to 0.06 for the timbre', [ac(PASOS[0], 'chroma_orden'), ac(PASOS[2], 'chroma_orden'), ac(PASOS[0], 'mert_L6_nv'), ac(PASOS[2], 'mert_L6_nv')]),
 ('va de 0,37 a 0,34, 0,24 y 0,16; con el timbre, de 0,32 a 0,24, 0,06 y −0,07', 'goes from 0.37 to 0.34, 0.24 and 0.16; with timbre, from 0.32 to 0.24, 0.06 and −0.07', [ac(p, m) for m in ('chroma_orden', 'mert_L6_nv') for p in PASOS]),
 ('están en cinco de las doce canciones de 1995, contra cuatro de doce', 'appears in five of the twelve songs from 1995, compared with four of twelve', [[L['estricta'][a]['la_nombran'] for a in ('1995', '1992')] == [5, 4]]),
 ('son siete contra ocho', "it's seven against eight", [[L['amplia'][a]['la_nombran'] for a in ('1995', '1992')] == [7, 8]]),
 ('En nueve de las doce letras el giro va de contar a pedir; en seis se ven las dos mitades', 'In nine of the twelve lyrics the turn goes from telling to asking; in six you can see both halves', [K['mitades']['de_1995'] == dict(hacia_pedir=9, con_las_dos=6)]),
 ('en promedio algo más que las de amor, aunque esa diferencia puede ser azar', 'on average a little more than its love songs, though that difference could be chance', [K['giro_por_tema']['dif'] > 0 and K['giro_por_tema']['p'] > .05]),
 ('entre 1990 y 1997 no hay un solo verbo en «nosotros»; de las diez que van de 2002 a 2015, seis lo tienen', 'there isn\'t one verb with "we" as its subject; of the ten from 2002 to 2015, six have one', [[nos(1990, 1997), nos(2002, 2015)] == [[0, 12], [6, 10]]]),
 ('son 0 de 9 y 5 de 12', "it's 0 of 9 and 5 of 12", NO['Maná 1990-1997 frente a 2002-2015 | segundo codificador']['a'] + NO['Maná 1990-1997 frente a 2002-2015 | segundo codificador']['b']),
 ('una de cada diez veces', 'one time in ten', [round(1 / J('nosotros2')['banda como unidad (beta-binomial)']['prob_cero_de_12']) == 10]),
 ('tomó siempre por presente el ruego de «Prende la luz»', 'took the plea in "Prende la luz" for a plain present every time', [K['prende_la_luz'] == dict(versos_distintos=4, como_orden=0, como_presente=4)]),
 ('Dieciséis pares de frases', 'Sixteen pairs of sentences', [len(PARES) == 16]),
 ('43 permiten medir el pasado, con un puntaje medio de −0,48, y 54 las peticiones, con 0,32', '43 can be used to measure the past, with a mean score of −0.48, and 54 to measure the requests, with 0.32', [B['nuevas']['celdas']['sinrep|win4']['pasado']['n'], C6['est'], B['nuevas']['celdas']['sinrep|win4']['adelante']['n'], C7['est']]),
 ('quedan en −0,29 (p = 0,054) y 0,17 (p = 0,23), y el giro completo, en 0,29 (p = 0,03)', 'become −0.29 (p = 0.054) and 0.17 (p = 0.23), and the full turn 0.29 (p = 0.03)', [B['nuevas']['sin_ultimo'][k][c] for k in ('pasado', 'adelante', 'giro') for c in ('z', 'p')]),
 ('son −0,38 (p = 0,002) y 0,23 (p = 0,04)', "they're −0.38 (p = 0.002) and 0.23 (p = 0.04)", [B['todas']['sin_ultimo'][k][c] for k in ('pasado', 'adelante') for c in ('z', 'p')]),
 ('la subida de las órdenes es clara (p = 0,006) y la de los futuros, menos (p = 0,055); en las 59 nuevas no es clara ninguna (p = 0,14 y p = 0,54)', 'the rise in orders is clear (p = 0.006) and the rise in futures less so (p = 0.055); in the 59 new ones neither is clear (p = 0.14 and p = 0.54)', [OF['Maná']['pendiente']['orden']['p'], OF['Maná']['pendiente']['futuro']['p'], 59, OF['Maná nuevas']['pendiente']['orden']['p'], OF['Maná nuevas']['pendiente']['futuro']['p']]),
 ('cambia palabras en 29 letras', 'changes words in 29 lyrics', [K['otra_transcripcion']['cambian_las_palabras']]),
 ('En quince canciones de los ochenta, el pasado solo se puede medir en siete, y también baja (p = 0,03, a una cola); las peticiones, en ocho, y no suben con claridad (p = 0,37)', "In fifteen songs from the eighties, the past can be measured in only seven, where it also falls (p = 0.03, one-sided), and the requests in eight, where they don't clearly rise (p = 0.37)", [[J('tempranas')['canciones'], J('tempranas')['H6']['n'], J('tempranas')['H7']['n']] == [15, 7, 8], J('tempranas')['H6']['p'], J('tempranas')['H7']['p']]),
 ('de los que 297 llegan a las 20 frases', '297 of which reach the 20 sentences', [W['artículos']['z']['eje']['n'], 20]),
 ('da −0,01 en Maná (p = 0,91), 0,17 en el pop (p = 0,06) y −0,32 en el rock', 'comes to −0.01 in Maná (p = 0.91), 0.17 in pop (p = 0.06) and −0.32 in rock', [J('peticion')['mana']['parcial'][0], J('peticion')['mana']['parcial'][1], *J('peticion')['pop']['parcial'], J('peticion')['rock']['parcial'][0]]),
 ('no lo hizo con claridad (p = 0,09)', "didn't clearly do so (p = 0.09)", [V['cartas']['z']['a2']['p']]),
 ('Con los párrafos iniciales de 305 biografías', 'With the lead sections of 305 biographies', [V['biografías']['z']['eje']['n']]),
 ('pasaron del 0,9 % al 1,3 % de los verbos', 'went from 0.9% to 1.3% of the verbs', [100 * W['artículos']['perfil']['adelante'][i] for i in (0, -1)]),
 ('su giro medio es de 0,11', 'their mean turn is 0.11', [J('remate_verbo')['misma_regla_que_las_bandas']['giro']['media']]),
 ('31 vienen de solo dos autores', '31 come from just two authors', [sum(sorted(J('cartas_autor')['con_mas'].values())[-2:])]),
 ('La mayoría de las cartas son del siglo XIX', 'Most of the letters are from the 19th century', [K['cartas']['con_fecha_18xx_en_el_titulo'] > K['cartas']['total'] / 2]),
 ('0,58 las biografías y 0,56 las canciones', '0.58 for the biographies and 0.56 for the songs', [NL['giro']['puntaje, biografías en 7 bloques']['media'], NL['giro']['puntaje, canciones']['media']]),
 ('apenas seis de las 2.145 parejas', 'just six of the 2,145 pairs', [J('alcance')['llegan_solas'] == 6 and J('alcance')['parejas']]),
 ('Entre las 301 parejas que podían cruzar canciones, 15 bajan de p = 0,05', 'Among the 301 pairs that could cross songs, 15 fall below p = 0.05', [E['unicas']['pares'], E['unicas']['obs'], .05]),
 ('se esperaban unas cinco', 'about five were expected', [round(E['unicas']['esperado_exacto']) == 5]),
 ('La mitad del exceso viene de variantes', 'Half of the excess comes from variants', [abs((E['sin_variantes']['obs'] - E['sin_variantes']['esperado_exacto']) / (E['unicas']['obs'] - E['unicas']['esperado_exacto']) - .5) < .05]),
 ('al juntarlas son 10', "merge them and it's 10", [E['sin_variantes']['obs']]),
 ('compartir tema pesa más que compartir disco', 'sharing a theme weighs more than sharing an album', [X['tfidf']['tema']['beta'] > X['tfidf']['disco']['beta'] > X['tfidf']['persona']['beta'] and min(X['densa'][k]['beta'] for k in ('tema', 'persona')) > X['densa']['disco']['beta']]),
 ('explican el 3 % del parecido en el primer caso y el 7 % en el segundo', 'explain 3% of the similarity in the first case and 7% in the second', [100 * X['tfidf']['R2'], 100 * X['densa']['R2']]),
 ('son 15 pares de estrofas con la letra igual o casi igual, contra 156 pares', 'are 15 pairs of stanzas with equal or nearly equal lyrics, against the 156', [SEL['n_copy_pairs'], SEL['n_pairs'] - SEL['n_copy_pairs']]),
 ('es de 0,39 (p = 0,01), y con los promedios, de −0,31; sin contar las copias son 0,30, que por sí sola no es clara (p = 0,10), y −0,42', "is 0.39 (p = 0.01), and with the averages it's −0.31; leaving the copies out, they're 0.30, which isn't clear on its own (p = 0.10), and −0.42", [SEL[k] for k in ('rho_text_vs_aligned', 'p_aligned_circshift_two_sided', 'rho_text_vs_block', 'rho_aligned_norep', 'p_aligned_norep', 'rho_block_norep')]),
 ('es de 0,76 en las canciones sociales y de 0,53 en las de amor (p = 0,34)', 'is 0.76 in the social songs and 0.53 in the love songs (p = 0.34)', [K['giro_por_tema'][k] for k in ('social', 'amor', 'p')]),
 ('(κ = 0,81)', '(κ = 0.81)', [kappa([s['id'] for s in S if int(s['anio']) <= 1995])]),
 ('(κ = 0,52)', '(κ = 0.52)', [kappa([s['id'] for s in S if int(s['anio']) > 1995])]),
]
def cifras(t, coma):
    t = re.sub(r'κ|p = |q = ', '', t).replace('−', '-'); t = t.replace('.', '').replace(',', '.') if coma else re.sub(r'(\d),(\d{3})', r'\1\2', t)
    return [x for x in re.findall(r'-?\d+(?:\.\d+)?', t) if x not in ('1990', '1995', '1997', '2002', '2006', '2011', '2015')]
mal = 0
for a, b, v in F:
    ok = [a in es, b in en]
    for t, c in ((a, 1), (b, 0)):
        n = cifras(t, c); w = [x for x in v if not isinstance(x, bool)]
        ok.append(not any(x is False for x in v) and (len(n) == len(w) if w else True) and all(abs(float(x) - y) <= .51 * 10 ** -len(x.partition('.')[2]) + 1e-3 * (len(x.partition('.')[2]) == 0) * 60 for x, y in zip(n, w)))
    mal += not all(ok); print('bien' if all(ok) else 'MAL ', a[:70], '' if all(ok) else (ok, [round(x, 4) for x in v]))
sys.exit(f'{mal} cifras no cuadran' if mal else print(f'{len(F)} frases comprobadas en los dos idiomas'))
