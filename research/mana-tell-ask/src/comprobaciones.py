"""Recuentos sueltos que cita el artículo y que ningún otro resultado guarda. Uso: comprobaciones.py <songs.csv> <salida.json>
Guarda solo números y títulos: cuántas letras cambian con la otra transcripción, cuántas muestran las dos mitades del giro, cuáles no se pueden medir,
el giro por tema, cuántas cartas llevan una fecha del siglo XIX en el título y qué clase recibió cada «Prende la luz». Se hizo al revisar el texto."""
import json, re, sys, unicodedata
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import contraste as Q, corpus as C, tiempos as T

J = lambda f: json.load(open(f))
llano = lambda s: re.findall(r'\w+', unicodedata.normalize('NFD', s.lower()).encode('ascii', 'ignore').decode())
A, B, S = J('private/m94/lyrics.json'), J('private/alt/lyrics.json'), pd.read_csv(sys.argv[1])
R = dict(otra_transcripcion=dict(letras=len(A), cambian_las_palabras=sum(llano(A[k]['plain']) != llano(B[k]['plain']) for k in A)))
G = S[S.z_giro.notna()]; dos = (G.z_pasado < 0) & (G.z_adelante > 0)
R['mitades'] = dict(medibles=len(G), hacia_pedir=int((G.z_giro > 0).sum()), hacia_contar=int((G.z_giro < 0).sum()), en_medio=int((G.z_giro == 0).sum()), con_las_dos=int(dos.sum()),
                    de_1995=dict(hacia_pedir=int((G.z_giro > 0)[G.anio == 1995].sum()), con_las_dos=int(dos[G.anio == 1995].sum())))
F = S[S.z_giro.isna()]
R['no_medibles'] = {r.titulo: dict(pasado=round(float(r.pasado), 3), adelante=round(float(r.adelante), 3)) for r in F.itertuples()}
a, b = G[G.tema_1.isin(list('Ss'))].z_giro.to_numpy(), G[G.tema_1 == 'A'].z_giro.to_numpy()
R['giro_por_tema'] = dict(social=round(float(a.mean()), 3), amor=round(float(b.mean()), 3), **Q.dif(a, b, np.random.default_rng(Q.SEED)))
R['cartas'] = dict(total=len(J('private/car/lyrics.json')), con_fecha_18xx_en_el_titulo=sum(bool(re.search(r'\b18\d\d\b', x['title'])) for x in J('private/car/lyrics.json').values()))
M, U = Q.carga('base', 'ext'); reloj = next(s for s in M if M[s]['title'] == 'El Reloj Cucú')
k = [T.cuenta([w for w in U[l['text']] if w['t'].lower() == 'prende']) for l in C.view(M[reloj]['lines'], 'sinrep') if 'prende la luz' in l['text'].lower()]
R['prende_la_luz'] = dict(versos_distintos=len(k), como_orden=sum(x['adelante'] for x in k), como_presente=sum(x['presente'] for x in k))
json.dump(R, open(sys.argv[2], 'w'), ensure_ascii=False, indent=1); print(json.dumps(R, ensure_ascii=False, indent=1))
