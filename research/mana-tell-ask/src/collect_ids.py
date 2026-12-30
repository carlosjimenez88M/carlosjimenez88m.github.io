"""Las mismas transcripciones del estudio, por su id de LRCLIB (sources/transcriptions.csv) -> private/<conjunto>/lyrics.json. No imprime letra.
Uso: collect_ids.py [<conjunto> ...]      sin argumentos, todos: base ext alt tem noc ref pop

Compara cada letra con la huella SHA-256 de la que usó el estudio. Si LRCLIB la cambió o la borró, lo dice: los números de esa canción pueden cambiar.
También escribe private/ref/anios.json, el año que iTunes daba a cada canción de rock (lo lee nosotros2.py).
"""
import csv, hashlib, json, os, sys, time
import requests

H = {'User-Agent': 'LyricResearch/1.0 (private local text analysis)'}
visto = {}


def baja(i):
    if i in visto: return visto[i]
    for k in range(5):
        try:
            r = requests.get(f'https://lrclib.net/api/get/{i}', headers=H, timeout=30)
            if r.status_code == 404: visto[i] = None; break
            r.raise_for_status(); visto[i] = r.json(); break
        except requests.RequestException:
            if k == 4: raise
            time.sleep(2 ** k)
    time.sleep(.2)
    return visto[i]


if __name__ == '__main__':
    T = list(csv.DictReader(open('sources/transcriptions.csv')))
    todos = list(dict.fromkeys(t['conjunto'] for t in T)); pedidos = sys.argv[1:] or todos
    if set(pedidos) - set(todos): sys.exit(f"conjuntos: {' '.join(todos)}")
    avisos = []
    for c in pedidos:
        out, F = {}, [t for t in T if t['conjunto'] == c]
        for t in F:
            r, n = baja(t['lrclib_id']), int(t['pista'])
            if not r or not r.get('plainLyrics'): avisos.append((c, t['id'], t['titulo'], 'ya no está')); continue
            if hashlib.sha256(r['plainLyrics'].encode()).hexdigest() != t['sha256']: avisos.append((c, t['id'], t['titulo'], 'cambió')); continue
            out[f"{t['disco_o_artista']}|{n:02d}|{t['titulo']}"] = dict(album=t['disco_o_artista'], n=n, title=t['titulo'], itunes_seconds=round(r['duration'] or 0), lrclib_id=r['id'],
                                                                         lrclib_album=r['albumName'], lrclib_seconds=r['duration'], plain=r['plainLyrics'], synced=r.get('syncedLyrics'))
        os.makedirs(f'private/{c}', exist_ok=True)
        json.dump(out, open(f'private/{c}/lyrics.json', 'w'), ensure_ascii=False, indent=1)
        print(f'{c}: {len(out)} de {len(F)} letras iguales a las del estudio', flush=True)
        if c == 'ref': json.dump({t['id']: int(t['anio']) for t in F}, open('private/ref/anios.json', 'w'))
    for a in avisos: print('AVISO', *a)
    sys.exit(bool(avisos))
