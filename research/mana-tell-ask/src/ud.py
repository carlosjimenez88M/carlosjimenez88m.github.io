"""Morfología y dependencias (spaCy es_dep_news_trf 3.8, BETO, AnCora) de cada línea. Salida privada: contiene palabras en orden."""
import sys, json, spacy
sys.path.insert(0, 'src')
MODEL = 'es_dep_news_trf'
def run(songs, out):
    nlp = spacy.load(MODEL)
    uniq = list(dict.fromkeys(l['text'] for s in songs.values() for l in s['lines'] if not l['vocal']))
    res = {}
    for t, d in zip(uniq, nlp.pipe([u[0].lower() + u[1:] for u in uniq], batch_size=64)):
        res[t] = [dict(i=w.i, t=w.text, l=w.lemma_.lower(), u=w.pos_, m=str(w.morph), h=w.head.i, d=w.dep_) for w in d if not w.is_space]
    json.dump(res, open(out, 'w'), ensure_ascii=False); print(len(uniq), 'líneas distintas ->', out)
if __name__ == '__main__':
    import corpus as C
    run(C.load('private/base/lyrics.json', C.PRE), 'private/base/ud.json')
