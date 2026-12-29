"""Rasgos por línea y por canción a partir de corpus + morfología. Sin letra en la salida pública."""
import json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, 'src')
import corpus as C, persona as P, lexicon as X
INF = set(json.load(open('private/infinitivos.json')))
FIXV = dict(deja='dejar', di='decir', diga='decir', da='dar', deme='dar', quita='quitar', echa='echar', podrias='poder', podriar='poder', miren='mirar', mírenla='mirar', supieras='saber', hablen='hablar', fuiste='ir',
            pongan='poner', seas='ser', alucinarías='alucinar', ener='tener', búsquela='buscar', devuélvanlo='devolver', perdámonos='perder', vo='ir', vamo='ir', vá='ir', haz='hacer', ve='ir', pon='poner', ven='venir', ten='tener', sal='salir')
strip = C.strip
def lemma(w):
    t, l = w['t'].lower(), w['l'].split(' ')[0].strip()
    if w['u'] in ('VERB', 'AUX'):
        if l in FIXV: return FIXV[l]
        if t in FIXV: return FIXV[t]
        if not l.endswith(('ar', 'er', 'ir', 'ír')):
            b = re.sub(r'(me|te|se|lo|la|le|los|las|les|nos)+$', '', t)
            for e, r in (('aste', 'ar'), ('iste', 'er'), ('iste', 'ir'), ('ías', 'er'), ('ías', 'ir'), ('arías', 'ar'), ('a', 'ar'), ('e', 'er'), ('e', 'ir'), ('es', 'ar'), ('as', 'er'), ('as', 'ir'), ('en', 'ar'), ('an', 'ar'), ('an', 'er'), ('en', 'er')):
                for q in (b, t):
                    if q.endswith(e) and strip(q[:-len(e)]) + r in INF: return strip(q[:-len(e)]) + r
    return l
CONT = {'NOUN', 'VERB', 'ADJ', 'PROPN'}
STOPV = {'ser', 'estar', 'haber', 'ir', 'tener', 'hacer', 'poder', 'decir', 'dar', 'él', 'yo', 'tú', 'quizá', 'cosa', 'ay', 'nena', 'bebé'}
def lines(songs, ud):
    """Una fila por línea no vocal, con marcas de persona, imperativos, pregunta, daño y motivos."""
    R = []
    for s in sorted(songs):
        L = songs[s]['lines']
        for l in L:
            if l['vocal']: continue
            W = ud[l['text']]; M = P.marks(W); by = {}
            for i, p, c, m in M: by.setdefault(i, []).append((p, c, m))
            r = dict(song=s, i=l['i'], stanza=l['stanza'], t=l['t'], coro=l['coro'], rep=l['rep_of'] is not None, n=l['n'], preg='?' in l['text'] or '¿' in l['text'],
                     p1=sum(p == '1s' for _, p, _, _ in M), pp=sum(p == '1p' for _, p, _, _ in M), p2=sum(p == '2' for _, p, _, _ in M), p3=sum(p == '3' for _, p, _, _ in M),
                     v1=sum(p == '1s' and c == 'verbo' for _, p, c, _ in M), v2=sum(p == '2' and c == 'verbo' for _, p, c, _ in M), v3=sum(p == '3' and c == 'verbo' for _, p, c, _ in M), vp=sum(p == '1p' and c == 'verbo' for _, p, c, _ in M),
                     imp=sum(m == 'Imp' and p == '2' for _, p, _, m in M), past=sum('Tense=Past' in w['m'] or 'Tense=Imp' in w['m'] for w in W if 'VerbForm=Fin' in w['m']))
            H = []
            idx = {w['i']: w for w in W}
            for w in W:
                if w['u'] not in ('VERB', 'AUX'): continue
                lm = lemma(w); kind = 'dano' if lm in X.dano else 'padecer' if lm in X.pad else None
                f = P.feats(w['m']); per = next((p for p, c, _ in by.get(w['i'], []) if c == 'verbo'), None)
                head = w
                if per is None:                                   # infinitivo/gerundio/participio: persona del verbo del que cuelga
                    a = [x for x in W if x['h'] == w['i'] and x['u'] == 'AUX'] or [idx.get(w['h'], w)]
                    for x in a:
                        q = next((p for p, c, _ in by.get(x['i'], []) if c == 'verbo'), None)
                        if q: per, head = q, x; break
                sub = [x for x in W if x['h'] in (w['i'], head['i']) and x['d'].startswith('nsubj')]
                se = any(x['t'].lower() == 'se' and x['h'] in (w['i'], head['i']) for x in W)
                num = P.feats(head['m']).get('Number', '')
                H.append(dict(song=s, i=l['i'], coro=l['coro'], rep=l['rep_of'] is not None, lema=lm, tipo=kind, per=per, sujeto=(lemma(sub[0]) if sub else None), upos_suj=(sub[0]['u'] if sub else None), se=se, plural=num == 'Plur'))
            r['H'] = H; r['lem'] = [lemma(w) for w in W if w['u'] in CONT and len(lemma(w)) > 2 and lemma(w) not in STOPV and w['t'].lower() not in C.VOCAL]
            r['nom'] = [lemma(w) for w in W if w['u'] in ('NOUN', 'ADJ', 'PROPN') and len(lemma(w)) > 2 and w['t'].lower() not in C.VOCAL]
            R.append(r)
    return pd.DataFrame(R)
def person(d):
    t = d[['p1', 'pp', 'p2', 'p3']].sum(); n = t.sum()
    return pd.Series(dict(tu=t.p2 / n if n else np.nan, yo=t.p1 / n if n else np.nan, nos=t.pp / n if n else np.nan, el=t.p3 / n if n else np.nan, marcas=n))
