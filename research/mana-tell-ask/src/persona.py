"""Persona gramatical por palabra: etiquetador + reglas de morfología regular del español.
Las reglas corrigen fallos sistemáticos del etiquetador con la segunda persona (dejaste, pasaste, déjame) y no usan vocabulario del corpus."""
import re
NO2 = {'existe', 'insiste', 'triste', 'chiste', 'resiste', 'consiste', 'asiste', 'persiste', 'viste_n', 'baste', 'aste', 'contraste', 'desgaste', 'traste'}
IMP0 = {'di', 'ven', 'haz', 'pon', 'sal', 'ten', 'vete', 'vente', 'dime', 'dame', 'hazme', 'ponme', 'ponte', 'dile', 'dale', 'dilo', 'hazlo', 'tenme', 'oye', 'mira', 'óyeme', 'anda'}
ENC = re.compile(r'^(.*[áéíóú].*?)(me|te|se|lo|la|le|los|las|les|nos)(lo|la|le|los|las|les)?$')
P2 = {'tú', 'ti', 'te', 'contigo', 'tu', 'tus', 'tuyo', 'tuya', 'tuyos', 'tuyas', 'usted', 'ustedes'}
P1S = {'yo', 'mí', 'me', 'conmigo', 'mi', 'mis', 'mío', 'mía', 'míos', 'mías'}
P1P = {'nosotros', 'nosotras', 'nos', 'nuestro', 'nuestra', 'nuestros', 'nuestras'}
P3 = {'él', 'ella', 'ellos', 'ellas', 'lo', 'la', 'le', 'los', 'las', 'les', 'se', 'su', 'sus', 'suyo', 'suya', 'consigo', 'sí'}
feats = lambda m: dict(x.split('=') for x in m.split('|') if '=' in x)
def marks(W):
    """[(i, persona, clase, modo)] con persona en 1s 1p 2 3 y clase en verbo|pron|pos; un verbo con enclítico da dos marcas."""
    out = []
    for w in W:
        t, f = w['t'].lower().strip('¿?¡!.,;:"()'), feats(w['m'])
        if not t: continue
        fin = w['u'] in ('VERB', 'AUX') and f.get('VerbForm', 'Fin') == 'Fin'
        # --- verbos
        p, mood, extra = None, f.get('Mood'), None
        if re.search(r'(aste|iste|astes|istes)$', t) and t not in NO2 and w['u'] in ('VERB', 'AUX', 'NOUN', 'ADJ', 'PROPN', 'ADV') and len(t) > 4 and not (w['u'] in ('NOUN', 'ADJ') and t in NO2): p = '2'
        elif t in IMP0 and w['u'] not in ('NOUN', 'ADP'): p, mood = '2', 'Imp'; extra = {'me': '1s', 'te': '2'}.get(t[-2:]) if t not in ('di', 'ven', 'haz', 'pon', 'sal', 'ten', 'oye', 'mira', 'anda') else None
        elif ENC.match(t) and re.search(r'([aeáéí]|di|pon|ven|haz|sal|ten|mo)$', ENC.match(t)[1]) and w['u'] in ('VERB', 'AUX', 'PROPN', 'NOUN', 'ADJ', 'INTJ') and not re.search(r'(á|é|í)(ndo|r)(me|te|se|lo|la|le|los|las|les|nos)', t) and w['u'] in ('VERB', 'AUX', 'PROPN') and len(t) > 5:
            m = ENC.match(t); c1 = m[2]
            if re.search(r'mo$', m[1]): p = '1p'
            else: p = '2'                                   # imperativo con enclítico (también ustedes)
            mood = 'Imp'; extra = {'me': '1s', 'te': None, 'nos': '1p'}.get(c1)
        elif fin:
            q, n = f.get('Person', ''), f.get('Number', '')
            if t.endswith('mos') or t.endswith('monos'): p = '1p'
            elif t.endswith('s') and t != 'es' and not t.endswith('mos'): p = '2'
            elif '2' in q: p = '2'
            elif q == '1': p = '1s' if n == 'Sing' else '1p'
            elif q == '3': p = '3'
            if mood == 'Imp' and p == '3': p = '2'
            if mood == 'Imp' and t.endswith('n') and w['i'] > 0: p, mood = '3', 'Sub'      # «lo que hablen»: subjuntivo, no orden
            if t in ('sabe', 'huele'): p, mood = '3', 'Ind'                                  # no son imperativos posibles aquí
        elif f.get('VerbForm') in ('Inf', 'Ger') and w['u'] in ('VERB', 'AUX'):
            m = re.search(r'(?:ndo|r)(me|te|se|lo|la|le|los|las|les|nos)(?:lo|la|le|los|las|les)?$', t)
            if m: out.append((w['i'], {'me': '1s', 'te': '2', 'nos': '1p'}.get(m[1], '3'), 'pron', None))
            continue
        if p: 
            out.append((w['i'], p, 'verbo', mood))
            if extra: out.append((w['i'], extra, 'pron', None))
            continue
        # --- pronombres y posesivos
        if w['u'] in ('PRON', 'DET', 'ADJ', 'PROPN', 'NOUN', 'ADP') or t in ('te', 'me', 'nos', 'se', 'tu', 'tú', 'mi', 'mí'):
            for S, q in ((P2, '2'), (P1S, '1s'), (P1P, '1p')):
                if t in S: out.append((w['i'], q, 'pos' if t[:2] in ('tu', 'mi', 'mí', 'nu') and t not in ('tú', 'mí') else 'pron', None))
            if t in P3 and w['u'] == 'PRON': out.append((w['i'], '3', 'pron', None))
            elif t in ('su', 'sus', 'suyo', 'suya'): out.append((w['i'], '3', 'pos', None))
    return out
