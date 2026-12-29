"""Deixis y voz por estrofa (agente narrativa).

spaCy es_core_news_md no marca imperativos en estas letras (Mood=Imp nunca aparece; 'Déjame' sale
como 1sg, 'Busca' como 3sg), así que la persona se obtiene así:
  * pronombres y posesivos: léxico cerrado (fiable);
  * verbos finitos: Person/Number de spaCy, salvo los marcados como imperativo;
  * imperativos (reglas): (a) verbo finito con enclítico y tilde en la raíz (Déjame, Pícales, Búsquela),
    o formas monosílabas con enclítico (dime, dame, deme, dale); (b) no/nunca + subjuntivo 2ª
    (No dejes, Nunca nos abandones); (c) léxico de imperativos desnudos SOLO en inicio de verso
    (tras interjección/conjunción); 'cuenta' solo si va seguida de coma (excluye 'Cuenta el abuelo').
  * vocativos: sustantivo/nombre propio aislado por coma en borde de verso, o tras 'Oye,'; léxico
    acotado de vocativos de esta muestra.
Salidas sin texto: solo conteos por estrofa. Hipótesis a priori (antes de mirar números):
  H1a Ángeles > controles en proporción de estrofas con 2ª persona; H1b en imperativos.
  H2  el giro yo->nosotros es más frecuente en canciones sociales/ecológicas.
"""
import json, re, unicodedata
from pathlib import Path
import numpy as np, pandas as pd, spacy

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[3] / '.research-cache/mana-angeles'
OUT = HERE / 'out'; OUT.mkdir(exist_ok=True)
TAG = {'Cuando los ángeles lloran': 'ang', '¿Dónde jugarán los niños?': 'nin', 'Falta amor': 'fal'}
nlp = spacy.load('es_core_news_md')

def strip(s):
    return ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn').lower()

P1S = {'yo', 'me', 'mi', 'mí', 'mis', 'conmigo', 'mío', 'mía', 'míos', 'mías'}
P2S = {'tú', 'te', 'ti', 'tu', 'tus', 'contigo', 'tuyo', 'tuya', 'usted'}
P1P = {'nosotros', 'nosotras', 'nos', 'nuestro', 'nuestra', 'nuestros', 'nuestras'}
P2P = {'ustedes', 'vosotros'}
P3 = {'él', 'ella', 'ellos', 'ellas', 'lo', 'la', 'le', 'les', 'los', 'las', 'su', 'sus'}  # 'la/lo' ambiguos con artículo: solo PRON
CLIT = r'(me|te|le|les|lo|la|los|las|nos|se|melo|mela|selo|sela|telo)$'
MONO_IMP = {'picales', 'salveme', 'busquela', 'devuelvanlo', 'mirenla', 'perdamonos', 'dime', 'dame', 'deme', 'dale', 'hazme', 'ponte', 'vete', 'dímelo', 'dámelo'}
BARE_IMP = {'busca', 'prende', 'apaga', 'siembra', 'vuelve', 'regresa', 'deja', 'oye', 'ven', 'mira', 'miren',
            'cuenta', 'pica', 'olvida', 'hablen', 'escucha', 'ayuda', 'calla', 'toma', 'sueña', 'piensa',
            'baila', 'canta', 'corre', 'espera', 'abre', 'cierra', 'sal', 'pon', 'haz', 'di', 'perdona'}
LINE_LEAD = {'y', 'pero', 'oh', 'ay', 'ya', 'mas', 'más', 'bien', 'hey', 'no', 'oye', 'pues'}
VOC_LEX = {'amor', 'nena', 'bebé', 'cucú', 'gitana', 'compadre', 'colega', 'chiquita', 'serpiente', 'sol',
           'soledad', 'marrano', 'maría', 'mamá', 'papá', 'hijito', 'cielo', 'vampiro'}
NEG_SUBJ = {'dejes', 'vayas', 'digas', 'repitas', 'abras', 'busques', 'mires', 'sonrias', 'abandones', 'olvides', 'llores'}
IND_2S = {'has', 'sabes', 'tienes', 'puedes', 'eres', 'estas', 'quieres', 'vas', 'das', 'haces', 'entiendes', 'pasas'}
FIX1 = {'salgo', 'comere', 'di', 'dormire', 'cubrire'}
NEG = {'no', 'nunca', 'jamás', 'ni', 'nadie', 'nada', 'tampoco', 'ningún', 'ninguna', 'ninguno'}

def has_accent(w):
    return any(c in 'áéíóú' for c in w)

def imperative_spans(line, doc):
    """indices of tokens in doc (one line) that are imperatives, with person ('2s','2p','2u')."""
    out = {}
    toks = [t for t in doc if not t.is_punct]
    for i, t in enumerate(doc):
        w = t.text.lower()
        if t.is_punct: continue
        # (a) enclitic on finite form (not gerund / infinitive)
        sw = strip(w)
        if re.search(CLIT, w) and t.pos_ in ('VERB', 'AUX') or sw in MONO_IMP:
            stem = re.sub(r'(me|te|le|les|lo|la|los|las|nos|se)+$', '', sw)
            nonfin = re.search(r'(ando|iendo|endo)$', stem) or re.search(r'(ar|er|ir)$', stem)
            if (not nonfin and has_accent(w) and len(w) > 5) or sw in MONO_IMP:
                pers = '2p' if re.search(r'[^a]en$|an$', stem) and len(stem) > 4 else '2s'
                if sw.endswith('monos'): pers = '1p'
                if sw in {'busquela', 'digame', 'salveme', 'deme'}: pers = '2u'
                out[i] = pers; continue
        # (b) no/nunca + subjunctive 2nd (negative imperative)
        prev = [x.text.lower() for x in doc[max(0, i - 3):i]]
        if any(p in ('no', 'nunca', 'jamás') for p in prev) and t.pos_ in ('VERB', 'AUX', 'NOUN', 'ADJ'):
            lem = strip(t.lemma_)
            subj = (sw.endswith('es') and lem.endswith('ar')) or (sw.endswith('as') and lem.endswith(('er', 'ir'))) \
                   or sw in NEG_SUBJ
            if subj and sw not in IND_2S:
                out[i] = '2s'; continue
        # (c) bare imperative lexicon at line start (after leads/interjections/vocatives)
        if w in BARE_IMP:
            k = toks.index(t) if t in toks else 99
            lead_ok = all(x.text.lower() in LINE_LEAD or x.text.lower() in VOC_LEX for x in toks[:k])
            if w == 'cuenta' and not (i + 1 < len(doc) and doc[i + 1].text == ','): lead_ok = False
            if w == 'deja' and i + 1 < len(doc) and doc[i + 1].pos_ in ('DET',): lead_ok = False
            if lead_ok:
                out[i] = '2p' if w in ('miren', 'hablen') else '2s'
    return out

def vocatives(doc):
    v = []
    for i, t in enumerate(doc):
        w = t.text.lower()
        if w not in VOC_LEX: continue
        left = doc[i - 1].text if i > 0 else '^'
        left2 = doc[i - 2].text.lower() if i > 1 else '^'
        right = doc[i + 1].text if i + 1 < len(doc) else '$'
        edge_l = left in ('^', ',', '¡', '¿') or (left.lower() in ('mi', 'oh', 'ay') and (left2 in ('^', ',')))
        edge_r = right in ('$', ',', '!', '?', '.')
        if w in VOC_LEX and edge_l and edge_r: v.append(w)
    return v

def analyze(text):
    f = dict(p1s=0, p2s=0, p1p=0, p2p=0, p3=0, imp=0, voc=0, q=0, neg=0, tok=0)
    vocs = []
    for line in text.split('\n'):
        if not line.strip(): continue
        doc = nlp(line)
        imps = imperative_spans(line, doc)
        f['imp'] += len(imps)
        for p in imps.values():
            f[{'2p': 'p2p', '1p': 'p1p'}.get(p, 'p2s')] += 1
        vv = vocatives(doc); vocs += vv; f['voc'] += len(vv)
        f['q'] += ('?' in line or '¿' in line)
        for i, t in enumerate(doc):
            if t.is_punct: continue
            w = t.text.lower(); f['tok'] += 1
            if w in NEG: f['neg'] += 1
            if i in imps: continue
            # enclitics on verbs: 'clavarme', 'olvidarte'
            m = re.search(r'(me|te|nos)$', w) if t.pos_ in ('VERB', 'AUX') and len(w) > 4 and \
                re.search(r'(ar|er|ir|ando|iendo|endo)(me|te|nos)$', strip(w)) else None
            if m:
                f[{'me': 'p1s', 'te': 'p2s', 'nos': 'p1p'}[m.group(1)]] += 1
            if w in P1S and not (w == 'mi' and t.pos_ == 'NOUN'): f['p1s'] += 1; continue
            if w in P2S: f['p2s'] += 1; continue
            if w in P1P: f['p1p'] += 1; continue
            if w in P2P: f['p2p'] += 1; continue
            if w in P3 and t.pos_ == 'PRON' or w in ('él', 'ella', 'ellos', 'ellas'): f['p3'] += 1; continue
            if t.pos_ in ('VERB', 'AUX') and 'Fin' in t.morph.get('VerbForm'):
                per, num = t.morph.get('Person'), t.morph.get('Number')
                if not per: continue
                p0 = per[0]
                if p0 == '2' and not (strip(w).endswith('s') or strip(w).endswith('ste')):
                    p0 = '1' if strip(w).endswith(('o', 'e')) and strip(w) in FIX1 else '3'
                if '-' in w: continue
                key = {('1', 'Sing'): 'p1s', ('2', 'Sing'): 'p2s', ('1', 'Plur'): 'p1p', ('2', 'Plur'): 'p2p'}.get((p0, num[0] if num else 'Sing'))
                f[key or 'p3'] += 1
    return f, vocs

def mode(f):
    """Modo de habla de la estrofa: ADDR (le habla a alguien), WE, SELF (habla de sí), NARR (de otros)."""
    if f['p2s'] + f['p2p'] + f['voc'] > 0: return 'ADDR'
    if f['p1p'] > 0: return 'WE'
    if f['p1s'] > 0: return 'SELF'
    return 'NARR' if f['p3'] > 0 else 'NONE'

def speaker(f):
    return 'nosotros' if f['p1p'] else ('yo' if f['p1s'] else '∅')

def addressee(f):
    if f['p2p']: return 'ustedes'
    if f['p2s'] + f['voc']: return 'tú'
    return '∅'

if __name__ == '__main__':
    st = json.load(open(CACHE / 'stanzas.json'))
    feats = {}
    rows = []
    for r in st:
        key = (TAG[r['album']], r['n'], r['stanza'])
        if r['repeat_of'] is None:
            f, v = analyze(r['text']); feats[key] = (f, v)
        else:
            f, v = feats[(TAG[r['album']], r['n'], r['repeat_of'])]
        rows.append(dict(album=TAG[r['album']], n=r['n'], title=r['title'], stanza=r['stanza'],
                         is_copy=r['repeat_of'] is not None, repeat_of=r['repeat_of'], **f,
                         vocs='|'.join(v), mode=mode(f), speaker=speaker(f), addressee=addressee(f)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'stanza_deixis.csv', index=False)
    print(df.groupby('album')[['p1s', 'p2s', 'p1p', 'p2p', 'p3', 'imp', 'voc', 'q', 'neg']].sum())
    print(df[~df.is_copy].groupby(['album', 'mode']).size().unstack())
