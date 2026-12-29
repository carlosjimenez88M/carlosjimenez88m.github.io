"""Segundo codificador: LLM local (Qwen2.5-7B-Instruct 4 bit, MLX), sin saber título, banda ni hipótesis.
tema_ciego   ve solo sustantivos y adjetivos barajados (sin verbos, pronombres ni persona gramatical)
tema_letra, agente   ven las líneas únicas en orden"""
import sys, json, random, re
sys.path.insert(0, 'src')
import corpus as C, features as F
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
P_CIEGO = """Estas son las palabras (solo sustantivos y adjetivos, desordenados) de la letra de una canción en español:
{x}

¿De qué trata más probablemente la canción? Elige una sola letra:
A = amor, deseo, pareja o desamor
S = un problema social o colectivo (violencia, injusticia, pobreza, guerra, política, medio ambiente, migración, drogas, prejuicio)
O = otra cosa (fiesta, familia, humor, vida personal, ánimo)
Responde solo con la letra."""
P_TEMA = """Letra de una canción en español:
{x}

¿De qué trata la canción? Elige una sola letra:
A = amor, deseo, pareja o desamor
S = un problema social o colectivo (violencia, injusticia, pobreza, guerra, política, medio ambiente, migración, drogas, prejuicio)
O = otra cosa (fiesta, familia, humor, vida personal, ánimo)
Responde solo con la letra."""
P_AG = """Letra de una canción en español:
{x}

¿Quién causa el daño o la pérdida principal que cuenta la canción, según la propia letra? Elige una sola letra:
T = la persona a la que se le canta («tú»)
Y = quien canta («yo»)
C = una tercera persona o un grupo que la letra identifica con nombre, parentesco o cargo
X = alguien sin identificar: «alguien», «se», «ellos» sin decir quiénes, «el asesino», «el culpable», el mundo, la sociedad
F = nadie: la ausencia, la distancia, la soledad, el destino
N = la canción no cuenta ningún daño
Responde solo con la letra."""
P_REP = """Letra de una canción en español:
{x}

¿Quien canta le reprocha algo a la persona a la que le habla? Es decir, ¿le dice que lo hirió, lo dejó, lo engañó, lo rechaza o lo trata mal?
Responde solo SI o NO."""
P_RESP = """Letra de una canción en español:
{x}

La canción cuenta un daño. ¿Dice la letra QUIÉN es el responsable, de modo que se lo pueda identificar (un nombre, un parentesco, un cargo o un grupo concreto)? Si solo dice «alguien», «ellos», «el asesino», «el culpable», «el mundo» o no dice quién, la respuesta es NO.
Responde solo SI o NO."""
def run(songs, ud, out):
    m, tok = load('mlx-community/Qwen2.5-7B-Instruct-4bit'); s0 = make_sampler(temp=0.0); R = {}
    def ask(p, ok):
        t = tok.apply_chat_template([{'role': 'user', 'content': p}], add_generation_prompt=True, tokenize=False); a = generate(m, tok, prompt=t, max_tokens=6, sampler=s0, verbose=False)
        a = a.upper().replace('SÍ', 'SI'); g = re.search(r'\b(' + (ok if '|' in ok else '[' + ok + ']') + r')\b', a); return g[1] if g else '?'
    for s in sorted(songs):
        L = C.view(songs[s]['lines'], 'sinrep'); rng = random.Random(s)
        nom = [F.lemma(w) for l in L for w in ud[l['text']] if w['u'] in ('NOUN', 'ADJ', 'PROPN') and w['t'].lower() not in C.VOCAL and len(w['t']) > 2]
        V = []
        for _ in range(3): rng.shuffle(nom); V.append(ask(P_CIEGO.format(x=', '.join(nom)), 'ASO'))
        full = '\n'.join(l['text'] for l in L); R[s] = dict(tema_ciego=max(set(V), key=V.count), votos=''.join(V), tema_letra=ask(P_TEMA.format(x=full), 'ASO'), agente=ask(P_AG.format(x=full), 'TYCXFN'), reproche=ask(P_REP.format(x=full), 'SI|NO'), responsable=ask(P_RESP.format(x=full), 'SI|NO'))
        print(s, R[s], flush=True)
    json.dump(R, open(out, 'w'), indent=1)
if __name__ == '__main__':
    base, src = sys.argv[1], sys.argv[2]; run(C.load(src), json.load(open(base + '/ud.json')), base + '/coder2.json')
