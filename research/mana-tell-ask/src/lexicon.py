"""Léxicos fijados de antemano. Daño y padecimiento salen de WordNet en español (OMW) por hiponimia; no se eligen mirando las letras."""
import os, json
os.environ.setdefault('NLTK_DATA', os.path.abspath('nltk'))
from nltk.corpus import wordnet as wn
DANO = """kill.v.01 destroy.v.01 destroy.v.02 damage.v.01 injure.v.01 hurt.v.05 hurt.v.04 pain.v.02 hit.v.03 beat.v.02 assail.v.01 attack.v.01 attack.v.03 steal.v.01 rob.v.01
deceive.v.01 deceive.v.02 betray.v.02 fail.v.03 cheat_on.v.01 abandon.v.01 abandon.v.02 humiliate.v.01 contemn.v.01 reject.v.04 tread.v.02 trample.v.02 tramp_down.v.01 poison.v.01 poison.v.02
poison.v.03 poison.v.04 burn.v.01 break.v.04 torment.v.01 torture.v.02 punish.v.01 imprison.v.01 imprison.v.02 endanger.v.01 threaten.v.02 diss.v.01 pique.v.01 mistreat.v.01 oppress.v.01
exploit.v.01 expel.v.01 pollute.v.01 enslave.v.01 tear.v.01 chain.v.02 chain.v.01 bite.v.01""".split()
PADECER = "die.v.01 suffer.v.01 suffer.v.02 ache.v.03 suffer.v.04 suffer.v.05 cry.v.02 bleed.v.01 rot.v.01 drown.v.02 drown.v.05 agonize.v.02 grieve.v.01 mourn.v.01".split()
LIGEROS = set("""ser estar haber tener hacer poder decir ir ver dar saber querer llegar pasar deber poner parecer quedar creer hablar llevar dejar seguir encontrar llamar venir pensar salir volver
tomar conocer vivir sentir tratar mirar contar empezar esperar buscar existir entrar trabajar escribir perder producir ocurrir entender pedir recibir recordar terminar permitir aparecer conseguir
comenzar servir sacar necesitar mantener resultar leer caer cambiar presentar crear abrir considerar oír acabar tocar echar coger andar traer partir meter jugar correr subir levantar""".split())
def close(names):
    out = set()
    for n in names:
        try: s = wn.synset(n)
        except Exception: print('falta', n); continue
        for x in [s] + list(s.closure(lambda z: z.hyponyms(), depth=1)): out |= {l.lower().replace('_', ' ') for l in x.lemma_names('spa')}
    return {l for l in out if ' ' not in l and l.endswith(('ar', 'er', 'ir', 'ír', 'arse', 'erse', 'irse'))}
base = lambda S: {l[:-2] if l.endswith('se') else l for l in S} - LIGEROS
dano, pad = base(close(DANO)), base(close(PADECER)); 
amb = dano & pad; pad |= {'morir', 'sufrir', 'llorar', 'doler', 'padecer', 'pudrir'}; dano -= pad
MOTIVOS = {
 'agua': 'agua mar río lluvia llover lloverá ola playa barco nadar ahogar inundar mojar nube nublar tormenta arena océano sirena pez muelle alberca manantial humedad gota lago isla puerto orilla navegar naufragar marea hielo húmedo mojado marinero ancla costa',
 'llanto': 'llorar llanto lágrima sollozo sollozar',
 'cielo': 'cielo sol luna estrella volar vuelo ala ave pájaro ángel viento aire paloma mariposa universo nube horizonte amanecer eclipse',
 'tierra': 'tierra selva árbol flor rosa hierba desierto hormiga animal bosque montaña campo raíz sembrar semilla espina jardín lobo perro serpiente tiburón pétalo cosecha fruto',
 'cuerpo': 'piel boca labio beso besar cuerpo muslo ombligo cintura sudor cama abrazar desnudo caricia acariciar mano pecho cadera espalda sábana hueso sangre vena',
 'corazon': 'corazón alma amor amar querer adorar sentimiento pasión enamorar',
 'muerte': 'morir muerte matar muerto asesino agonía tumba sepultar funeral asesinar',
 'encierro': 'cadena encadenar atar preso prisión cárcel jaula rincón atrapar esclavo dueño amarrar libre libertad escapar soltar encerrar clavar prisionero reja',
 'fuego': 'fuego quemar arder incendiar llama calor brasa ceniza encender prender incendio hoguera',
 'fe': 'dios santo virgen religión rezar orar bendecir bendito pecado cruz milagro fe infierno diablo cielo_no paraíso iglesia altar',
 'fiesta': 'bar tequila mezcal copa borracho fiesta bailar cantar mariachi cerveza chela cantina ron trago beber guitarra canción música',
 'camino': 'camino caminar viajar tren avión maleta norte frontera volver regresar lejos buscar encontrar viaje partir vagar errante',
 'gente': 'niño gente mundo pueblo policía sociedad justicia hombre hermano madre padre mamá papá patria méxico latino guerra hambre pobre rico plata dinero raza presidente gobierno',
 'noche': 'noche madrugada oscuridad oscuro sombra soñar sueño dormir medianoche'}
MOTIVOS = {k: set(v.split()) for k, v in MOTIVOS.items()}
if __name__ == '__main__':
    json.dump(dict(dano=sorted(dano), padecer=sorted(pad), motivos={k: sorted(v) for k, v in MOTIVOS.items()}, synsets_dano=DANO, synsets_padecer=PADECER, ligeros=sorted(LIGEROS)), open('out/lexicos.json', 'w'), ensure_ascii=False, indent=1)
    print(len(dano), 'daño'); print(' '.join(sorted(dano))); print(len(pad), 'padecer:', ' '.join(sorted(pad)))
