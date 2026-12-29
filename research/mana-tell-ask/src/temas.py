"""Une los dos codificadores de tema: coding.py (primero) y coder2.json (segundo, leyendo la letra). Uso: temas.py   escribe out/temas_{base,ext,94}.json"""
import json, sys
sys.path.insert(0, 'src')
import coding as K

R = {}
for d, c1 in (('base', K.BASE), ('ext', K.EXT)):
    c2 = json.load(open(f'private/{d}/coder2.json'))
    R[d] = {s: dict(c1=v[0], c2=c2[s]['tema_letra']) for s, v in c1.items()}
R['94'] = R['base'] | R['ext']
for n, x in R.items(): json.dump(x, open(f'out/temas_{n}.json', 'w'), ensure_ascii=False, indent=1)
print({n: len(x) for n, x in R.items()})
