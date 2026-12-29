"""Compara los archivos publicados con las huellas SHA-256 de los candados. Uso: python src/candados.py"""
import ast, hashlib, json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]
sha = lambda b: hashlib.sha256(b).hexdigest()
for c in sorted((R / 'hypotheses').glob('candado*.json'), key=lambda p: int((p.stem.split('-') + ['1'])[1])):
    d = json.loads(c.read_text()); print(f"{c.name}  fijado {d['fijado']}")
    for n, s in d.get('sha256', {}).items():
        f = next((p for p in (R / 'hypotheses' / n, R / 'src' / n) if p.exists()), None)
        print('  ', n, 'no está en el repositorio' if f is None else 'igual' if sha(f.read_bytes()) == s else 'DISTINTO')
    if 'codigos_confirmacion' in d:
        T = {t.targets[0].id: t.value for t in ast.parse((R / 'src/coding.py').read_text()).body if isinstance(t, ast.Assign)}
        print('   temas de las 59 canciones nuevas', 'igual' if sha(json.dumps(ast.literal_eval(T['EXT']), sort_keys=True).encode()) == d['codigos_confirmacion']['sha256'] else 'DISTINTO')
