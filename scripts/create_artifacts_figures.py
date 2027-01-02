"""The two diagrams in "Artifacts and Pipelines in MLOps with MLflow Projects".

Drawn for the essay; they hold no data. Writes each one in English and Spanish
(es/), wide and for phones (-mobile), into static/img/artifacts-designs/.

    python scripts/create_artifacts_figures.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'research/album-memory-v2'))
from essay_figures import BOX, INK, MUTED, ORANGE, PAPER, TEAL, Figure  # noqa: E402

KEPT, KEPT_EDGE = '#fff8e8', '#c9a24a'


def step(f, x, y, w, h, name, size):
    f.rect(x, y, w, h, BOX, TEAL, h / 2)
    middle(f, x + w / 2, y + h / 2, name, size, TEAL)


def artifact(f, x, y, w, h, name, size, edge=KEPT_EDGE):
    f.rect(x, y, w, h, KEPT, edge)
    middle(f, x + w / 2, y + h / 2, name, size, INK)


def middle(f, x, y, name, size, color):
    lines = name.split('\n')
    for i, line in enumerate(lines):
        f.text(x, y + size * .36 + (i - (len(lines) - 1) / 2) * size * 1.25, line, size, color, 700, 'middle')


def zigzag(f, steps, artifacts, labels):
    """Steps on one lane, what each one leaves on the other; returns the artifact boxes."""
    n, spots = len(steps), []
    if f.mobile:
        w, h, pitch, size = 158, 46, 84, 12.5
        left, right, top = f.m, f.w - f.m - w, f.y + 24
        f.text(left + w / 2, f.y + 8, labels[0], 11.5, TEAL, 700, 'middle')
        f.text(right + w / 2, f.y + 8, labels[1], 11.5, '#8a6a1f', 700, 'middle')
        for i in range(n):
            y = top + i * pitch
            step(f, left, y, w, h, steps[i], size)
            f.line(left + w + 2, y + h / 2, right - 3, y + h / 2, TEAL, 1.6, arrow=True)
            artifact(f, right, y, w, h, artifacts[i], size)
            spots.append((right, y, w, h))
            if i < n - 1:
                mid = y + h + (pitch - h) / 2
                f.path(f'M{right + w / 2:.1f} {y + h + 1:.1f}V{mid:.1f}H{left + w / 2:.1f}V{y + pitch - 3:.1f}', MUTED, 1.4, arrow=True)
        return spots, top + (n - 1) * pitch + h
    lane = 96
    pitch = (f.w - 2 * f.m - lane) / n
    w, h, size = min(pitch - 22, 230), 58, 14
    y1, y2 = f.y + 6, f.y + 136
    for y, label, color in ((y1, labels[0], TEAL), (y2, labels[1], '#8a6a1f')):
        f.text(f.m, y + h / 2 + 5, label, 14, color, 700)
    for i in range(n):
        x = f.m + lane + i * pitch
        step(f, x, y1, w, h, steps[i], size)
        f.line(x + w * .38, y1 + h + 2, x + w * .38, y2 - 3, TEAL, 1.8, arrow=True)
        artifact(f, x, y2, w, h, artifacts[i], size)
        spots.append((x, y2, w, h))
        if i < n - 1:
            nx, mid = x + pitch + w * .18, (y1 + h + y2) / 2
            f.path(f'M{x + w * .8:.1f} {y2 - 1:.1f}V{mid:.1f}H{nx - 0:.1f}V{y1 + h + 3:.1f}', MUTED, 1.4, arrow=True)
    return spots, y2 + h


def pipeline(lang, mobile):
    es = lang == 'es'
    f = Figure('Cada paso deja algo; el siguiente trabaja con eso' if es else 'Each step leaves something; the next one works from it',
               ('Un pipeline de entrenamiento. La flecha verde es lo que un paso se compromete a entregar; la gris, lo que el siguiente da por entregado.' if es else
                'A training pipeline. The green arrow is what a step commits to deliver; the gray one is what the next step takes as delivered.'), mobile)
    steps = (['Descargar', 'Limpiar', 'Comprobar\ny dividir', 'Entrenar', 'Evaluar', 'Registrar'] if es else
             ['Download', 'Clean', 'Check\nand split', 'Train', 'Evaluate', 'Register'])
    kept = (['Datos crudos', 'Datos limpios', 'Train y test', 'Modelo', 'Métricas', 'Versión en el\nmodel registry'] if es else
            ['Raw data', 'Clean data', 'Train and test', 'Model', 'Metrics', 'Version in the\nmodel registry'])
    spots, bottom = zigzag(f, steps, kept, ('Pasos', 'Artefactos') if es else ('Steps', 'Artifacts'))
    (x, y, w, h), (ex, ey, ew, eh) = spots[2], spots[4]
    note = ('El test se salta el entrenamiento: espera aquí hasta la evaluación.' if es else
            'The test set skips training: it waits here until the evaluation.')
    if mobile:
        end = f.block(f.m, bottom + 30, note.replace('aquí', 'con los datos divididos').replace('here', 'with the split data'), f.w - 2 * f.m, 11.5, ORANGE, 700)
        height = end + 4
    else:
        low = y + h + 26
        f.path(f'M{x + w / 2:.1f} {y + h + 1:.1f}V{low:.1f}H{ex - 11:.1f}V{f.y + 35:.1f}H{ex - 3:.1f}', ORANGE, 1.8, dash='5 4', arrow=True)
        f.text(x + w / 2, low + 22, note, 13, ORANGE, 700)
        height = low + 44
    f.save('artifacts-designs', 'pipeline-contracts', lang, height)


def cleaning(lang, mobile):
    es = lang == 'es'
    f = Figure('El paso de limpiar, por dentro' if es else 'Inside the cleaning step',
               ('Entre una limpieza y la otra hay un dataset con nombre propio. Se puede cambiar cualquiera de los dos pasos sin tocar el otro, mientras ese dataset siga igual.' if es else
                'Between one cleanup and the other sits a dataset with its own name. Either step can change without touching the other, as long as that dataset keeps its shape.'), mobile)
    steps = (['Descargar', 'Quitar caracteres\nespeciales', 'Quitar\nduplicados'] if es else
             ['Download', 'Remove special\ncharacters', 'Remove\nduplicates'])
    kept = ['Dataset crudo', 'Dataset v1', 'Dataset limpio'] if es else ['Raw dataset', 'Dataset v1', 'Clean dataset']
    _, bottom = zigzag(f, steps, kept, ('Pasos', 'Artefactos') if es else ('Steps', 'Artifacts'))
    f.save('artifacts-designs', 'cleaning-contracts', lang, bottom + 24)


if __name__ == '__main__':
    for lang in ('en', 'es'):
        for mobile in (False, True):
            pipeline(lang, mobile)
            cleaning(lang, mobile)
