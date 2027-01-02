"""Figures for the two album-memory essays and the MLflow prompt-release essay.

Reads only the saved results; calls no model. Writes each figure four times:
English and Spanish (es/), wide and for phones (-mobile).

    python research/album-memory-v2/essay_figures.py
"""
import csv
import json
import math
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ONE = ROOT / 'research/album-memory/results'
TWO = ROOT / 'research/album-memory-v2/results'
IMG = ROOT / 'static/img'

PAPER, INK, MUTED, GRID = '#fbfaf6', '#24343a', '#52666e', '#dfe5e2'
TEAL, ORANGE, VIOLET, GREY = '#008f83', '#c25e22', '#5b5bd0', '#8a979b'
BOX, EDGE = '#eef3f1', '#9fb0ab'
SCALE = ['#f0ece0', '#b5dcd5', '#4fafa4', '#00665d']
FONT = 'system-ui, -apple-system, &quot;Segoe UI&quot;, Helvetica, Arial, sans-serif'


def num(value, lang, digits=0):
    text = f'{value:,.{digits}f}'
    return text.translate(str.maketrans(',.', '.,')) if lang == 'es' else text


def pct(value, lang, digits=0):
    return num(100 * value, lang, digits) + ('\u202f%' if lang == 'es' else '%')


def wrap(text, width, size):
    lines, line = [], ''
    for word in text.split():
        trial = f'{line} {word}'.strip()
        if line and len(trial) * size * .535 > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line]


class Figure:
    def __init__(self, title, desc, mobile):
        self.title, self.desc, self.mobile = title, desc, mobile
        self.w, self.m = (380, 16) if mobile else (1080, 30)
        self.body, self.y = [], 0
        big, small = (17, 11.5) if mobile else (24, 13.5)
        y = 12
        for line in wrap(title, (self.w - 2 * self.m) * .97, big):
            y += big * 1.22
            self.text(self.m, y, line, big, weight=700)
        y += 4
        for line in wrap(desc, self.w - 2 * self.m, small):
            y += small * 1.35
            self.text(self.m, y, line, small, MUTED)
        self.y = y + (16 if mobile else 22)

    def text(self, x, y, s, size=12, fill=INK, weight=None, anchor=None):
        extra = (f' font-weight="{weight}"' if weight else '') + (f' text-anchor="{anchor}"' if anchor else '')
        self.body.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}"{extra}>{escape(str(s))}</text>')

    def block(self, x, y, s, width, size, fill=INK, weight=None, anchor=None):
        for line in wrap(s, width, size):
            self.text(x, y, line, size, fill, weight, anchor)
            y += size * 1.3
        return y

    def rect(self, x, y, w, h, fill, stroke=None, rx=0):
        extra = (f' stroke="{stroke}"' if stroke else '') + (f' rx="{rx}"' if rx else '')
        self.body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}"{extra}/>')

    def line(self, x1, y1, x2, y2, stroke=GRID, width=1, dash=None, arrow=False, cap=None):
        extra = (f' stroke-dasharray="{dash}"' if dash else '') + (' marker-end="url(#a)"' if arrow else '') + (f' stroke-linecap="{cap}"' if cap else '')
        self.body.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}"{extra}/>')

    def path(self, d, stroke, width=1.6, opacity=1, dash=None, arrow=False):
        extra = (f' stroke-dasharray="{dash}"' if dash else '') + (' marker-end="url(#a)"' if arrow else '')
        self.body.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" stroke-opacity="{opacity}"{extra}/>')

    def dot(self, x, y, r, fill, opacity=1, stroke=None):
        extra = f' stroke="{stroke}" stroke-width="1.2"' if stroke else ''
        self.body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" fill-opacity="{opacity}"{extra}/>')

    def legend(self, items, y=None):
        """Colored squares with labels, wrapped to the width of the figure."""
        y = y or self.y
        x, size = self.m, 11.5 if self.mobile else 12.5
        for color, label in items:
            wide = 20 + len(label) * size * .55 + 14
            if x + wide > self.w - self.m + 14 and x > self.m:
                x, y = self.m, y + 18
            self.rect(x, y, 12, 12, color)
            self.text(x + 18, y + 10.5, label, size)
            x += wide
        self.y = y + (30 if self.mobile else 36)

    def save(self, folder, name, lang, height):
        out = IMG / folder / ('es' if lang == 'es' else '')
        out.mkdir(parents=True, exist_ok=True)
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {height:.0f}" role="img" lang="{lang}" aria-labelledby="title description">\n'
               f'<title id="title">{escape(self.title)}</title>\n<desc id="description">{escape(self.desc)}</desc>\n'
               f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{MUTED}"/></marker></defs>\n'
               f'<g font-family="{FONT}">\n<rect x="0" y="0" width="{self.w}" height="{height:.0f}" fill="{PAPER}"/>\n'
               + '\n'.join(self.body) + '\n</g>\n</svg>\n')
        (out / f'{name}{"-mobile" if self.mobile else ""}.svg').write_text(svg)


def rows(path):
    return list(csv.DictReader(path.open()))


def load(path):
    return json.loads(path.read_text())


ALBUMS = load(ONE / 'albums.json')
POLICY = {'full': ('Full archive', 'Archivo completo'), 'selective6': ('Selective 6', 'Selectiva 6'),
          'recent3': ('Recent 3', '3 recientes'), 'summary': ('Rolling summary', 'Resumen progresivo')}


# ---------------------------------------------------------------- Part I

def tokens_coverage(lang, mobile):
    es = lang == 'es'
    f = Figure('La cobertura casi no cambia; la evidencia citada, sí' if es else 'Coverage barely moves; the evidence cited does',
               ('Punto grande: media de los cuatro álbumes. Puntos pequeños: cada álbum. 36 respuestas por política, a doce preguntas.' if es else
                'Large dot: mean of the four albums. Small dots: each album. 36 answers per policy, to twelve questions.'), mobile)
    means = {r['policy']: r for r in rows(ONE / 'policy_means.csv')}
    albums = rows(ONE / 'album_means.csv')
    panels = [('coverage', 4, 'Cobertura según el juez, de 0 a 4' if es else 'Judge coverage, 0 to 4', TEAL),
              ('support', 4, 'Respaldo según el juez, de 0 a 4' if es else 'Judge support, 0 to 4', VIOLET),
              ('evidence_recall', 1, 'Evidencia designada que citó' if es else 'Designated evidence cited', ORANGE)]
    label_w, gap = (112, 0) if mobile else (190, 46)
    width = (f.w - 2 * f.m - label_w - 2 * gap) / (1 if mobile else 3)
    row_h, top = (34, f.y) if mobile else (54, f.y)
    unit = 'tokens de entrada' if es else 'input tokens'
    for p, (key, high, title, color) in enumerate(panels):
        x0 = f.m + label_w + (0 if mobile else p * (width + gap))
        y = top + (p * (4 * row_h + 62) if mobile else 0)
        f.text(f.m if mobile else x0, y + 8, title, 12 if mobile else 14, weight=700)
        plot = width - 8
        for t in range(5):
            x = x0 + plot * t / 4
            f.line(x, y + 20, x, y + 24 + 4 * row_h)
            tick = pct(t / 4, lang) if high == 1 else str(t)
            f.text(x, y + 39 + 4 * row_h, tick, 10 if mobile else 11.5, MUTED, anchor='middle')
        for i, (pol, names) in enumerate(POLICY.items()):
            cy = y + 24 + row_h * (i + .5)
            if mobile or p == 0:
                f.text(f.m, cy + (0 if mobile else -2), names[es], 11 if mobile else 13.5, weight=None if mobile else 700)
                f.text(f.m, cy + (12 if mobile else 15), f"{num(float(means[pol]['input_tokens']), lang)} " + ('tokens' if mobile else unit), 9.5 if mobile else 11.5, MUTED)
            f.line(x0, cy, x0 + plot, cy)
            for a in albums:
                if a['policy'] == pol:
                    f.dot(x0 + plot * float(a[key]) / high, cy, 3 if mobile else 4, color, .4)
            v = float(means[pol][key])
            x = x0 + plot * v / high
            f.dot(x, cy, 6 if mobile else 8, color, stroke=PAPER)
            f.text(x, cy - (9 if mobile else 13), pct(v, lang, 1) if high == 1 else num(v, lang, 2), 10 if mobile else 12, color, 700, 'middle')
    f.save('album-memory', 'tokens-coverage', lang, top + (3 * (4 * row_h + 62) - 6 if mobile else 4 * row_h + 62))


THEMES_ES = dict(attachment='apego', rupture='ruptura', agency='agencia', escape='huida', identity='identidad',
                 social_critique='crítica social', mortality='mortalidad', renewal='renovación')


def theme_profiles(lang, mobile):
    es = lang == 'es'
    f = Figure('Ocho temas, canción por canción' if es else 'Eight themes, song by song',
               ('Cada columna es una canción, en el orden del álbum. Las notas las puso un modelo que leyó las letras; ninguna persona las validó.' if es else
                'Each column is a song, in album order. A model that read the lyrics gave the ratings; no person validated them.'), mobile)
    f.legend(list(zip(SCALE, ['0 · ausente', '1', '2', '3 · central'] if es else ['0 · absent', '1', '2', '3 · central'])))
    top, label_w = f.y, 86 if mobile else 100
    cell_h = 15 if mobile else 20
    panel_w = f.w - 2 * f.m if mobile else (f.w - 2 * f.m - 40) / 2
    panel_h = 8 * cell_h + (62 if mobile else 74)
    for k, (album, arc) in enumerate(zip(ALBUMS, load(ONE / 'arc_diagnostics.json'))):
        x = f.m + (0 if mobile else (k % 2) * (panel_w + 40))
        y = top + (k if mobile else k // 2) * panel_h
        f.text(x, y + 10, f"{album['album']} · {album['artist']}", 12 if mobile else 14, weight=700)
        n = len(arc['profiles'])
        w = (panel_w - label_w) / n
        for t, theme in enumerate(arc['themes']):
            cy = y + 20 + t * cell_h
            f.text(x, cy + cell_h * .72, THEMES_ES[theme] if es else theme.replace('_', ' '), 10.5 if mobile else 12)
            for s, song in enumerate(arc['profiles']):
                f.rect(x + label_w + s * w, cy, w - 1, cell_h - 1, SCALE[int(song[t])])
        for s in range(n):
            f.text(x + label_w + (s + .5) * w - .5, y + 20 + 8 * cell_h + 13, s + 1, 9 if mobile else 11, MUTED, anchor='middle')
    f.save('album-memory', 'theme-profiles', lang, top + (4 if mobile else 2) * panel_h - 14)


def order_continuity(lang, mobile):
    es = lang == 'es'
    f = Figure('El orden real se confunde con órdenes al azar' if es else 'The real order can’t be told from shuffled ones',
               ('Parecido medio entre canciones vecinas, medido con ocho notas temáticas que puso un modelo. Describe esas notas, no la intención de nadie.' if es else
                'Mean similarity between neighboring songs, from eight theme ratings a model gave. It describes those ratings, not anyone’s intent.'), mobile)
    f.legend([(TEAL, 'Orden del álbum' if es else 'Album order'),
              ('#cfd8d5', ('95\u202f% central de 10.000 órdenes barajados; la raya es su media' if es else 'Central 95% of 10,000 shuffles; the tick is their mean') if not mobile else
               ('95\u202f% central al barajar; raya: su media' if es else 'Central 95% of shuffles; tick: their mean'))])
    low, high, row_h, top = .5, .9, 46 if mobile else 50, f.y
    x0, x1 = (f.m + 8, f.w - f.m - 8) if mobile else (230, f.w - 60)
    X = lambda v: x0 + (x1 - x0) * (v - low) / (high - low)
    for t in (.5, .6, .7, .8, .9):
        f.line(X(t), top, X(t), top + 4 * row_h)
        f.text(X(t), top + 4 * row_h + 15, num(t, lang, 1), 10.5 if mobile else 12, MUTED, anchor='middle')
    for i, (album, arc) in enumerate(zip(ALBUMS, load(ONE / 'arc_diagnostics.json'))):
        y = top + row_h * i + (30 if mobile else 25)
        f.text(f.m, y - 14 if mobile else y + 5, album['album'], 11.5 if mobile else 14, weight=700)
        f.line(X(arc['shuffled_p025']), y, X(arc['shuffled_p975']), y, '#cfd8d5', 10, cap='round')
        f.line(X(arc['shuffled_mean']), y - 7, X(arc['shuffled_mean']), y + 7, MUTED, 2)
        v = arc['canonical_adjacent_cosine']
        f.dot(X(v), y, 6.5, TEAL, stroke=PAPER)
        f.text(X(v), y - 12, num(v, lang, 3), 10.5 if mobile else 12, TEAL, 700, 'middle')
    f.save('album-memory', 'order-continuity', lang, top + 4 * row_h + 30)


def boxes(f, items, cols, top, size_h, gap_y):
    """Lay numbered boxes out in rows, left to right, and join them with arrows."""
    gap_x = 16 if f.mobile else 40
    w = (f.w - 2 * f.m - (cols - 1) * gap_x) / cols
    spots = []
    for i, (title, text) in enumerate(items):
        x, y = f.m + (i % cols) * (w + gap_x), top + (i // cols) * (size_h + gap_y)
        f.rect(x, y, w, size_h, BOX, EDGE, 6)
        size = 12.5 if f.mobile else 15
        ty = f.block(x + 12, y + size + 9, title, w - 20, size, TEAL, 700)
        f.block(x + 12, ty + 3, text, w - 20, size - 1.5)
        spots.append((x, y, w, size_h))
    for i in range(len(items) - 1):
        (x, y, w, h), (nx, ny, _, _) = spots[i], spots[i + 1]
        if ny == y:
            f.line(x + w + 2, y + h / 2, nx - 2, y + h / 2, MUTED, 1.4, arrow=True)
        elif cols == 1:
            f.line(x + w / 2, y + h + 1, x + w / 2, ny - 2, MUTED, 1.4, arrow=True)
        else:
            mid = (y + h + ny) / 2
            f.path(f'M{x + w / 2:.1f} {y + h + 1:.1f}V{mid:.1f}H{nx + w / 2:.1f}V{ny - 2:.1f}', MUTED, 1.4, arrow=True)
    return spots


def memory_architecture(lang, mobile):
    es = lang == 'es'
    f = Figure('Se guarda todo; al modelo le llega lo que se selecciona' if es else 'Everything is stored; the model gets what is selected',
               ('El experimento tal como se hizo. Las letras completas se quedan en una caché privada.' if es else
                'The experiment as it ran. Full lyrics stay in a private cache.'), mobile)
    items = ([('1. Letras', 'De Genius, en una caché privada.'), ('2. Fichas', 'Un modelo anota cada canción sin saber el título ni el artista.'),
              ('3. Archivo', 'LangGraph guarda todas las fichas, en orden.'), ('4. Selección', 'Aquí actúa la política: todo, tres recientes, resumen o selectiva.'),
              ('5. Respuesta', 'El modelo ve solo lo seleccionado. Cita o se abstiene.'), ('6. Revisión', 'El código comprueba los ID y un juez automático pone las notas.')] if es else
             [('1. Lyrics', 'From Genius, in a private cache.'), ('2. Cards', 'A model annotates each song without the title or the artist.'),
              ('3. Archive', 'LangGraph stores every card, in order.'), ('4. Selection', 'The policy acts here: everything, recent three, summary, or selective.'),
              ('5. Answer', 'The model sees only what was selected. It cites or abstains.'), ('6. Check', 'Code checks the IDs and a judge model gives the scores.')])
    h, gap = (62, 18) if mobile else (104, 34)
    boxes(f, items, 1 if mobile else 3, f.y, h, gap)
    y = f.y + (6 * (h + gap) if mobile else 2 * (h + gap)) - gap + 16
    note = ('MLflow registra cada ejecución: prompts, trazas, tokens y notas.' if es else 'MLflow records every run: prompts, traces, tokens, and scores.')
    f.rect(f.m, y, f.w - 2 * f.m, 44 if mobile else 38, '#ecebf7', '#b9b8dd', 6)
    f.block(f.m + 12, y + (18 if mobile else 24), note, f.w - 2 * f.m - 20, 11.5 if mobile else 14)
    f.save('album-memory', 'memory-architecture', lang, y + (60 if mobile else 60))


# ---------------------------------------------------------------- Part II

def pareto(lang, mobile):
    es = lang == 'es'
    f = Figure('18 de 20 aceptadas: con 2.713 tokens o con 10.336' if es else '18 of 20 accepted: with 2,713 tokens or with 10,336',
               ('Respuestas positivas que aceptó el verificador, un modelo, y tokens medios de la trayectoria completa. Las líneas unen los cinco topes, de 400 a 2.400. Una respuesta por pregunta y configuración.' if es else
                'Positive answers accepted by the verifier, a model, and mean tokens of the whole trajectory. Lines join the five caps, 400 to 2,400. One answer per question and setting.'), mobile)
    names = ('Embeddings', 'TF-IDF', 'Relaciones + fichas') if es else ('Embeddings', 'TF-IDF', 'Relations + cards')
    f.legend([(ORANGE, names[0]), (TEAL, names[1]), (VIOLET, names[2]), (INK, 'Un solo punto' if es else 'Single setting')])
    data = [r for r in rows(TWO / 'policy_means.csv') if r['policy'] != 'adaptive' or r['threshold'] == '3']
    top, h = f.y + 6, 300 if mobile else 380
    x0, x1 = (f.m + 20, f.w - f.m - 14) if mobile else (70, f.w - 60)
    X = lambda v: x0 + (x1 - x0) * v / 11000
    Y = lambda v: top + h * (1 - v / 20)
    for t in (0, 5, 10, 15, 20):
        f.line(x0, Y(t), x1, Y(t))
        f.text(x0 - 6, Y(t) + 4, t, 10.5 if mobile else 12, MUTED, anchor='end')
    for t in (0, 2000, 4000, 6000, 8000, 10000):
        f.text(X(t), top + h + 17, num(t, lang), 10 if mobile else 12, MUTED, anchor='middle')
    f.text((x0 + x1) / 2, top + h + 35, 'Tokens medios de la trayectoria' if es else 'Mean tokens per trajectory', 11 if mobile else 12.5, MUTED, anchor='middle')
    point = lambda r: (X(float(r['mean_total_tokens'])), Y(int(r['supported_answers'])))
    r_ = 4.5 if mobile else 6.5
    for policy, color in (('tfidf', TEAL), ('relational', VIOLET), ('embedding', ORANGE)):
        pts = [point(r) for r in sorted((r for r in data if r['policy'] == policy), key=lambda r: int(r['cap']))]
        f.path('M' + 'L'.join(f'{x:.1f} {y:.1f}' for x, y in pts), color, 1.5, .55)
        for x, y in pts:
            f.dot(x, y, r_, color, stroke=PAPER)
    labels = {'adaptive': ('Adaptive', 'Adaptativa'), 'full': ('All cards', 'Todas las fichas'), 'recent': ('Last three', 'Tres últimas'), 'summary': ('Summary', 'Resumen')}
    size = 10.5 if mobile else 13
    for r in data:
        if r['policy'] in labels:
            x, y = point(r)
            f.dot(x, y, r_, INK, stroke=PAPER)
            if r['policy'] == 'adaptive':
                f.text(x, y + 20, labels['adaptive'][es], size, INK, 700, 'middle')
            else:
                f.text(x + 9, y + (-4 if r['policy'] == 'summary' else 4), labels[r['policy']][es], size)
    best = next(r for r in data if r['policy'] == 'embedding' and r['cap'] == '1600')
    x, y = point(best)
    f.text(x, y - 11, ('Embeddings, tope 1.600' if es else 'Embeddings, 1,600 cap'), size, ORANGE, 700, None if mobile else 'middle')
    f.save('album-memory-v2', 'pareto-frontier', lang, top + h + 50)


def relation_memory(lang, mobile):
    es = lang == 'es'
    f = Figure('Doce relaciones por álbum, escritas antes que las preguntas' if es else 'Twelve relations per album, written before the questions',
               ('Cada arco une dos canciones. Lo propuso un modelo a partir de las fichas; es una hipótesis. La altura no indica confianza.' if es else
                'Each arc joins two songs. A model proposed it from the cards; it’s a hypothesis. Height says nothing about confidence.'), mobile)
    kinds = [('return', TEAL, ('Return', 'Retorno')), ('contrast', ORANGE, ('Contrast', 'Contraste')),
             ('transformation', VIOLET, ('Transformation', 'Transformación')), ('counterpoint', '#a87f12', ('Counterpoint', 'Contrapunto'))]
    colors = {k: c for k, c, _ in kinds}
    f.legend([(c, n[es]) for _, c, n in kinds])
    top = f.y
    w = f.w - 2 * f.m if mobile else (f.w - 2 * f.m - 50) / 2
    arc_h, panel_h = (96, 150) if mobile else (140, 212)
    for k, album in enumerate(ALBUMS):
        x = f.m + (0 if mobile else (k % 2) * (w + 50))
        y = top + (k if mobile else k // 2) * panel_h
        n = len(album['tracks'])
        f.text(x, y + 10, f"{album['album']} · {album['artist']}", 12 if mobile else 14, weight=700)
        base = y + 20 + arc_h
        X = lambda t: x + 8 + (w - 16) * (t - 1) / (n - 1)
        seen = {}
        for e in load(TWO / f"relations-{album['id']}.json"):
            a, b = sorted(int(v[1:3]) for v in e['evidence'])
            seen[a, b] = seen.get((a, b), -1) + 1
            high = (arc_h - 8) * ((b - a) / (n - 1)) ** .6 * (1 - .16 * seen[a, b])
            f.path(f'M{X(a):.1f} {base:.1f}C{X(a):.1f} {base - high * 1.33:.1f} {X(b):.1f} {base - high * 1.33:.1f} {X(b):.1f} {base:.1f}', colors[e['type']], 1.8, .85)
        for t in range(1, n + 1):
            f.dot(X(t), base, 3 if mobile else 4, INK)
            f.text(X(t), base + 16, t, 9.5 if mobile else 11.5, MUTED, anchor='middle')
    f.save('album-memory-v2', 'relation-memory', lang, top + (4 if mobile else 2) * panel_h)


def economics(lang, mobile):
    es = lang == 'es'
    f = Figure('En la adaptativa, decidir si alcanza la evidencia cuesta más que responder' if es else 'In the adaptive memory, judging the evidence costs more than answering',
               ('Tokens medios por trayectoria, de entrada y salida, en 24 preguntas.' if es else 'Mean tokens per trajectory, input and output, over 24 questions.'), mobile)
    data = load(TWO / 'runs.json')
    stages = [('sufficiency', '#d79b6f', ('Is the evidence enough?', '¿Alcanza la evidencia?')), ('answer', TEAL, ('Writing the answer', 'Escribir la respuesta')),
              ('verification', VIOLET, ('Verifying it', 'Verificarla'))]
    f.legend([(c, n[es]) for _, c, n in stages])
    sets = [('full', 100000, ('All cards', 'Todas las fichas')), ('tfidf', 800, ('TF-IDF, 800 cap', 'TF-IDF, tope 800')),
            ('embedding', 1600, ('Embeddings, 1,600 cap', 'Embeddings, tope 1.600')), ('adaptive', 100000, ('Adaptive', 'Adaptativa'))]
    row_h, x0 = (50, f.m) if mobile else (48, 250)
    x1 = f.w - f.m - (46 if mobile else 70)
    shares = {}
    for i, (policy, cap, name) in enumerate(sets):
        group = [r for r in data if r['policy'] == policy and r['cap'] == cap and r['threshold'] == 3]
        assert len(group) == 24
        y, x, total = f.y + i * row_h, x0, 0
        if mobile:
            f.text(f.m, y + 9, name[es], 11.5, weight=700)
            y += 15
        else:
            f.text(f.m, y + 20, name[es], 14, weight=700)
        for stage, color, _ in stages:
            v = sum(sum(r['stages'].get(stage, {}).get(k, 0) for k in ('input_tokens', 'output_tokens')) for r in group) / 24
            shares[policy, stage] = v
            wide = (x1 - x0) * v / 10400
            f.rect(x, y, wide, 22 if mobile else 28, color)
            if wide > (34 if mobile else 48):
                f.text(x + wide / 2, y + (15 if mobile else 19), num(v, lang), 10.5 if mobile else 12.5, '#ffffff' if stage != 'sufficiency' else INK, 700, 'middle')
            x, total = x + wide, total + v
        f.text(x + 7, y + (15 if mobile else 19), num(total, lang), 11 if mobile else 13.5, weight=700)
    f.save('album-memory-v2', 'trajectory-economics', lang, f.y + 4 * row_h + 4)
    return shares


TASKS = [('local', ('Adjacent songs', 'Vecinas')), ('distant', ('Distant songs', 'Distantes')), ('transformation', ('Transformation', 'Transformación')),
         ('contradiction', ('Contradiction', 'Contradicción')), ('multi_hop', ('Three songs', 'Tres canciones')), ('abstention', ('No support *', 'Sin respaldo *'))]


def tasks(lang, mobile):
    es = lang == 'es'
    f = Figure('En las contradicciones, más de cinco veces los tokens y dos aceptadas menos' if es else 'On contradictions, over five times the tokens and two fewer accepted',
               ('Cuatro preguntas por celda, una por álbum. * En las preguntas sin respaldo se cuentan las abstenciones correctas; en las demás, las respuestas que aceptó el verificador.' if es else
                'Four questions per cell, one per album. * For questions with no support, correct refusals; for the rest, answers the verifier accepted.'), mobile)
    sets = [('Full', ('All cards', 'Todas')), ('Embedding 1600', ('Emb. 1,600', 'Emb. 1.600')), ('Relational 2400', ('Rel. 2,400', 'Rel. 2.400')), ('Adaptive t3', ('Adaptive', 'Adaptativa'))]
    table = {(r['setting'], r['task']): r for r in rows(TWO / 'revision_task_table.csv')}
    label_w = 104 if mobile else 140
    w = f.w - 2 * f.m if mobile else (f.w - 2 * f.m - 40) / 2
    cell, row_h = (w - label_w) / 4, 34 if mobile else 44
    top = f.y
    for p, title in enumerate(('Aceptadas, de cuatro', 'Tokens medios por trayectoria') if es else ('Accepted, out of four', 'Mean tokens per trajectory')):
        x = f.m + (0 if mobile else p * (w + 40))
        y = top + (p * (6 * row_h + 62) if mobile else 0)
        f.text(x, y + 10, title, 12.5 if mobile else 15, weight=700)
        for j, (_, name) in enumerate(sets):
            f.text(x + label_w + (j + .5) * cell, y + 30, name[es], 9.5 if mobile else 12, MUTED, anchor='middle')
        for i, (task, name) in enumerate(TASKS):
            cy = y + 38 + i * row_h
            f.text(x, cy + row_h * .6, name[es], 11 if mobile else 13)
            for j, (setting, _) in enumerate(sets):
                r = table[setting, task]
                n, cost = int(r['accepted']), float(r['mean_trajectory_tokens'])
                if p == 0:
                    fill, dark, s = ['#f0ece0', '#d5e8e2', '#8fcbc2', '#3c9f94', '#00665d'][n], n > 2, f'{n}/4'
                else:
                    level = sum(cost > t for t in (3000, 5000, 9000, 14000))
                    fill, dark, s = ['#f3ebe0', '#ecd6c0', '#dda77e', '#c87440', '#96410f'][level], level > 2, num(cost, lang)
                f.rect(x + label_w + j * cell, cy, cell - 2, row_h - 2, fill)
                f.text(x + label_w + (j + .5) * cell - 1, cy + row_h * .6, s, 11.5 if mobile else 14, '#ffffff' if dark else INK, 700, 'middle')
    f.save('album-memory-v2', 'task-acceptance-tokens', lang, top + ((2 * (6 * row_h + 62) - 14) if mobile else 6 * row_h + 56))


def conversation(lang, mobile):
    es = lang == 'es'
    f = Figure('Cuatro turnos aceptados más, con 2,73 veces los tokens' if es else 'Four more accepted turns, for 2.73 times the tokens',
               ('Cuatro conversaciones de cuatro turnos por política. No se probó ninguna con embeddings.' if es else
                'Four conversations of four turns per policy. None was run with embeddings.'), mobile)
    data = load(TWO / 'sessions.json')
    top, names = f.y, {'full': ('Full context', 'Contexto completo'), 'adaptive': ('Adaptive', 'Adaptativa')}
    w = f.w - 2 * f.m if mobile else (f.w - 2 * f.m - 60) / 2
    label_w = 112 if mobile else 140
    for p, title in enumerate(('Turnos aceptados, de 16', 'Tokens medios por turno') if es else ('Accepted turns, out of 16', 'Mean tokens per turn')):
        x = f.m + (0 if mobile else p * (w + 60))
        y = top + (p * 104 if mobile else 0)
        f.text(x, y + 10, title, 12.5 if mobile else 15, weight=700)
        for i, policy in enumerate(names):
            group = [r for r in data if r['policy'] == policy]
            assert len(group) == 16
            v = (sum(r['metrics']['supported'] for r in group), sum(r['metrics']['input_tokens'] + r['metrics']['output_tokens'] for r in group) / 16)[p]
            cy, bar = y + 22 + i * (32 if mobile else 42), (w - label_w - 48) * v / (16, 9000)[p]
            f.text(x, cy + (16 if mobile else 20), names[policy][es], 11.5 if mobile else 13.5)
            f.rect(x + label_w, cy, bar, 24 if mobile else 30, GREY if policy == 'full' else TEAL)
            f.text(x + label_w + bar + 7, cy + (16 if mobile else 20), num(v, lang), 12 if mobile else 14, weight=700)
    f.save('album-memory-v2', 'conversation-tradeoff', lang, top + (200 if mobile else 124))


# ---------------------------------------------------------------- MLflow essay

def release_loop(lang, mobile):
    es = lang == 'es'
    f = Figure('De un fallo observado a una publicación, y de vuelta' if es else 'From an observed failure to a release, and back',
               ('Flujo propuesto. El paso 4 decide si el candidato sigue adelante.' if es else 'A proposed workflow. Step 4 decides whether the candidate goes on.'), mobile)
    items = ([('1. Observar un fallo', 'Traza con entradas, contexto y acciones.'), ('2. Revisar el caso', 'Anotar qué se esperaba y guardar la evidencia.'), ('3. Registrar un candidato', 'El diff del prompt y su versión.'),
              ('4. Evaluar el cambio', 'Qué empeoró y qué restricciones se violan.'), ('5. Publicar', 'Configuración fija y vuelta atrás lista.'), ('6. Vigilar', 'Muestrear trazas y revisar fallos nuevos.')] if es else
             [('1. Observe a failure', 'A trace with inputs, context, and actions.'), ('2. Review the case', 'Note what was expected and keep the evidence.'), ('3. Register a candidate', 'The prompt diff and its version.'),
              ('4. Evaluate the change', 'What got worse, and which constraints break.'), ('5. Release', 'Fixed configuration, with rollback ready.'), ('6. Monitor', 'Sample traces and review new failures.')])
    h, gap = (60, 18) if mobile else (96, 40)
    if mobile:
        f.w -= 24
    spots = boxes(f, items, 1 if mobile else 3, f.y, h, gap)
    if mobile:
        f.w += 24
    x, y, w, bh = spots[-1]
    fx, fy, fw, _ = spots[0]
    if mobile:
        f.path(f'M{x + w + 2:.1f} {y + bh / 2:.1f}H{f.w - 10}V{fy + bh / 2:.1f}H{fx + fw + 3:.1f}', MUTED, 1.4, dash='5 4', arrow=True)
        end = y + bh + 16
    else:
        f.path(f'M{x + w / 2:.1f} {y + bh + 1:.1f}V{y + bh + 24:.1f}H{f.m - 14}V{fy + bh / 2:.1f}H{fx - 3:.1f}', MUTED, 1.4, dash='5 4', arrow=True)
        f.text(f.w / 2, y + bh + 42, 'Un fallo nuevo empieza otra vuelta' if es else 'A new failure starts another round', 12.5, MUTED, anchor='middle')
        end = y + bh + 58
    f.save('mlflow-2026', 'prompt-release-loop', lang, end)


def paired(lang, mobile):
    es = lang == 'es'
    f = Figure('El promedio sube dos puntos y ocho casos empeoran' if es else 'The average gains two points and eight cases get worse',
               ('Ejemplo inventado: 100 casos, los mismos para las dos versiones. De 80 aciertos a 82.' if es else 'A made-up example: 100 cases, the same for both versions. From 80 right to 82.'), mobile)
    data = [(72, GREY, ('Right in both', 'Bien en las dos')), (10, TEAL, ('Fixed by the candidate', 'Los arregla el candidato')),
            (8, ORANGE, ('Broken by the candidate', 'Los rompe el candidato')), (10, '#c9d2cf', ('Wrong in both', 'Mal en las dos'))]
    row_h, x0 = (44, f.m) if mobile else (46, 260)
    for i, (v, color, name) in enumerate(data):
        y = f.y + i * row_h
        if mobile:
            f.text(f.m, y + 9, name[es], 11.5)
            y += 15
        else:
            f.text(f.m, y + 20, name[es], 14)
        wide = (f.w - f.m - 50 - x0) * v / 72
        f.rect(x0, y, wide, 20 if mobile else 28, color)
        f.text(x0 + wide + 8, y + (15 if mobile else 20), v, 12.5 if mobile else 15, weight=700)
    f.save('mlflow-2026', 'paired-regressions', lang, f.y + 4 * row_h + 6)


def gcp(lang, mobile):
    es = lang == 'es'
    f = Figure('El servidor de MLflow en Google Cloud' if es else 'The MLflow server on Google Cloud',
               ('Arquitectura de referencia; no se desplegó. Las llamadas al modelo van directas.' if es else 'Reference architecture; it wasn’t deployed. Model calls go direct.'), mobile)
    gap_x = 20 if mobile else 120
    w = (f.w - 2 * f.m - gap_x) / 2
    h, gap_y = (84, 46) if mobile else (84, 56)
    left, right = f.m, f.m + w + gap_x
    Y = [f.y + i * (h + gap_y) for i in range(3)]
    cells = ([(left, 0, 'Agente', 'Cloud Run, GKE o un runtime gestionado'), (right, 0, 'CI y evaluación', 'Casos revisados y comprobaciones'),
              (left, 1, 'Gemini', 'Genera las respuestas'), (right, 1, 'Servidor de MLflow', 'Registro de prompts, evaluaciones y trazas'),
              (left, 2, 'Cloud SQL', 'PostgreSQL: metadatos'), (right, 2, 'Cloud Storage', 'Bucket privado: artefactos y spans')] if es else
             [(left, 0, 'Agent', 'Cloud Run, GKE, or a managed runtime'), (right, 0, 'CI and evaluation', 'Reviewed cases and checks'),
              (left, 1, 'Gemini', 'Generates the answers'), (right, 1, 'MLflow server', 'Prompt registry, evaluations, and traces'),
              (left, 2, 'Cloud SQL', 'PostgreSQL: metadata'), (right, 2, 'Cloud Storage', 'Private bucket: artifacts and spans')])
    size = 12.5 if mobile else 15
    for x, r, title, text in cells:
        f.rect(x, Y[r], w, h, BOX, EDGE, 6)
        ty = f.block(x + 11, Y[r] + size + 9, title, w - 18, size, TEAL, 700)
        f.block(x + 11, ty + 3, text, w - 18, size - 1.5)
    small, cl, cr = 10.5 if mobile else 12.5, left + w * .3, right + w * .62
    f.line(cl, Y[0] + h + 1, cl, Y[1] - 2, MUTED, 1.4, arrow=True)
    f.text(cl - 6, Y[0] + h + gap_y / 2 + 4, 'inferencia' if es else 'inference', small, MUTED, anchor='end')
    f.line(left + w * .85, Y[0] + h + 1, right + w * .2, Y[1] - 2, MUTED, 1.4, arrow=True)
    f.text((left + w * .85 + right + w * .2) / 2 - (16 if mobile else 30), Y[0] + h + gap_y / 2 + (12 if mobile else 14), 'trazas' if es else 'traces', small, MUTED, anchor='end')
    f.line(cr, Y[0] + h + 1, cr, Y[1] - 2, MUTED, 1.4, arrow=True)
    f.text(cr + 6, Y[0] + h + gap_y / 2 + 4, 'resultados' if es else 'results', small, MUTED)
    f.line(right + w * .2, Y[1] + h + 1, left + w * .85, Y[2] - 2, MUTED, 1.4, arrow=True)
    f.line(cr, Y[1] + h + 1, cr, Y[2] - 2, MUTED, 1.4, arrow=True)
    f.save('mlflow-2026', 'gcp-architecture', lang, Y[2] + h + 18)


if __name__ == '__main__':
    for lang in ('en', 'es'):
        for mobile in (False, True):
            for draw in (tokens_coverage, theme_profiles, order_continuity, memory_architecture, pareto, relation_memory,
                         economics, tasks, conversation, release_loop, paired, gcp):
                out = draw(lang, mobile)
                if out and lang == 'en' and not mobile:
                    print({k: round(v) for k, v in out.items()})
