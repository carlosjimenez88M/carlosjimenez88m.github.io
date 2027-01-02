"""Versiones para teléfono de las figuras anchas del estudio del miedo (español e inglés).

Lee los mismos agregados públicos que visualize_story.py (results/story-v3) y reutiliza sus
categorías, colores, cálculos y traducciones: aquí solo cambia la composición. No necesita letras.
Escribe `<figura>-mobile.svg` junto a cada original; el shortcode `figure` la sirve hasta 600 px.

Uso: python research/fear-lyrics/story/mobile_figures.py
"""
from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import visualize_story as V  # noqa: E402

W, M = 390, 16                      # ancho del lienzo y margen
IW = W - 2 * M                      # ancho útil
BODY, SMALL = 13, 12                # tamaños de letra; nada baja de SMALL
INK, INK2, GRID, AXIS, SURFACE = V.INK, V.INK2, V.GRID, V.AXIS, V.SURFACE
NOTE = '#6b6963'                    # más oscuro que V.MUTED: la nota se lee a tamaño pequeño
NNBSP, MINUS = '\u202f', '\u2212'
_measure, _font = TextToPath(), FontProperties(family='DejaVu Sans')


# ------------------------------------------------------------------ idioma, números y texto

def en() -> bool:
    return V.OUT_LANG == 'en'


def L(es: str, english: str) -> str:
    return english if en() else es


def tr(text: str) -> str:
    return V.tr(text).replace('\n', ' ')


def dec(text: str) -> str:
    return text.replace('-', MINUS) if en() else text.replace('-', MINUS).replace('.', ',')


def pct(v: float) -> str:
    return f'{v:.0%}' if en() else f'{v:.0%}'.replace('%', NNBSP + '%')


def width(text: str, size: float, bold: bool = False) -> float:
    """Ancho aproximado en Helvetica o Arial: DejaVu Sans es cerca de un 13 % más ancha."""
    return _measure.get_text_width_height_descent(text, _font, False)[0] * size / _font.get_size() * (.95 if bold else .885)


def wrap(text: str, size: float, room: float, bold: bool = False) -> list[str]:
    lines, line = [], ''
    for word in text.split(' '):
        trial = f'{line} {word}'.strip()
        if line and width(trial, size, bold) > room:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line]


def ink_on(color: str) -> str:
    r, g, b = to_rgb(color)
    return INK if .299 * r + .587 * g + .114 * b > .55 else '#ffffff'


# ------------------------------------------------------------------ lienzo

class Canvas:
    def __init__(self, title: str, subtitle: str, desc: str):
        self.title, self.desc, self.out, self.y = title, desc, [], 12.0
        self.para(title, 19, INK, bold=True, lead=1.24)
        self.y += 5
        self.para(subtitle, BODY, INK2)

    def text(self, x, y, s, size=BODY, color=INK, anchor='start', bold=False, halo=False, italic=False):
        extra = ' font-weight="700"' if bold else ''
        extra += ' font-style="italic"' if italic else ''
        extra += f' text-anchor="{anchor}"' if anchor != 'start' else ''
        extra += f' stroke="{SURFACE}" stroke-width="3" stroke-linejoin="round" paint-order="stroke"' if halo else ''
        self.out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}"{extra}>{escape(s)}</text>')

    def para(self, s, size=BODY, color=INK2, bold=False, lead=1.34):
        for line in wrap(s, size, IW, bold):
            self.y += size * lead
            self.text(M, self.y, line, size, color, bold=bold)

    def heading(self, s, gap=30):
        self.y += gap
        for i, line in enumerate(wrap(s, 14.5, IW, True)):
            self.y += 19 if i else 0
            self.text(M, self.y, line, 14.5, INK, bold=True)

    def rect(self, x, y, w, h, color, stroke=None):
        s = f' stroke="{stroke}" stroke-width="1"' if stroke else ''
        self.out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{color}"{s}/>')

    def line(self, x1, y1, x2, y2, color=GRID, w=1.0, cap=False):
        c = ' stroke-linecap="round"' if cap else ''
        self.out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{w}"{c}/>')

    def dot(self, x, y, r, color, stroke=None, sw=1.2):
        s = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ''
        self.out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}"{s}/>')

    def cloud(self, pts, size, color, alpha):
        """Una nube de puntos como un solo trazo de extremos redondos: pesa mucho menos que mil círculos."""
        d = ''.join(f'M{x:.1f} {y:.1f}h0' for x, y in pts)
        self.out.append(f'<path d="{d}" stroke="{color}" stroke-opacity="{alpha}" stroke-width="{size}" stroke-linecap="round" fill="none"/>')

    def legend(self, items, shape='rect', gap=18):
        """Leyenda que salta de línea cuando la siguiente entrada no cabe."""
        x = M
        self.y += 20
        for label, color in items:
            need = 17 + width(label, 12.5)
            if x > M and x + need > W - M:
                x, self.y = M, self.y + 20
            if shape == 'rect':
                self.rect(x, self.y - 10, 11, 11, color, AXIS if color == SURFACE else None)
            else:
                self.dot(x + 5.5, self.y - 4.5, 5, color)
            self.text(x + 17, self.y, label, 12.5, INK2)
            x += need + gap

    def note(self, s):
        self.y += 14
        self.para(s, SMALL, NOTE)

    def save(self, name):
        h = round(self.y + 16)
        out = (V.FIG / 'en' if en() else V.FIG) / f'{name}-mobile.svg'
        out.write_text('\n'.join([
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" role="img" aria-labelledby="title description" xml:lang="{V.OUT_LANG}">',
            f'<title id="title">{escape(self.title)}</title>', f'<desc id="description">{escape(self.desc)}</desc>',
            '<g font-family="\'Helvetica Neue\', Helvetica, Arial, sans-serif">',
            f'<rect width="{W}" height="{h}" fill="{SURFACE}"/>', *self.out, '</g>', '</svg>', '']), encoding='utf-8')


def label_points(c: Canvas, pts, all_pts, box, size=SMALL, color=INK, clear=4.2, tries=60):
    """Rotula puntos de una dispersión densa. Evita tapar otros rótulos o puntos y que un rótulo quede más
    cerca de un punto ajeno que del suyo; prueba varios órdenes, se queda con el mejor y traza guías."""
    x0, y0, x1, y1 = box

    def gap(b, q):
        return np.hypot(max(b[0] - q[0], 0, q[0] - b[2]), max(b[1] - q[1], 0, q[1] - b[3]))

    def crosses(p, q, o, r):
        """¿Pasa el segmento p–q a menos de r del punto o?"""
        d = np.subtract(q, p)
        u = np.clip(np.dot(np.subtract(o, p), d) / max(np.dot(d, d), 1e-9), 0, 1)
        return np.hypot(*(np.add(p, u * d) - o)) < r

    options = []
    for px, py, s in pts:
        w, found = width(s, size), []
        others = [q for q in all_pts if np.hypot(q[0] - px, q[1] - py) > .01]
        for dy in range(-63, 64, 3):
            for left in [px + d for d in (8, 16, 26, 38)] + [px - w - d for d in (8, 16, 26, 38)] + [px - w * f for f in (.15, .35, .5, .65, .85)]:
                b = (left, py + dy - size * .5, left + w, py + dy + size * .5)
                if b[0] < x0 or b[2] > x1 or b[1] < y0 or b[3] > y1 or gap(b, (px, py)) < 6:
                    continue
                end = (min(max(px, b[0]), b[2]), min(max(py, b[1] + 1), b[3] - 1))
                own, near = gap(b, (px, py)), min(gap(b, q) for q in others)
                cost = 80 * sum(gap(b, q) < clear for q in others) + own * 1.1 + (25 if near < own else 0)
                cost += 60 * sum(crosses((px, py), end, q, 6) for q in others) if own > 9 else 0
                found.append((cost, b, end, own))
        options.append(((px, py), s, sorted(found, key=lambda f: f[0])[:160]))
    rng, best = np.random.default_rng(0), None
    for _ in range(tries):
        total, placed = 0, []
        for i in rng.permutation(len(options)):
            p, s, found = options[i]
            pick = None
            for cost, b, end, own in found:
                if pick and cost >= pick[0]:
                    break
                extra = sum(500 for _, _, o, *_ in placed if b[0] - 6 < o[2] and o[0] - 6 < b[2] and b[1] - 2 < o[3] and o[1] - 2 < b[3])
                extra += sum(200 for q, _, o, e, g in placed if (g > 9 and any(crosses(q, e, (x, (b[1] + b[3]) / 2), 7) for x in np.linspace(b[0], b[2], 9)))
                             or (own > 9 and any(crosses(p, end, (x, (o[1] + o[3]) / 2), 7) for x in np.linspace(o[0], o[2], 9))))
                if pick is None or cost + extra < pick[0]:
                    pick = (cost + extra, b, end, own)
            total += pick[0]
            placed.append((p, s, *pick[1:]))
        if best is None or total < best[0]:
            best = (total, placed)
    for p, s, b, end, own in best[1]:
        if own > 9:
            c.line(*p, *end, NOTE, .9)
        c.text(b[0], b[3] - size * .14, s, size, color, halo=True)


def stacked(c: Canvas, data: pd.DataFrame, spec, labels, min_label):
    """Barras apiladas al 100 %, con el período encima de cada barra."""
    for (_, row), label in zip(data.iterrows(), labels):
        c.y += 24
        c.text(M, c.y, label, BODY, INK)
        c.y += 6
        left = 0.0
        for col, _, color in spec:
            v = row[col]
            if v <= 0:
                continue
            c.rect(M + left * IW + .6, c.y, v * IW - 1.2, 25, color)
            if v >= min_label:
                c.text(M + (left + v / 2) * IW, c.y + 17, pct(v), 12.5, ink_on(color), 'middle')
            left += v
        c.y += 25
    c.line(M, c.y + 7, W - M, c.y + 7, AXIS)
    for t, anchor in [(0, 'start'), (.25, 'middle'), (.5, 'middle'), (.75, 'middle'), (1, 'end')]:
        c.line(M + t * IW, c.y + 7, M + t * IW, c.y + 11, AXIS)
        c.text(M + t * IW, c.y + 24, '0' if t == 0 else pct(t), SMALL, INK2, anchor)
    c.y += 24


def zoned(table):
    fear = table[table.fear_weight > 0].copy()
    fear['zone'] = fear.apply(V.zone_of, axis=1)
    return fear


# ------------------------------------------------------------------ 1. línea de tiempo

def locus_timeline(table):
    fear = table[table.fear_weight > 0].copy()
    cols = [f'threat_locus:{k}' for k, _, _ in V.LOCI]
    fear = fear[fear[cols].max(axis=1) > 0]
    fear['main_locus'] = fear[cols].idxmax(axis=1).str.split(':').str[1]
    c = Canvas(tr('Del afuera al adentro: dónde sitúa cada canción la amenaza'),
               L(f'{len(fear)} de 120 canciones tienen miedo explícito o implícito. Cada grupo es un lugar de la amenaza según dos '
                 'lecturas anonimizadas, de afuera a adentro.',
                 f'{len(fear)} of 120 songs carry explicit or implied fear. Each group is a place where the threat sits, according to two '
                 'anonymized readings, from outside to inside.'),
               L('Línea de tiempo de 1980 a 2026 con las 56 canciones con miedo ubicadas en seis grupos según el lugar de la amenaza, de la '
                 'sociedad a la propia mente.',
                 "Timeline from 1980 to 2026 with the 56 fear songs placed in six groups according to where the threat sits, from society to "
                 "one's own mind."))
    c.y += 24
    c.dot(M + 5, c.y - 4.5, 5, INK2)
    c.text(M + 17, c.y, tr('Ambas lecturas coinciden'), 12.5, INK2)
    c.y += 20
    c.dot(M + 5, c.y - 4.5, 4.3, SURFACE, INK2, 1.8)
    c.text(M + 17, c.y, tr('Una sola lectura ve miedo, o difiere el lugar'), 12.5, INK2)

    X = lambda year: M + 8 + (year - 1980) / 46 * (IW - 16)  # noqa: E731
    ticks = [1980, 1990, 2000, 2010, 2020, 2026]

    def axis():
        for t in ticks:
            c.text(X(t), c.y, str(t), SMALL, INK2, 'middle')
    c.y += 32
    axis()
    c.y += 7
    top, grid_at = c.y, len(c.out)
    c.y += 2
    c.text(M, c.y + 15, '↓ ' + tr('afuera'), SMALL, NOTE, italic=True)
    c.y += 12
    for k, label, color in V.LOCI:
        sub = fear[fear.main_locus == k].sort_values('year')
        c.y += 26
        c.rect(M, c.y - 15, IW, 21, SURFACE)
        c.dot(M + 6, c.y - 4.5, 6, color)
        c.text(M + 18, c.y, f'{tr(label)} ({len(sub)})', 14, INK, bold=True)
        c.y += 5
        lanes: list[list[tuple[float, float]]] = []
        for _, r in sub.iterrows():
            x, w = X(r.year), width(r.title, 12.5)
            right, left = (x - 7, x + 10 + w), (x - 10 - w, x + 7)
            sides = [s for s in (right, left) if s[0] >= M - 2 and s[1] <= W - M + 4]
            for n in range(99):
                if n == len(lanes):
                    lanes.append([])
                side = next((s for s in sides if all(s[1] + 5 < o[0] or s[0] - 5 > o[1] for o in lanes[n])), None)
                if side:
                    break
            lanes[n].append(side)
            y = c.y + 12 + n * 20
            agreed = r.fear_weight == 1 and r[f'threat_locus:{k}'] == 1
            if agreed:
                c.dot(x, y, 5, color)
            else:
                c.dot(x, y, 4.3, SURFACE, color, 2)
            c.text(x + 9 if side is right else x - 9, y + 4.5, r.title, 12.5, INK, 'start' if side is right else 'end', halo=True)
        c.y += len(lanes) * 20 + 4
    c.text(M, c.y + 15, '↑ ' + tr('adentro'), SMALL, NOTE, italic=True)
    c.y += 22
    body, c.out = c.out[grid_at:], c.out[:grid_at]
    for p in V.PERIODS[1:]:
        c.line(X(p - .5), top, X(p - .5), c.y, GRID)
    c.out += body
    c.y += 15
    axis()
    c.note(L('Año de primera edición de la grabación. Corpus: 12 EN + 12 ES por período, selección intencional; 2020–26 parcial. '
             'La altura dentro de un grupo no mide intensidad.',
             "Year of the recording's first release. Corpus: 12 EN + 12 ES per period, purposive selection; 2020–26 partial. "
             'Height within a group does not measure intensity.'))
    c.save('fear-locus-timeline')


# ------------------------------------------------------------------ 2. composición por período

def locus_periods(table):
    fear = table[table.fear_weight > 0].copy()
    loc = V.balanced_shares(fear, [f'threat_locus:{k}' for k, _, _ in V.LOCI])
    for name, members, _ in V.RESP_GROUPS:
        fear[name] = fear[[f'response:{m}' for m in members]].sum(axis=1)
    resp = V.balanced_shares(fear, [g for g, _, _ in V.RESP_GROUPS])
    c = Canvas(tr('La amenaza se acerca: de la calle a la pareja, y de la pareja a la propia mente'),
               tr('Composición de las canciones con miedo en cada período. Igual peso por idioma; votos fraccionales de dos lecturas.'),
               L('Barras apiladas por período: dónde está la amenaza y, debajo, cómo responde la voz en las canciones con miedo.',
                 'Stacked bars by period: where the threat is and, below, how the voice responds in fear songs.'))
    labels = [f'{V.PLAB[p]} · ' + dec(f'{n:g}') + L(' canciones', ' songs') for p, n in zip(V.PERIODS, loc.songs)]
    for data, spec, title in [(loc, [(f'threat_locus:{k}', l, col) for k, l, col in V.LOCI], '¿Dónde está la amenaza?'),
                              (resp, [(g, g, col) for g, _, col in V.RESP_GROUPS], '¿Cómo responde la voz?')]:
        c.heading(tr(title), 34)
        c.y += 2
        c.legend([(tr(l), col) for _, l, col in spec])
        c.y += 4
        stacked(c, data, spec, labels, .09)
    c.note(tr('Una canción con dos lecturas distintas aporta mitad y mitad. «Canciones»: suma de presencia de miedo '
              '(1 = ambas lecturas lo ven; 0,5 = una).') +
           L(' Los segmentos de menos del 9\u202f% van sin cifra.', ' Segments under 9% carry no figure.'))
    c.save('fear-locus-periods')


# ------------------------------------------------------------------ 3. brújula

def whisker(c: Canvas, means, column, title, left_label, right_label):
    c.heading(tr(title), 34)
    x0, x1 = M + 66, W - M - 8
    X = lambda v: x0 + (v + 1.35) / 2.7 * (x1 - x0)  # noqa: E731
    top = c.y + 10
    at = lambda i: top + 24 + i * 36  # noqa: E731
    c.line(X(0), top, X(0), at(4) + 16, AXIS)
    for i, p in enumerate(V.PERIODS):
        sel = means[(means.column == column) & (means.period == p)].set_index('language')
        m, y = sel.loc['both'], at(i)
        c.text(M, y + 4.5, V.PLAB[p], BODY, INK)
        c.line(X(m.lo90), y, X(m.hi90), y, V.PCOL[p], 2.6, cap=True)
        c.dot(X(m['mean']), y, 6, V.PCOL[p], SURFACE, 1.5)
        for lang in ('en', 'es'):
            if lang in sel.index:
                x = X(sel.loc[lang, 'mean'])
                if lang == 'en':
                    c.dot(x, y - 12, 3.3, SURFACE, INK2, 1.3)
                else:
                    c.rect(x - 3, y - 15, 6, 6, SURFACE, INK2)
    base = at(4) + 16
    c.line(x0, base, x1, base, AXIS)
    for v, t in [(-1, f'{MINUS}1 {left_label}'), (0, '0'), (1, f'+1 {right_label}')]:
        c.line(X(v), base, X(v), base + 4, AXIS)
        c.text(min(X(v), W - M - width(t, SMALL) / 2), base + 18, t, SMALL, INK2, 'middle')
    c.y = base + 18


def compass(table, means):
    fear = zoned(table)
    c = Canvas(tr('La brújula del miedo, medida por los embeddings'),
               tr('Cada letra proyectada sobre dos ejes construidos con frases ancla bilingües. Los ejes no ven las etiquetas de los '
                  'lectores; el color sí.'),
               L('Dispersión de las 56 canciones con miedo en dos ejes semánticos, coloreadas por el lugar de la amenaza y, debajo, medias '
                 'por período con intervalos.',
                 'Scatter of the 56 fear songs on two semantic axes, colored by where the threat sits and, below, period means with intervals.'))
    c.heading(tr('Cada canción con miedo; color = lugar de la amenaza según los lectores'))
    c.y += 2
    c.legend([(f'{tr(label)} ({(fear.zone == z).sum()})', color) for z, _, color, label in V.ZONE], 'dot')
    c.y += 24
    c.text(M, c.y, L('↑ enfrentar, decidir', '↑ confront, decide'), 12.5, INK2)
    x0, x1, top = M + 34, W - M, c.y + 10
    base = top + 470
    X = lambda v: x0 + (v + 2.25) / 4.9 * (x1 - x0)  # noqa: E731
    Y = lambda v: top + (1.55 - v) / 3.25 * (base - top)  # noqa: E731
    c.line(x0, Y(0), x1, Y(0)); c.line(X(0), top, X(0), base)
    c.line(x0, top, x0, base, AXIS); c.line(x0, base, x1, base, AXIS)
    for v in (-1.5, -1, -.5, 0, .5, 1, 1.5):
        c.line(x0 - 4, Y(v), x0, Y(v), AXIS)
        c.text(x0 - 7, Y(v) + 4, dec(f'{v:.1f}'), SMALL, INK2, 'end')
    for v in (-2, -1, 0, 1, 2):
        c.line(X(v), base, X(v), base + 4, AXIS)
        c.text(X(v), base + 17, dec(str(v)), SMALL, INK2, 'middle')
    pts = [(X(r.interiorizacion_fear), Y(r.agencia_all)) for r in fear.itertuples()]
    lab = fear[fear.title.isin(V.COMPASS_LABELS)]
    at = len(c.out)
    for z, _, color, _ in V.ZONE:
        for r in fear[fear.zone == z].itertuples():
            c.dot(X(r.interiorizacion_fear), Y(r.agencia_all), 4.3, color, SURFACE, 1)
    dots, c.out = c.out[at:], c.out[:at]
    label_points(c, [(X(r.interiorizacion_fear), Y(r.agencia_all), f'{r.title} ’{str(r.year)[2:]}') for r in lab.itertuples()],
                 pts, (x0 + 3, top, x1 + 2, base - 2))
    c.out += dots
    c.y = base + 36
    c.text(x0, c.y, L('↓ huir, suplicar, rendirse', '↓ flee, plead, give up'), 12.5, INK2)
    c.y += 20
    c.text(x0, c.y, L('← la amenaza está afuera', '← the threat is outside'), 12.5, INK2)
    c.text(x1, c.y, L('está adentro →', 'it is inside →'), 12.5, INK2, 'end')
    whisker(c, means, 'interiorizacion_fear', 'Media por período: ¿afuera o adentro?', L('afuera', 'outside'), L('adentro', 'inside'))
    whisker(c, means, 'agencia_all', 'Media por período: ¿huir o enfrentar?', L('huir', 'flee'), L('enfrentar', 'confront'))
    c.y += 28
    x = M
    for kind, label in [('mean', L(f'Media, IC 90{NNBSP}%', 'Mean, 90% CI')), ('en', tr('Inglés')), ('es', tr('Español'))]:
        if kind == 'mean':
            c.line(x, c.y - 4.5, x + 20, c.y - 4.5, V.PCOL[2000], 2.6, cap=True)
            c.dot(x + 10, c.y - 4.5, 5.5, V.PCOL[2000], SURFACE, 1.5)
            x += 27
        elif kind == 'en':
            c.dot(x + 4, c.y - 4.5, 3.3, SURFACE, INK2, 1.3)
            x += 13
        else:
            c.rect(x + 1, c.y - 7.5, 6, 6, SURFACE, INK2)
            x += 13
        c.text(x, c.y, label, 12.5, INK2)
        x += width(label, 12.5) + 20
    c.note(tr('E5 large instruct con instrucción de miedo; dirección de idioma retirada. Horizontal: pasajes de miedo; vertical: toda la '
              'letra. Unidades: desviaciones estándar sobre los 1.137 bloques.'))
    c.save('fear-compass')


# ------------------------------------------------------------------ 4. idioma en la geometría

def fit(points: pd.DataFrame, x0, y0, w, h):
    """Escala igual en los dos ejes: en un UMAP solo cuentan las cercanías, y no conviene deformarlas.
    Devuelve la conversión a coordenadas del lienzo y el alto que ocupa de verdad."""
    lo, hi = points[['x', 'y']].min(), points[['x', 'y']].max()
    s = min(w / (hi.x - lo.x), h / (hi.y - lo.y))
    ox = x0 + (w - s * (hi.x - lo.x)) / 2
    return lambda x, y: (ox + s * (x - lo.x), y0 + s * (hi.y - y)), s * (hi.y - lo.y)


def language(maps, neighbors):
    share = neighbors.set_index(['encoder', 'variant']).same_language_neighbors
    c = Canvas(tr('Lo primero que un embedding ve en una letra es el idioma'),
               tr('UMAP de los 1.137 bloques, coloreados por idioma. Retirar la media de cada idioma libera la geometría para el contenido.'),
               L('Tres proyecciones UMAP de los mismos bloques, una debajo de otra: con E5 small y E5 large aparecen dos islas por idioma; al '
                 'retirar la media de cada idioma se mezclan. Al final, barras con los vecinos del mismo idioma.',
                 "Three UMAP projections of the same blocks, one below another: with E5 small and E5 large two islands appear by language; "
                 "removing each language's mean mixes them. At the end, bars with the same-language neighbors."))
    c.y += 2
    c.legend([(tr(V.LANG[l][0]), V.LANG[l][1]) for l in V.LANG], 'dot')
    for enc, var, title in [('e5_small', 'raw', 'E5 small, sin corregir'), ('e5_large_fear', 'raw', 'E5 large + instrucción'),
                            ('e5_large_fear', 'centered', 'E5 large + instrucción, sin la media de cada idioma')]:
        m = maps[(maps.encoder == enc) & (maps.variant == var)]
        c.heading(tr(title), 32)
        c.y += 19
        c.text(M, c.y, pct(share[enc, var]) + L(' de los vecinos comparten idioma', ' of neighbors share the language'), BODY, INK2)
        to, h = fit(m, M + 4, c.y + 14, IW - 8, 250)
        for lang in ('en', 'es'):
            s = m[m.language == lang]
            c.cloud([to(x, y) for x, y in zip(s.x, s.y)], 3.4, V.LANG[lang][1], .55)
        c.y += 14 + h
    c.heading(tr('Vecinos del mismo idioma'), 36)
    bars = [('minilm', 'raw', 'MiniLM'), ('e5_small', 'raw', 'E5 small'), ('e5_large_plain', 'raw', 'E5 large'),
            ('e5_large_fear', 'raw', 'E5 large + instrucción'), ('e5_large_fear', 'anchor_projected', '− dirección de idioma'),
            ('e5_large_fear', 'centered', '− media de cada idioma')]
    x0 = M + 150
    full = W - M - 42 - x0
    c.y += 20
    c.text(x0 + full / 2, c.y, tr('azar') + f' ({pct(.5)})', SMALL, INK2, 'middle')
    top = c.y + 5
    for i, (e, v, label) in enumerate(bars):
        y = top + 4 + i * 27
        c.text(M, y + 14, tr(label), 12.5, INK)
        c.rect(x0, y, share[e, v] * full, 18, V.SLOTS[0])
        c.text(x0 + share[e, v] * full + 6, y + 14, pct(share[e, v]), 12.5, INK)
    base = top + 4 + 6 * 27
    c.line(x0 + full / 2, top, x0 + full / 2, base, INK, 1.2)
    c.line(x0, base, x0 + full, base, AXIS)
    for t in (0, .5, 1):
        c.text(x0 + t * full, base + 16, '0' if t == 0 else pct(t), SMALL, INK2, 'middle')
    c.y = base + 16
    c.note(tr('UMAP solo para inspección; las medidas se calculan en el espacio original. Vecinos: centroides de canción, coseno, k = 5.'))
    c.save('fear-language-geometry')


# ------------------------------------------------------------------ 5. mapa libre frente a pregunta

def map_vs_question(maps, table, knn, auc):
    m, fear = maps[maps.variant == 'fear_blocks_centered'], zoned(table)
    k = knn[(knn.encoder == 'e5_large_fear') & (knn.variant == 'centered')].iloc[0]
    c = Canvas(tr('El mapa libre no responde la pregunta; un eje sí'),
               L('Los mismos pasajes de miedo, sin la señal de idioma. Arriba: UMAP, vecindarios sin pregunta. Abajo: proyección sobre el '
                 'eje afuera–adentro.',
                 'The same fear passages, without the language signal. Top: UMAP, neighborhoods with no question. Bottom: projection onto '
                 'the outside–inside axis.'),
               L(f'Arriba: UMAP de {len(m)} pasajes de miedo coloreados por el lugar de la amenaza, mezclados. Abajo: las canciones sobre el '
                 'eje afuera-adentro, ordenadas por zona.',
                 f'Top: UMAP of {len(m)} fear passages colored by where the threat sits, mixed. Bottom: the songs on the outside-inside axis, '
                 'ordered by zone.'))
    c.y += 2
    c.legend([(tr(label), color) for _, _, color, label in V.ZONE], 'dot')
    c.heading(L(f'UMAP de {len(m)} pasajes de miedo (color: lectores)', f'UMAP of {len(m)} fear passages (color: readers)'))
    top = c.y + 16
    to, h = fit(m, M + 4, top, IW - 8, 360)
    for z, _, color, _ in V.ZONE:
        s = m[m.zone == z]
        c.cloud([to(x, y) for x, y in zip(s.x, s.y)], 5.4, color, .75)
    cent = m.groupby('song_id')[['x', 'y']].median().join(table[['title']])
    show = cent[cent.title.isin(['Thriller', 'Crawling', 'Ansiedad', 'Matador', 'Malo', 'Anti-Hero', 'Sunday Bloody Sunday', 'bury a friend',
                                 'La Puerta Violeta', "Somebody's Watching Me", 'Hurt', 'A Dios Le Pido'])]
    # el rótulo nombra el centro de los pasajes de la canción, no un punto: va centrado ahí y solo se aparta de otros rótulos
    boxes = []
    for r in show.sort_values('y', ascending=False).itertuples():
        x, y = to(r.x, r.y)
        w = width(r.title, 12.5, True)
        x = min(max(x, M + w / 2), W - M - w / 2)
        for dy in sorted(range(-45, 46, 3), key=abs):
            b = (x - w / 2 - 3, y + dy - 7, x + w / 2 + 3, y + dy + 7)
            if not any(b[0] < o[2] and o[0] < b[2] and b[1] < o[3] and o[1] < b[3] for o in boxes):
                break
        boxes.append(b)
        c.text(x, y + dy + 4.5, r.title, 12.5, INK, 'middle', bold=True, halo=True)
    c.y = top + h + 8
    c.para(L('Cada título está junto al centro de los pasajes de esa canción.', "Each title sits near the center of that song's passages."), SMALL, INK2)

    c.heading(tr('Cada canción sobre el eje «¿dónde está la amenaza?»'), 34)
    x0, x1 = M + 6, W - M - 6
    X = lambda v: x0 + (v + 2.15) / 4.7 * (x1 - x0)  # noqa: E731
    top, grid_at, rng = c.y + 8, len(c.out), np.random.default_rng(3)
    for i, (z, _, color, label) in enumerate(V.ZONE):
        s = fear[fear.zone == z]
        jitter = rng.uniform(-.18, .18, len(s))
        c.y += 28
        med = s.interiorizacion_fear.median()
        c.text(M, c.y, f'{tr(label).split(":")[0]} ({len(s)})', 13.5, INK, bold=True)
        mid = c.y + 40
        c.text(X(med), c.y + 14, L('mediana ', 'median ') + dec(f'{med:+.2f}'), SMALL, INK, 'middle', halo=True)
        for x, j in zip(s.interiorizacion_fear, jitter):
            c.dot(X(x), mid + j * 85, 4.8, color, SURFACE, 1.1)
        c.line(X(med), mid - 21, X(med), mid + 19, INK, 2)
        c.y = mid + 18
    base = c.y + 10
    c.out.insert(grid_at, f'<line x1="{X(0):.1f}" y1="{top:.1f}" x2="{X(0):.1f}" y2="{base:.1f}" stroke="{GRID}" stroke-width="1"/>')
    c.line(x0, base, x1, base, AXIS)
    for v in (-2, -1, 0, 1, 2):
        c.line(X(v), base, X(v), base + 4, AXIS)
        c.text(X(v), base + 17, dec(str(v)), SMALL, INK2, 'middle')
    c.y = base + 36
    c.text(M, c.y, L('← afuera', '← outside'), 12.5, INK2)
    c.text(W / 2, c.y, L('desviaciones estándar', 'standard deviations'), 12.5, INK2, 'middle')
    c.text(W - M, c.y, L('adentro →', 'inside →'), 12.5, INK2, 'end')
    acc, base_rate = pct(k.knn10_zone_accuracy), pct(k.majority_baseline)
    c.note(L(f'kNN (k = 10, validación agrupada por canción) acierta la zona en {acc} de los pasajes, por debajo de asignar siempre «afuera» '
             f'({base_rate}). El eje separa canciones «adentro» de «afuera» con AUC {dec(f"{auc:.2f}")}.',
             f'kNN (k = 10, song-grouped validation) gets the zone right for {acc} of passages, below always guessing "outside" '
             f'({base_rate}). The axis separates "inside" from "outside" songs with AUC {auc:.2f}.'))
    c.save('fear-map-vs-question')


# ------------------------------------------------------------------ 6. arcos

def arcs(table, traj, readings):
    fear = table[table.fear_weight > 0]
    t = traj.merge(readings[['song_id', 'reader', 'arc_shape']], on=['song_id', 'reader'])
    t = t[t.song_id.isin(fear.index)]
    c = Canvas(tr('El arco argumental: del miedo que crece al miedo que se atraviesa'),
               tr('Arriba: cómo se mueve cada forma, con los estados por bloque de los lectores (amenaza −2 … control +2) en diez puntos de la letra.'),
               L('Trayectorias medianas de seis formas de arco y, debajo, su composición por período.',
                 'Median trajectories of six arc shapes and, below, their composition by period.'))
    left, gap = M + 56, 18
    pw = (W - M - left - gap) / 2
    for i, (arc, name, color) in enumerate(V.ARCS):
        col = i % 2
        if col == 0:
            row_y = c.y + 30
            c.y = row_y + 148
        x0 = left + col * (pw + gap)
        s = t[t.arc_shape == arc][[f't{j}' for j in range(10)]].astype(float)
        tone = INK2 if color in ('#c3c2b7', '#ebeae4') else color
        c.text(x0, row_y, tr(name), 13.5, INK, bold=True)
        c.text(x0, row_y + 16, f'{len(s)} ' + L('lecturas', 'readings'), 12.5, INK2)
        top, h = row_y + 26, 94
        X = lambda j: x0 + j / 9 * pw  # noqa: E731
        Y = lambda v: top + (2.2 - v) / 4.4 * h  # noqa: E731
        c.line(x0, Y(0), x0 + pw, Y(0), AXIS)
        lo, hi, med = s.quantile(.25), s.quantile(.75), s.median()
        band = [(X(j), Y(v)) for j, v in enumerate(hi)] + [(X(j), Y(v)) for j, v in reversed(list(enumerate(lo)))]
        c.out.append(f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in band)}" fill="{tone}" fill-opacity=".16"/>')
        c.out.append(f'<polyline points="{" ".join(f"{X(j):.1f},{Y(v):.1f}" for j, v in enumerate(med))}" fill="none" stroke="{tone}" '
                     'stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>')
        c.line(x0, top + h, x0 + pw, top + h, AXIS)
        c.text(x0, top + h + 15, tr('inicio'), SMALL, INK2)
        c.text(x0 + pw, top + h + 15, tr('final'), SMALL, INK2, 'end')
        if col == 0:
            for v, word in [(2, 'control'), (0, 'neutro'), (-2, 'amenaza')]:
                c.text(left - 6, Y(v) + 4, tr(word), SMALL, INK2, 'end')
    c.heading(tr('Forma del arco entre las canciones con miedo, por período'), 32)
    c.y += 2
    c.legend([(tr(n), col) for _, n, col in V.ARCS])
    c.y += 4
    shares = V.balanced_shares(fear, [f'arc_shape:{a}' for a, _, _ in V.ARCS])
    stacked(c, shares, [(f'arc_shape:{a}', n, col) for a, n, col in V.ARCS], [V.PLAB[p] for p in V.PERIODS], .08)
    c.note(tr('Banda: rango intercuartílico de las lecturas; línea: mediana. Abajo: igual peso por idioma, votos fraccionales.') +
           L(' Los segmentos de menos del 8\u202f% van sin cifra.', ' Segments under 8% carry no figure.'))
    c.save('fear-arcs')


# ------------------------------------------------------------------ 7. tiras narrativas

# El mismo corte que el BoundaryNorm del original. Ojo: con ese corte «cuidado» y «celebración» (1)
# caen en el azul medio, y «desafío» (1,5) comparte el azul oscuro con «agencia» (2).
STATE_EDGES = [-1.75, -1.25, -.25, .25, .75, 1.25]
STATE_NAMES = {
    'threat': ('amenaza', 'threat'), 'fear': ('miedo', 'fear'), 'avoidance': ('evitación', 'avoidance'), 'plea': ('súplica', 'plea'),
    'loss': ('pérdida', 'loss'), 'confession': ('confesión', 'confession'), 'reflection': ('reflexión', 'reflection'),
    'desire': ('deseo', 'desire'), 'care': ('cuidado', 'care'), 'celebration': ('celebración', 'celebration'),
    'defiance': ('desafío', 'defiance'), 'agency': ('agencia', 'agency')}


def state_color(state) -> str:
    score = V.STATE_SCORE.get(state)
    return SURFACE if score is None else V.DIVERGING[int(np.searchsorted(STATE_EDGES, score, side='right'))]


def story_strips(table, states, readings, picks):
    names = {a: tr(n) for a, n, _ in V.ARCS}
    c = Canvas(tr('Cómo se mueve una canción: el estado de la voz, bloque a bloque'),
               L('Cada canción son dos tiras, una por lectura anonimizada, en el orden de la letra (estribillos repetidos incluidos). Encima '
                 'de las tiras: forma del arco.',
                 'Each song holds two strips, one per anonymized reading, in lyric order (repeated choruses included). Above the strips: arc shape.'),
               L('Tiras de colores para doce canciones de 1982 a 2022 que muestran el estado de la voz bloque a bloque según dos lecturas.',
                 'Colored strips for twelve songs from 1982 to 2022 showing the state of the voice block by block according to two readings.'))
    keys = []
    for color in V.DIVERGING:
        words = [n[1 if en() else 0] for s, n in STATE_NAMES.items() if state_color(s) == color]
        keys.append((', '.join(words), color))
    c.y += 2
    c.legend(keys + [(L('sin estado (relleno)', 'no state (filler)'), SURFACE)])

    def axis():
        for t, label, anchor in [(0, 'inicio de la letra', 'start'), (.5, 'mitad', 'middle'), (1, 'final', 'end')]:
            c.text(M + t * IW, c.y, tr(label), SMALL, INK2, anchor)
    c.y += 32
    axis()
    c.y -= 4
    for sid in picks:
        s, st = table.loc[sid], states[states.song_id == sid]
        c.y += 27
        head = f'{s.year} · {s.title}'
        c.text(M, c.y, head, 13.5, INK, bold=True)
        c.text(W - M, c.y, s.artist, 12, NOTE, 'end')
        shapes = readings[readings.song_id == sid].arc_shape
        c.y += 16
        c.text(M, c.y, names.get(shapes.iloc[0], '—') if shapes.nunique() == 1 else ' / '.join(names.get(a, a) for a in shapes), 12.5, INK2)
        c.y += 6
        for reader in sorted(st.reader.unique()):
            d = st[st.reader == reader].sort_values('position')
            w = IW / len(d)
            for b in d.itertuples():
                color = state_color(b.state)
                inset = .5 if color == SURFACE else 0
                c.rect(M + b.position * w + .5 + inset, c.y + inset, w - 1 - 2 * inset, 14 - 2 * inset, color, AXIS if inset else None)
            c.y += 15.5
    c.y += 15
    axis()
    c.note(L('Estados de los lectores sin textos de la letra. Los bloques de una canción tienen todos el mismo ancho: no mide su duración en el audio.',
             "Readers' states, without lyric text. All blocks of a song have the same width: it does not measure duration in the audio."))
    c.save('fear-story-strips')


# ------------------------------------------------------------------ 8. subtemas

def subtopics(markers, auc):
    rows = [m for m in V.MARKERS if m[0] in markers.index]
    cmap = LinearSegmentedColormap.from_list('seq', ['#f4f8fd', '#9ec5f4', '#3987e5', '#184f95', '#0d366b'])
    c = Canvas(tr('Los subtemas del miedo: de la guerra y la calle a la salud mental'),
               tr('Porcentaje de canciones con miedo cuyo contexto incluye el subtema (lectores; multietiqueta). Filas agrupadas: afuera, '
                  'cerca, adentro.'),
               L('Mapa de calor de once subtemas del miedo por período y, a la derecha de cada fila, una barra con el AUC de los embeddings '
                 'para reconocer ese subtema.',
                 "Heatmap of eleven fear subtopics by period and, to the right of each row, a bar with the embeddings' AUC for recognizing "
                 'that subtopic.'))
    cell, x2 = 47, M + 5 * 47 + 20
    X = lambda v: x2 + (v - .5) / .5 * (W - M - 31 - x2)  # noqa: E731
    c.y += 26
    top = c.y
    question = wrap(tr('¿Lo reconoce una pregunta al espacio de embeddings?'), 12.5, W - M - x2, True)
    for i, line in enumerate(question):
        c.text(x2, top + i * 16, line, 12.5, INK, bold=True)
    left = wrap(L('Canciones con miedo de cada período que incluyen el subtema', 'Fear songs in each period that include the subtopic'), 12.5, 215, True)
    for i, line in enumerate(left):
        c.text(M, top + i * 16, line, 12.5, INK, bold=True)
    c.y = top + (max(len(question), len(left)) - 1) * 16 + 24
    head = c.y
    for j, p in enumerate(V.PERIODS):
        c.text(M + (j + .5) * cell, head, f'{p}–', SMALL, INK2, 'middle')
        c.text(M + (j + .5) * cell, head + 14, V.PLAB[p].split('–')[1], SMALL, INK2, 'middle')
    c.text(x2, head, L('AUC · 0,5 = azar', 'AUC · 0.5 = chance'), SMALL, INK2)
    c.y = head + 16
    groups = {0: L('Afuera', 'Outside'), 5: L('Cerca', 'Near'), 9: L('Adentro', 'Inside')}
    for i, (key, label, concept) in enumerate(rows):
        if i in groups:
            c.y += 24 if i else 16
            c.text(M, c.y, groups[i], 12.5, NOTE, italic=True)
            c.line(M + width(groups[i], 12.5) + 8, c.y - 4, W - M, c.y - 4, GRID)
        c.y += 21
        c.text(M, c.y, tr(label), BODY, INK)
        c.y += 6
        for j, p in enumerate(V.PERIODS):
            v = markers.loc[key, str(p)]
            c.rect(M + j * cell, c.y, cell - 1.5, 25, to_hex(cmap(v / .6)))
            c.text(M + (j + .5) * cell - .7, c.y + 17, '·' if v == 0 else pct(v), 12.5,
                   '#ffffff' if v > .33 else (NOTE if v == 0 else INK), 'middle')
        a = float(auc.get(concept, np.nan))
        if abs(X(a) - X(.5)) > .4:
            c.rect(min(X(.5), X(a)), c.y + 5, abs(X(a) - X(.5)), 15, V.SLOTS[0] if a >= .7 else '#c3c2b7')
        c.line(X(.5), c.y - 1, X(.5), c.y + 26, INK2)
        c.text(X(max(a, .5)) + 5, c.y + 17, dec(f'{a:.2f}'), 12.5, INK)
        c.y += 25
    c.line(X(.5), c.y + 8, X(1), c.y + 8, AXIS)
    for v, t in [(.5, '0.5'), (.75, '0.75'), (1, '1')]:
        c.line(X(v), c.y + 8, X(v), c.y + 12, AXIS)
        c.text(X(v), c.y + 25, dec(t), SMALL, INK2, 'middle')
    c.text(M, c.y + 25, L('· = ninguna canción', '· = no songs'), SMALL, INK2)
    c.y += 25
    c.note(tr('Igual peso por idioma; votos fraccionales. AUC: similitud de los pasajes de miedo con un concepto-ancla, frente a la etiqueta de '
              'los lectores; en azul, AUC ≥ 0,7.'))
    c.save('fear-subtopics-context')


# ------------------------------------------------------------------ 9. qué protege la voz

def values(data):
    c = Canvas(tr('Qué protege la voz cuando tiene miedo'),
               tr('Valor en juego según las paráfrasis de los lectores, codificado con reglas explícitas; una canción puede proteger varias cosas.'),
               L('Seis paneles de barras con el valor en juego por período: estar a salvo, la vida de otros, el vínculo amoroso, el propio yo, '
                 'dignidad, sanar.',
                 "Six bar panels with the value at stake by period: staying safe, others' lives, the love bond, the self, dignity, healing."))
    gap = 20
    pw = (IW - gap) / 2
    step, h = pw / 5, 105
    for i, name in enumerate(V.VALUE_ORDER):
        x0 = M + (i % 2) * (pw + gap)
        if i % 2 == 0:
            row_y = c.y + 32
            lines = max(len(wrap(tr(n), 13.5, pw, True)) for n in V.VALUE_ORDER[i:i + 2])
            base = row_y + (lines - 1) * 17 + 22 + h
            c.y = base + 17
        for j, line in enumerate(wrap(tr(name), 13.5, pw, True)):
            c.text(x0, row_y + j * 17, line, 13.5, INK, bold=True)
        for j, p in enumerate(V.PERIODS):
            v = float(data.loc[name, str(p)])
            x = x0 + (j + .5) * step
            if v > 0:
                c.rect(x - step * .36, base - v / .75 * h, step * .72, v / .75 * h, V.PCOL[p])
            c.text(x, base - v / .75 * h - 5, pct(v) if v > 0 else '0', SMALL, INK, 'middle')
            c.text(x, base + 16, ['80s', '90s', '00s', '10s', '20s'][j], SMALL, INK2, 'middle')
        c.line(x0, base, x0 + pw, base, AXIS)
    c.note(tr('Proporción de canciones con miedo por período, igual peso por idioma. 2020–26 reúne 6,5 canciones: sus barras son frágiles.') +
           L(' Los seis paneles comparten escala.', ' All six panels share one scale.'))
    c.save('fear-values')


def main():
    table, readings = V.load()
    read = lambda name, **kw: pd.read_csv(V.RES / f'{name}.csv', **kw)  # noqa: E731
    maps, av, cv = read('umap_maps'), read('axis_validation'), read('concept_validation')
    axis_auc = float(av[(av.encoder == 'e5_large_fear') & (av.axis == 'interiorizacion')].auc.iloc[0])
    picks = json.loads((V.RES / 'story_strip_picks.json').read_text())
    for lang in ('es', 'en'):
        V.OUT_LANG = lang
        locus_timeline(table)
        locus_periods(table)
        compass(table, read('period_means'))
        language(maps, read('language_neighbors'))
        map_vs_question(maps, table, read('knn_zone_check'), axis_auc)
        arcs(table, read('arc_trajectories_readers'), readings)
        story_strips(table, read('block_states'), readings, picks)
        subtopics(read('context_markers_by_period', index_col=0), cv[cv.encoder == 'e5_large_fear'].set_index('concept').auc)
        values(read('values_by_period', index_col=0))


if __name__ == '__main__':
    main()
