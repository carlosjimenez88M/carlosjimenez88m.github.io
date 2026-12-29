"""Static SVG figures for the album-level arc analysis (desktop + mobile).

Reads only arc-development.json. Palette validated with the dataviz validator
(light surface, all pairs): reader Mini #008f83 (circle), reader Haiku #c25e22
(square). Reader identity is always doubled by marker shape and a direct label.
Text widths are measured with matplotlib's DejaVu Sans, wider than the
system-ui faces used at display time, so wrapping is conservative.
"""
from pathlib import Path
import html
import json

from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.font_manager import FontProperties

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / 'arc-development.json').read_text())
OUT = HERE / 'specialist_figures'

PAPER = '#fbfaf6'
INK = '#24343a'
MUTED = '#52666e'
GRID = '#dfe5e2'
BAND = '#c9d2cf'
ERA_FILL = ['#f3f1ea', '#fbfaf6', '#eef3f1']
MINI = '#008f83'
HAIKU = '#c25e22'
READER_COLOR = {'Mini': MINI, 'Haiku': HAIKU}
FONT = 'system-ui, -apple-system, &quot;Segoe UI&quot;, Helvetica, Arial, sans-serif'
YEARS = [1998, 2000, 2002, 2005, 2007, 2013, 2017, 2023]
SHORT = {1998: 'Debut', 2000: 'Rated R', 2002: 'Songs for the Deaf', 2005: 'Lullabies', 2007: 'Era Vulgaris',
         2013: '…Like Clockwork', 2017: 'Villains', 2023: 'In Times New Roman'}
_R = RendererAgg(1600, 1600, 72)


def width_of(text, size, weight='normal'):
    w, _, _ = _R.get_text_width_height_descent(text, FontProperties(family='DejaVu Sans', size=size, weight=weight), ismath=False)
    return w


def wrap(text, width, size, weight='normal'):
    lines, cur = [], ''
    for word in text.split():
        trial = (cur + ' ' + word).strip()
        if cur and width_of(trial, size, weight) > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


LANG = 'es'  # set to 'en' by publish_english_figures.py
ERA_EN = {'temprana': 'early', 'media': 'middle', 'tardía': 'late'}


def L(es, en):
    return en if LANG == 'en' else es


def dec(text):
    return text.replace('.', ',') if LANG == 'es' else text


def pct(x):
    return f'{round(100 * x):d} %' if LANG == 'es' else f'{round(100 * x):d}%'


class Svg:
    def __init__(self, width):
        self.w = width
        self.items = []

    def text(self, x, y, s, size=13, weight='normal', color=INK, anchor='start', italic=False):
        style = ' font-style="italic"' if italic else ''
        self.items.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{700 if weight == "bold" else 400}" '
                          f'fill="{color}" text-anchor="{anchor}"{style}>{html.escape(s)}</text>')

    def block(self, x, y, s, width, size=13, weight='normal', color=INK, lead=1.38):
        for line in wrap(s, width, size, weight):
            self.text(x, y + size, line, size, weight, color)
            y += size * lead
        return y

    def line(self, x0, y0, x1, y1, color=GRID, width=1, dash=None, cap='butt'):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        self.items.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{color}" '
                          f'stroke-width="{width}" stroke-linecap="{cap}"{d}/>')

    def rect(self, x, y, w, h, fill, rx=0, stroke='none', opacity=1):
        self.items.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
                          f'stroke="{stroke}" fill-opacity="{opacity}"/>')

    def polyline(self, pts, color, width=2):
        p = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
        self.items.append(f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="{width}" '
                          f'stroke-linejoin="round" stroke-linecap="round"/>')

    def marker(self, x, y, reader, filled=True, r=5.5, half=False):
        color = READER_COLOR.get(reader, INK)
        fill = color if filled else PAPER
        if reader == 'Haiku':
            self.items.append(f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r:.1f}" height="{2 * r:.1f}" rx="1.5" '
                              f'fill="{fill}" stroke="{PAPER}" stroke-width="2" paint-order="stroke"/>')
            if not filled:
                self.items.append(f'<rect x="{x - r + 1:.1f}" y="{y - r + 1:.1f}" width="{2 * r - 2:.1f}" height="{2 * r - 2:.1f}" '
                                  f'rx="1" fill="{PAPER}" stroke="{color}" stroke-width="2"/>')
        else:
            self.items.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r + 1:.1f}" fill="{PAPER}"/>')
            self.items.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r - (1 if not filled else 0):.1f}" fill="{fill}" '
                              f'stroke="{color}" stroke-width="{2 if not filled else 0}"/>')
        if half:
            self.items.append(f'<path d="M{x:.1f},{y - r + 1:.1f} A{r - 1:.1f},{r - 1:.1f} 0 0 1 {x:.1f},{y + r - 1:.1f} Z" fill="{color}"/>')

    def dot(self, x, y, r, fill, stroke=None, opacity=1):
        s = f' stroke="{stroke}" stroke-width="2"' if stroke else ''
        self.items.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" fill-opacity="{opacity}"{s}/>')

    def save(self, name, height, title, desc):
        OUT.mkdir(parents=True, exist_ok=True)
        body = '\n'.join(self.items)
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {height:.0f}" role="img" '
               f'aria-labelledby="title description">\n<title id="title">{html.escape(title)}</title>\n'
               f'<desc id="description">{html.escape(desc)}</desc>\n<g font-family="{FONT}">\n'
               f'<rect x="0" y="0" width="{self.w}" height="{height:.0f}" fill="{PAPER}"/>\n{body}\n</g>\n</svg>\n')
        (OUT / f'{name}.svg').write_text(svg)


def header(svg, pad, title, subtitle, mobile):
    y = svg.block(pad, 14, title, svg.w - 2 * pad, size=21 if mobile else 26, weight='bold', lead=1.25)
    y = svg.block(pad, y + 4, subtitle, svg.w - 2 * pad, size=12.5 if mobile else 14, color=MUTED)
    return y + 14


def legend_readers(svg, x, y, extra=None, size=12):
    for reader, label in (('Mini', 'Mini (gpt-5.4-mini)'), ('Haiku', 'Haiku (claude-haiku-4-5)')):
        svg.marker(x + 6, y - 4, reader)
        svg.text(x + 17, y, label, size, color=MUTED)
        x += 26 + width_of(label, size)
    if extra:
        svg.rect(x, y - 11, 9, 14, BAND, rx=3)
        svg.text(x + 15, y, extra, size, color=MUTED)
    return y


def footer(svg, pad, y, note, mobile):
    y = svg.block(pad, y + 6, note, svg.w - 2 * pad, size=11 if mobile else 12, color=MUTED)
    return y + 14


# ---------------------------------------------------------------- figure 1
def form_by_album(mobile):
    form = DATA['form_by_album']
    W = 380 if mobile else 1080
    pad = 16 if mobile else 30
    svg = Svg(W)
    y = header(svg, pad, L('La letra se alarga y deja de repetirse', 'Lyrics grow longer and stop repeating'),
               L('Cada punto es una letra; la barra marca la mediana del disco. Villains interrumpe la tendencia: '
                 'vuelve a repetir líneas con letras más largas.',
                 'Each dot is a lyric; the bar marks the album median. Villains breaks the trend: '
                 'it repeats lines again while its lyrics are the longest.'), mobile)
    panels = [(L('Palabras por letra', 'Words per lyric'), 'words', [0, 500], [0, 100, 200, 300, 400, 500], lambda v: f'{v:g}'),
              (L('Fracción de líneas repetidas', 'Share of repeated lines'), 'rep', [0, 0.8], [0, 0.2, 0.4, 0.6, 0.8], lambda v: pct(v))]
    words = DATA['form_by_album']
    # Per-song word counts are not in the JSON; rebuild them from the manifest counts only.
    manifest = json.loads((HERE.parent / 'corpus-manifest.json').read_text())
    per = {yr: [t['word_count'] for t in manifest if t['year'] == yr and not t['is_instrumental']] for yr in YEARS}
    ph = 230 if mobile else 300
    pw = W - 2 * pad - 40 if mobile else (W - 2 * pad - 90) / 2
    for i, (ptitle, key, dom, ticks, fmt) in enumerate(panels):
        x0 = pad + 40 if mobile else pad + 44 + i * (pw + 46)
        top = y + (i * (ph + 92) if mobile else 0)
        svg.text(x0 - (40 if mobile else 44), top + 4, ptitle, 14 if mobile else 15, weight='bold')
        top += 22
        sy = lambda v: top + ph - (v - dom[0]) / (dom[1] - dom[0]) * ph
        for t in ticks:
            svg.line(x0, sy(t), x0 + pw, sy(t), GRID)
            svg.text(x0 - 8, sy(t) + 4, fmt(t), 11, color=MUTED, anchor='end')
        step = pw / len(YEARS)
        for j, yr in enumerate(YEARS):
            cx = x0 + step * (j + 0.5)
            vals = per[yr] if key == 'words' else form[j]['repeat_fraction_by_song']
            n = len(vals)
            for k, v in enumerate(sorted(vals)):
                jitter = ((k % 5) - 2) * (step * 0.07)
                svg.dot(cx + jitter, sy(min(v, dom[1])), 3.2, '#5f7c86', opacity=0.55)
            med = form[j]['median_words'] if key == 'words' else form[j]['median_repeat_fraction']
            svg.line(cx - step * 0.32, sy(med), cx + step * 0.32, sy(med), INK, 3, cap='round')
            label = str(yr) if mobile else SHORT[yr]
            if mobile:
                svg.text(cx, top + ph + 16, f'{yr % 100:02d}', 11, color=MUTED, anchor='middle')
            else:
                svg.text(cx, top + ph + 17, str(yr), 11.5, color=INK, anchor='middle')
                for li, part in enumerate(wrap(label, step - 6, 10.5)):
                    svg.text(cx, top + ph + 31 + li * 13, part, 10.5, color=MUTED, anchor='middle')
            if key == 'rep' and yr == 2017:
                svg.text(cx, sy(med) - 12, 'Villains', 11, weight='bold', color=INK, anchor='middle')
        svg.line(x0, top + ph, x0 + pw, top + ph, '#9fb0ab')
    bottom = y + (2 * (ph + 92) - 40 if mobile else ph + 92)
    if mobile:
        svg.text(pad, bottom + 8, L('Años: 98 = 1998 … 23 = 2023.', 'Years: 98 = 1998 … 23 = 2023.'), 11, color=MUTED)
        bottom += 16
    bottom = footer(svg, pad, bottom, L('Fuente: transcripciones LRCLIB, 88 letras; la repetición cuenta líneas cantadas que repiten otra línea de la misma letra.',
                                        'Source: LRCLIB transcriptions, 88 lyrics. Repetition counts sung lines that repeat another line of the same lyric.'), mobile)
    svg.save('form-by-album' + ('-mobile' if mobile else ''), bottom,
             L('La letra se alarga y deja de repetirse', 'Lyrics grow longer and stop repeating'),
             L('Dos paneles por disco: palabras por letra y fracción de líneas repetidas. La mediana de palabras sube de 132 '
               'en 1998 a 243 en 2017 y 218 en 2023; la repetición baja de 0,36 a 0,17, con un repunte a 0,29 en Villains.',
               'Two panels by album: words per lyric and share of repeated lines. Median words rise from 132 in 1998 to 243 '
               'in 2017 and 218 in 2023; repetition falls from 0.36 to 0.17, with a rebound to 0.29 on Villains.'))


# ---------------------------------------------------------------- figure 2
def arcs_by_album(mobile):
    rows = DATA['arc_by_album']
    W = 380 if mobile else 1080
    pad = 16 if mobile else 30
    svg = Svg(W)
    both_either = L('de «ambos» a «al menos uno»', 'from “both” to “at least one”')
    y = header(svg, pad, L('Más canciones con arco en los discos tardíos', 'More songs with an arc on the later albums'),
               L('Porcentaje de letras donde un lector marca al menos un subtema que se intenta, cambia o se revalora '
                 'dentro de la canción, en lugar de mantenerse.',
                 'Share of lyrics in which a reader marks at least one subtopic that is attempted, changed or revalued '
                 'within the song, rather than sustained.'), mobile)
    legend_readers(svg, pad, y + 2, None if mobile else both_either, 11.5 if mobile else 12)
    if mobile:
        y += 18
        svg.rect(pad, y - 9, 9, 14, BAND, rx=3)
        svg.text(pad + 15, y + 2, both_either, 11.5, color=MUTED)
    y += 46
    # Panel A: timeline.
    x0 = pad + 36
    pw = W - x0 - (pad + 44 if mobile else 380)
    ph = 230 if mobile else 290
    top = y
    sy = lambda v: top + ph - v / 0.8 * ph
    step = pw / len(YEARS)
    eras = [(0, 3, 'temprana'), (3, 5, 'media'), (5, 8, 'tardía')]
    for k, (a, b, name) in enumerate(eras):
        svg.rect(x0 + a * step, top - 6, (b - a) * step, ph + 6, ERA_FILL[k])
        svg.text(x0 + (a + b) / 2 * step, top - 12, L(f'etapa {name}', f'{ERA_EN[name]} period'), 11.5, color=MUTED, anchor='middle', italic=True)
    for t in (0, 0.2, 0.4, 0.6, 0.8):
        svg.line(x0, sy(t), x0 + pw, sy(t), GRID)
        svg.text(x0 - 7, sy(t) + 4, pct(t), 11, color=MUTED, anchor='end')
    pts = {'Mini': [], 'Haiku': []}
    for j, r in enumerate(rows):
        cx = x0 + step * (j + 0.5)
        lo, hi = r['both'] / r['n'], r['either'] / r['n']
        svg.rect(cx - 5, sy(hi), 10, max(sy(lo) - sy(hi), 3), BAND, rx=5)
        for reader in pts:
            pts[reader].append((cx + (-4 if reader == 'Mini' else 4), sy(r[reader]['share'])))
        if mobile:
            svg.text(cx, top + ph + 15, f'{r["year"] % 100:02d}', 11, color=MUTED, anchor='middle')
        else:
            svg.text(cx, top + ph + 16, str(r['year']), 11.5, anchor='middle')
            for li, part in enumerate(wrap(SHORT[r['year']], step - 4, 10)):
                svg.text(cx, top + ph + 30 + li * 12, part, 10, color=MUTED, anchor='middle')
            svg.text(cx, top + ph + 58, f'n = {r["n"]}', 10, color=MUTED, anchor='middle')
    for reader, p in pts.items():
        svg.polyline(p, READER_COLOR[reader], 2)
        for x, yy in p:
            svg.marker(x, yy, reader, r=5)
    svg.text(pts['Haiku'][-1][0] + 9, pts['Haiku'][-1][1] - 8, 'Haiku', 12, weight='bold', color=INK)
    svg.text(pts['Mini'][-1][0] + 9, pts['Mini'][-1][1] + 18, 'Mini', 12, weight='bold', color=INK)
    svg.line(x0, top + ph, x0 + pw, top + ph, '#9fb0ab')
    # Panel B: same length tercile, three eras.
    strata = DATA['arc_within_length_terciles']
    if mobile:
        by = top + ph + 52
        bx0, bw = pad, W - 2 * pad
    else:
        by = top - 30
        bx0, bw = W - pad - 330, 330
    svg.text(bx0, by + 4, L('A igual longitud de letra', 'At equal lyric length'), 14, weight='bold')
    svg.block(bx0, by + 10, L('Letras repartidas en tercios por número de palabras; en cada par, Mini a la izquierda y Haiku a la derecha. El aumento se concentra en las letras largas.',
                              'Lyrics split into thirds by word count; in each pair, Mini on the left and Haiku on the right. The increase is concentrated in long lyrics.'),
              bw, 11.5, color=MUTED)
    by += 74
    colw = bw / 3
    bh = 120
    for c, ter in enumerate(('corta', 'media', 'larga')):
        cx0 = bx0 + c * colw
        svg.text(cx0 + colw / 2, by + 2, L(f'letras {ter}s', {'corta': 'short', 'media': 'medium', 'larga': 'long'}[ter] + ' lyrics'), 12, weight='bold', anchor='middle')
        base = by + 14 + bh
        svg.line(cx0 + 6, base, cx0 + colw - 6, base, '#9fb0ab')
        for e, era in enumerate(('temprana', 'media', 'tardía')):
            gx = cx0 + 10 + e * (colw - 20) / 3
            gw = (colw - 20) / 3
            for k, reader in enumerate(('Mini', 'Haiku')):
                cell = strata[reader][f'{era} · {ter}']
                share = cell['arc'] / cell['n'] if cell['n'] else 0
                bwid = gw / 2 - 3
                bx = gx + 1 + k * (gw / 2)
                h = share * bh
                svg.rect(bx, base - max(h, 1.5), bwid, max(h, 1.5), READER_COLOR[reader], rx=2)
                svg.text(bx + bwid / 2, base - max(h, 1.5) - 4, f'{cell["arc"]}', 9.5, color=INK, anchor='middle')
            n = strata['Mini'][f'{era} · {ter}']['n']
            svg.text(gx + gw / 2, base + 13, L(era[:3] + '.', {'temprana': 'early', 'media': 'mid', 'tardía': 'late'}[era]), 9.5, color=MUTED, anchor='middle')
            svg.text(gx + gw / 2, base + 25, f'n={n}', 9.5, color=MUTED, anchor='middle')
    bottom_b = by + 14 + bh + 34
    bottom_a = top + ph + (30 if mobile else 70)
    bottom = max(bottom_a, bottom_b)
    m, h, b = DATA['models']['Mini'], DATA['models']['Haiku'], DATA['models']['Ambos']
    pm, ph_, pb = (dec(f'{x["permutation_within_length_terciles"]["one_sided_p"]:.3f}') for x in (m, h, b))
    note = L('Sobre cada barra, número de letras con arco. Permutando el periodo dentro de cada tercio de longitud: '
             f'p = {pm} (Mini), {ph_} (Haiku) y {pb} (ambos). Si la longitud y la repetición entran como '
             'variables continuas, la tendencia por década se debilita: la forma y el arco cambian juntos. '
             'Periodos elegidos después de ver la serie.',
             'Above each bar, the number of lyrics with an arc. Permuting the period within each length third: '
             f'p = {pm} (Mini), {ph_} (Haiku) and {pb} (both). When length and repetition enter as continuous '
             'variables, the trend per decade weakens: form and arc change together. Periods chosen after seeing the series.')
    bottom = footer(svg, pad, bottom, note, mobile)
    svg.save('arcs-by-album' + ('-mobile' if mobile else ''), bottom,
             L('Más canciones con arco en los discos tardíos', 'More songs with an arc on the later albums'),
             L('Porcentaje de letras con al menos un subtema en desarrollo, por disco y lector, con la franja entre acuerdo y unión, '
               'y la misma comparación por tercios de longitud.',
               'Share of lyrics with at least one developing subtopic, by album and reader, with the band between agreement and union, '
               'and the same comparison by length thirds.'))


# ---------------------------------------------------------------- figure 3
def lanes():
    return [('ST02', L('Amparo ofrecido', 'Offered shelter')), ('ST03', L('Rastros del vínculo', 'Traces of a bond')),
            ('ST05', L('El yo como precio', 'The self as price')),
            ('ST06', L('Remedio sobre el estado interno', 'Remedy for an inner state')),
            (None, L('Arco sin subtema común', 'Arc without a shared subtopic'))]
CHANGED = {'reported_change', 'revaluation'}


def song_lane_entries():
    entries = []
    for s in DATA['songs_with_arc_by_both_readers']:
        shared = sorted(set(s['Mini']) & set(s['Haiku']))
        if not shared:
            entries.append((None, s, 'split'))
            continue
        for st in shared:
            a, b = s['Mini'][st], s['Haiku'][st]
            kind = 'changed' if a in CHANGED and b in CHANGED else ('open' if a == b == 'attempted' else 'split')
            entries.append((st, s, kind))
    return entries


def arc_swimlane(mobile):
    W = 380 if mobile else 1080
    pad = 16 if mobile else 30
    svg = Svg(W)
    LANES = lanes()
    y = header(svg, pad, L('Qué hace el arco, disco por disco', 'What the arc does, album by album'),
               L('Las 14 letras en que ambos lectores ven un arco, ordenadas por subtema compartido. '
                 'Predominan los arcos abiertos: algo se ofrece, se promete o se intenta, sin desenlace establecido.',
                 'The 14 lyrics in which both readers see an arc, arranged by shared subtopic. '
                 'Open arcs dominate: something is offered, promised or attempted, with no established outcome.'), mobile)
    # Legend.
    lx = pad
    items = [('open', L('arco abierto: ambos marcan intento u oferta', 'open arc: both mark an attempt or offer')),
             ('changed', L('cambio afirmado o revaloración', 'asserted change or revaluation')),
             ('split', L('los lectores difieren en el tipo', 'readers differ on the type'))]
    for kind, label in items:
        if mobile:
            pass
        filled = kind == 'changed'
        svg.dot(lx + 6, y - 4, 5.5 if filled else 4.5, INK if filled else PAPER, None if filled else INK)
        if kind == 'split':
            svg.dot(lx + 6, y - 4, 4.5, PAPER, INK)
            svg.items.append(f'<path d="M{lx + 6:.1f},{y - 8.5:.1f} A4.5,4.5 0 0 1 {lx + 6:.1f},{y + 0.5:.1f} Z" fill="{INK}"/>')
        svg.text(lx + 16, y, label, 11.5 if mobile else 12, color=MUTED)
        if mobile:
            y += 18
        else:
            lx += 34 + width_of(label, 12)
    y += 24
    entries = song_lane_entries()
    if mobile:
        # One block per album, songs listed with lane name.
        for yr in YEARS:
            here = [e for e in entries if e[1]['year'] == yr]
            svg.text(pad, y + 12, f'{yr} · {SHORT[yr]}', 13, weight='bold')
            y += 20
            if not here:
                svg.text(pad + 14, y + 10, L('ningún acuerdo de arco', 'no shared arc'), 11.5, color=MUTED, italic=True)
                y += 22
            for st, s, kind in here:
                lane = dict(LANES)[st]
                filled = kind == 'changed'
                svg.dot(pad + 6, y + 6, 5 if filled else 4.5, INK if filled else PAPER, None if filled else INK)
                if kind == 'split':
                    svg.items.append(f'<path d="M{pad + 6:.1f},{y + 1.5:.1f} A4.5,4.5 0 0 1 {pad + 6:.1f},{y + 10.5:.1f} Z" fill="{INK}"/>')
                svg.text(pad + 18, y + 10, s['title'], 12.5, weight='bold')
                svg.text(pad + 18, y + 25, lane, 11, color=MUTED)
                y += 34
            svg.line(pad, y, W - pad, y, GRID)
            y += 8
        bottom = y
    else:
        lab_w = 170
        x0 = pad + lab_w
        colw = (W - pad - x0) / len(YEARS)
        for j, yr in enumerate(YEARS):
            cx = x0 + colw * j
            if j >= 5:
                svg.rect(cx, y - 4, colw, 10, '#eef3f1')
            svg.text(cx + colw / 2, y + 12, str(yr), 12, weight='bold', anchor='middle')
            svg.text(cx + colw / 2, y + 26, SHORT[yr], 10, color=MUTED, anchor='middle') if width_of(SHORT[yr], 10) < colw - 4 else \
                [svg.text(cx + colw / 2, y + 26 + i * 12, p, 10, color=MUTED, anchor='middle') for i, p in enumerate(wrap(SHORT[yr], colw - 6, 10))]
        y += 52
        for st, lane in LANES:
            here = [e for e in entries if e[0] == st]
            per_col = {yr: [e for e in here if e[1]['year'] == yr] for yr in YEARS}
            # height: each song card may wrap to two lines.
            heights = {}
            for yr, es in per_col.items():
                hh = 0
                for _, s, _ in es:
                    hh += 15 * len(wrap(s['title'], colw - 26, 11.5, 'bold')) + 10
                heights[yr] = hh
            lane_h = max(46, max(heights.values()) + 14)
            svg.line(pad, y, W - pad, y, GRID)
            svg.block(pad, y + 6, lane, lab_w - 14, 13, weight='bold')
            for j, yr in enumerate(YEARS):
                cx = x0 + colw * j
                yy = y + 12
                for _, s, kind in per_col[yr]:
                    filled = kind == 'changed'
                    svg.dot(cx + 10, yy + 6, 5 if filled else 4.5, INK if filled else PAPER, None if filled else INK)
                    if kind == 'split':
                        svg.items.append(f'<path d="M{cx + 10:.1f},{yy + 1.5:.1f} A4.5,4.5 0 0 1 {cx + 10:.1f},{yy + 10.5:.1f} Z" fill="{INK}"/>')
                    for li, part in enumerate(wrap(s['title'], colw - 26, 11.5, 'bold')):
                        svg.text(cx + 20, yy + 10 + li * 15, part, 11.5, weight='bold')
                        last = li
                    yy += 15 * (last + 1) + 10
            y += lane_h
        svg.line(pad, y, W - pad, y, GRID)
        bottom = y + 6
    bottom = footer(svg, pad, bottom, L('Un arco es un subtema presente con desarrollo «intentado», «cambio reportado» o «revaloración». '
                    'Una canción aparece en más de un carril si ambos lectores coinciden en más de un subtema. '
                    'Go With the Flow (2002) e I Appear Missing (2013) tienen arco para ambos, pero en subtemas distintos. '
                    'Acuerdo entre lectores sobre «tiene arco»: κ = 0,34.',
                    'An arc is a present subtopic whose development is “attempted”, “reported change” or “revaluation”. '
                    'A song appears in more than one lane if both readers agree on more than one subtopic. '
                    'Go With the Flow (2002) and I Appear Missing (2013) have an arc for both readers, but in different subtopics. '
                    'Reader agreement on “has an arc”: κ = 0.34.'), mobile)
    svg.save('arc-swimlane' + ('-mobile' if mobile else ''), bottom,
             L('Qué hace el arco, disco por disco', 'What the arc does, album by album'),
             L('Matriz de subtemas por disco con las catorce letras en que ambos lectores ven un arco; distingue arcos abiertos, '
               'cambios afirmados y desacuerdos de tipo.',
               'Subtopic-by-album matrix of the fourteen lyrics in which both readers see an arc; it separates open arcs, '
               'asserted changes and disagreements about type.'))


# ---------------------------------------------------------------- figure 4
def mech_rows():
    mech = DATA['mechanisms_by_era']

    def share(st, reader, era, keys):
        table = mech[st][reader][era]
        n = sum(table.values())
        return sum(table.get(k, 0) for k in keys), n

    spec = [
        ('ST04', L('Credibilidad', 'Credibility'), L('dudar de la verdad o de la apariencia', 'doubting truth or appearance'), ['questioning_truth_or_appearance']),
        ('ST04', L('Credibilidad', 'Credibility'), L('prometer, asegurar o retirar la confianza', 'promising, assuring or withdrawing trust'), ['assuring_or_promising', 'accusing_or_withdrawing_trust']),
        ('ST03', L('Rastros', 'Traces'), L('borrar o descartar la huella', 'erasing or discarding the trace'), ['erasing_or_discarding']),
        ('ST06', L('Remedio', 'Remedy'), L('remedio rechazado, fallido o costoso', 'rejected, failed or costly remedy'), ['rejected_failed_or_costly_remedy']),
    ]
    out = []
    for st, group, label, keys in spec:
        vals = {}
        for reader in ('Mini', 'Haiku'):
            vals[reader] = (share(st, reader, 'temprana', keys), share(st, reader, 'tardía', keys))
        out.append((group, label, vals))
    return out


def mechanism_shift(mobile):
    W = 380 if mobile else 1080
    pad = 16 if mobile else 30
    svg = Svg(W)
    y = header(svg, pad, L('Los temas cambian de mecanismo', 'Themes change their mechanism'),
               L('Entre las letras donde cada lector detecta el subtema, proporción que lo realiza de un modo concreto. '
                 'Contorno: discos de 1998–2002. Relleno: discos de 2013–2023.',
                 'Among the lyrics in which each reader detects the subtopic, the share that realizes it in a specific way. '
                 'Outline: 1998–2002 albums. Filled: 2013–2023 albums.'), mobile)
    legend_readers(svg, pad, y + 2, None, 11.5 if mobile else 12)
    y += 30
    rows = mech_rows()
    lab_w = 0 if mobile else 330
    x0 = pad + lab_w + (12 if mobile else 20)
    x1 = W - pad - (84 if mobile else 90)
    sx = lambda v: x0 + v * (x1 - x0)
    # axis
    for t in (0, 0.25, 0.5, 0.75, 1):
        svg.text(sx(t), y + 4, pct(t), 11, color=MUTED, anchor='middle')
    y += 14
    axis_top = y
    grid_at = len(svg.items)
    for group, label, vals in rows:
        if mobile:
            y = svg.block(pad, y + 4, f'{group}: {label}', W - 2 * pad, 13, weight='bold')
            y += 4
        else:
            svg.text(pad, y + 18, group, 13, weight='bold')
            svg.block(pad, y + 22, label, lab_w - 10, 12.5, color=MUTED)
        for k, reader in enumerate(('Mini', 'Haiku')):
            ry = y + (16 if not mobile else 12) + k * 24
            (a, na), (b, nb) = vals[reader]
            pa, pb = (a / na if na else 0), (b / nb if nb else 0)
            svg.line(sx(0), ry, sx(1), ry, GRID)
            svg.line(sx(pa), ry, sx(pb), ry, READER_COLOR[reader], 2.5)
            svg.marker(sx(pa), ry, reader, filled=False, r=5.5)
            svg.marker(sx(pb), ry, reader, filled=True, r=5.5)
            svg.text(x1 + 10, ry + 4, f'{a}/{na} → {b}/{nb}', 10.5 if mobile else 11, color=INK)
        y += (16 if not mobile else 12) + 2 * 24 + (8 if mobile else 14)
        svg.line(pad, y - 4, W - pad, y - 4, GRID)
    tail = svg.items[grid_at:]
    del svg.items[grid_at:]
    for t in (0, 0.5, 1):
        svg.line(sx(t), axis_top, sx(t), y - 6, GRID, 1)
    svg.items.extend(tail)
    bottom = footer(svg, pad, y, L('Los cocientes cuentan etiquetas presentes de ese subtema en cada periodo (temprana: 34 letras; '
                    'tardía: 29). Credibilidad cambia en ambos lectores; el giro hacia borrar rastros lo ve sobre todo Haiku, '
                    'porque Mini detecta pocos rastros. El remedio fallido se mantiene: es la constante del catálogo.',
                    'Ratios count present labels of that subtopic in each period (early: 34 lyrics; late: 29). '
                    'Credibility shifts for both readers; the turn toward erasing traces is seen mainly by Haiku, '
                    'because Mini detects few traces. The failed remedy persists: it is the catalog’s constant.'), mobile)
    svg.save('mechanism-shift' + ('-mobile' if mobile else ''), bottom,
             L('Los temas cambian de mecanismo', 'Themes change their mechanism'),
             L('Diagrama de mancuernas por lector: proporción de cada mecanismo dentro de su subtema en 1998–2002 y 2013–2023.',
               'Dumbbell chart by reader: share of each mechanism within its subtopic in 1998–2002 and 2013–2023.'))


def main():
    for mobile in (False, True):
        form_by_album(mobile)
        arcs_by_album(mobile)
        arc_swimlane(mobile)
        mechanism_shift(mobile)
    print('figures in', OUT.relative_to(HERE.parent))


if __name__ == '__main__':
    main()
