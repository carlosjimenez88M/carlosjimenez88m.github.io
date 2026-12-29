"""Figures for topic timeline, novelty profiles and PCA trajectories (desktop + mobile).

Reads topics-timeline.json and arc-trajectories.json. Shares the SVG helpers
and validated palette of arc_development_figures.py. Era colours (validated as
a three-slot categorical set, all pairs, light surface): early #c25e22,
middle #5b5bd0, late #008f83; always doubled by direct labels.
"""
from pathlib import Path
import json
import math

import arc_development_figures as base
from arc_development_figures import Svg, width_of, header, footer, pct, L, dec, INK, MUTED, GRID, PAPER, ERA_FILL

HERE = Path(__file__).resolve().parent
TOPICS = json.loads((HERE / 'topics-timeline.json').read_text())
TRAJ = json.loads((HERE / 'arc-trajectories.json').read_text())
ERA_COLOR = {'temprana': '#c25e22', 'media': '#5b5bd0', 'tardía': '#008f83'}
ERA_LABEL = {'temprana': '1998–2002', 'media': '2005–2007', 'tardía': '2013–2023'}
TOPIC_FILL, TOPIC_LINE = '#cfe6e2', '#006e65'
SUB_FILL, SUB_LINE = '#f2dccd', '#a24c18'
YEARS = base.YEARS
ORDER = ['small', 'large', 'e5_large', 'e5_small', 'minilm', 'tfidf']
def names():
    return {'small': 'OpenAI small', 'large': 'OpenAI large', 'e5_large': 'E5 large instruct',
            'e5_small': 'E5 small', 'minilm': L('MiniLM multilingüe', 'Multilingual MiniLM'),
            'tfidf': L('TF–IDF (léxico)', 'TF–IDF (lexical)')}


LABEL_EN = {'Deseo y apego': 'Desire and attachment', 'Pérdida y separación': 'Loss and separation',
            'Poder y control': 'Power and control', 'Evasión y alteración': 'Escape and altered states',
            'Identidad y máscara': 'Identity and mask', 'Muerte y tiempo': 'Death and time',
            'Alienación social': 'Social alienation', 'Intercambio material': 'Material exchange',
            'Retención del vínculo': 'Holding on to a bond', 'Amparo ofrecido': 'Offered shelter',
            'Rastros del vínculo': 'Traces of a bond', 'Credibilidad y promesa': 'Credibility and promise',
            'El yo como precio': 'The self as price', 'Remedio': 'Remedy'}


def path_d(pts):
    return 'M' + ' L'.join(f'{x:.1f},{y:.1f}' for x, y in pts)


def area(svg, upper, lower, fill):
    d = path_d(upper) + ' L' + ' L'.join(f'{x:.1f},{y:.1f}' for x, y in reversed(lower)) + ' Z'
    svg.items.append(f'<path d="{d}" fill="{fill}" stroke="none"/>')


# ------------------------------------------------------------ topics timeline
def topic_order():
    nest = TOPICS['nesting']
    children = {}
    for st, v in nest.items():
        children.setdefault(v['parent'], []).append(st)
    rows = []
    for key in TOPICS['topics']:
        rows.append(('topic', key))
        for st in sorted(children.get(key, [])):
            rows.append(('sub', st))
    return rows


def topics_timeline(mobile):
    W = 380 if mobile else 1080
    pad = 16 if mobile else 30
    svg = Svg(W)
    y = header(svg, pad, L('Los temas permanecen; los subtemas se mueven', 'Topics stay; subtopics move'),
               L('Cada fila es una serie temporal: porcentaje de letras de cada disco que tratan el tema. La franja va de '
                 '«lo marcan ambos lectores» a «lo marca al menos uno»; la línea es el promedio de los dos. Cada subtema '
                 'cuelga del tema que más sube, en proporción, cuando ese subtema aparece.',
                 'Each row is a time series: the share of each album’s lyrics that deal with the topic. The band runs from '
                 '“both readers mark it” to “at least one marks it”; the line is the mean of the two. Each subtopic hangs '
                 'from the topic that rises most, in proportion, when that subtopic appears.'), mobile)
    # legend
    lx = pad
    for fill, line, label in ((TOPIC_FILL, TOPIC_LINE, L('tema (primera rúbrica)', 'topic (first rubric)')),
                              (SUB_FILL, SUB_LINE, L('subtema (rúbrica exploratoria)', 'subtopic (exploratory rubric)'))):
        svg.rect(lx, y - 10, 22, 12, fill, rx=2)
        svg.line(lx, y - 4, lx + 22, y - 4, line, 2)
        svg.text(lx + 28, y, label, 11.5, color=MUTED)
        if mobile:
            y += 18
        else:
            lx += 40 + width_of(label, 11.5)
    y += 26 if not mobile else 10
    label_w = 0 if mobile else 220
    right_w = 0 if mobile else 92
    x0 = pad + label_w
    x1 = W - pad - right_w
    sx = lambda yr: x0 + 8 + (yr - 1998) / 25 * (x1 - x0 - 16)
    rh = 34 if mobile else 40
    gap_label = 16 if mobile else 0
    # era backgrounds + year axis on top
    eras = [(1997.2, 2003.2, 0), (2003.8, 2009, 1), (2011.5, 2023.8, 2)]
    rows = topic_order()
    total_h = len(rows) * (rh + gap_label + 6)
    for a, b, k in eras:
        svg.rect(sx(a), y + 16, sx(b) - sx(a), total_h + 4, ERA_FILL[k])
    for yr in YEARS:
        svg.text(sx(yr), y + 10, (f'{yr % 100:02d}' if mobile else str(yr)), 10.5 if mobile else 11.5,
                 color=MUTED, anchor='middle')
        svg.line(sx(yr), y + 16, sx(yr), y + 16 + total_h + 4, GRID)
    if not mobile:
        svg.text(W - pad, y - 8, '1998–02 → 2013–23', 11, color=MUTED, anchor='end')
    y += 22
    for kind, key in rows:
        src = TOPICS['topics'][key] if kind == 'topic' else TOPICS['subtopics'][key]
        fill, line = (TOPIC_FILL, TOPIC_LINE) if kind == 'topic' else (SUB_FILL, SUB_LINE)
        label = L(src['label_es'], LABEL_EN[src['label_es']])
        if mobile:
            svg.text(pad + (12 if kind == 'sub' else 0), y + 11, ('↳ ' if kind == 'sub' else '') + label, 12,
                     weight='bold' if kind == 'topic' else 'normal', color=INK)
            top = y + gap_label
        else:
            top = y
            svg.text(pad + (16 if kind == 'sub' else 0), top + rh / 2 + 4, ('↳ ' if kind == 'sub' else '') + label,
                     13 if kind == 'topic' else 12.5, weight='bold' if kind == 'topic' else 'normal')
        sy = lambda v: top + rh - v * rh
        svg.line(x0, top + rh, x1, top + rh, '#b9c6c2')
        ser = src['series']
        upper = [(sx(s['year']), sy(s['either'] / s['n'])) for s in ser]
        lower = [(sx(s['year']), sy(s['both'] / s['n'])) for s in ser]
        mid = [(sx(s['year']), sy((s['Mini'] + s['Haiku']) / (2 * s['n']))) for s in ser]
        area(svg, upper, lower, fill)
        svg.polyline(mid, line, 2)
        for x, yy in mid:
            svg.dot(x, yy, 2.6, line)
        # 50% reference tick
        svg.line(x0, sy(0.5), x0 + 5, sy(0.5), '#9fb0ab')
        if not mobile:
            def era_mean(lo, hi):
                s = [v for v in ser if lo <= v['year'] <= hi]
                return sum(v['Mini'] + v['Haiku'] for v in s) / (2 * sum(v['n'] for v in s))
            a, b = era_mean(1998, 2002), era_mean(2013, 2023)
            arrow = '↑' if b - a >= 0.08 else ('↓' if a - b >= 0.08 else '·')
            svg.text(W - pad, top + rh / 2 + 4, f'{pct(a)} → {pct(b)} {arrow}', 11.5,
                     weight='bold' if arrow != '·' else 'normal', color=INK if arrow != '·' else MUTED, anchor='end')
        y = top + rh + 6
    y += 4
    note = L('Escala de cada fila: 0 a 100 %; la marca corta a la izquierda señala el 50 %. Lectores: gpt-5.4-mini y '
             'claude-haiku-4-5, sin título ni año. Flecha: cambio de al menos 8 puntos entre 1998–2002 y 2013–2023 '
             'en el promedio de lectores. La pertenencia de cada subtema a un tema se calcula por coocurrencia y es '
             'descriptiva. El eje horizontal respeta los años reales, de ahí el hueco entre 2007 y 2013.',
             'Each row runs from 0 to 100%; the short tick on the left marks 50%. Readers: gpt-5.4-mini and '
             'claude-haiku-4-5, without title or year. Arrow: a change of at least 8 points between 1998–2002 and '
             '2013–2023 in the readers’ mean. The attachment of each subtopic to a topic is computed from co-occurrence '
             'and is descriptive. The horizontal axis follows real years, hence the gap between 2007 and 2013.')
    bottom = footer(svg, pad, y, note, mobile)
    svg.save('topics-timeline' + ('-mobile' if mobile else ''), bottom,
             L('Los temas permanecen; los subtemas se mueven', 'Topics stay; subtopics move'),
             L('Serie temporal por disco de ocho temas y seis subtemas, con franja entre acuerdo y unión de dos lectores.',
               'Album-by-album time series of eight topics and six subtopics, with a band between agreement and union of two readers.'))


# ------------------------------------------------------------ novelty profile
def novelty_profile(mobile):
    W = 380 if mobile else 1080
    pad = 16 if mobile else 30
    svg = Svg(W)
    NAMES = names()
    y = header(svg, pad, L('El bucle se cierra al final de la canción', 'The loop closes at the end of the song'),
               L('Novedad de cada estrofa: distancia a la estrofa anterior más parecida, relativa a la distancia media '
                 'de la canción. Cae a medida que avanza la letra; en los discos tempranos cae más, porque el final '
                 'vuelve a material ya cantado.',
                 'Novelty of each stanza: distance to the most similar earlier stanza, relative to the song’s mean distance. '
                 'It falls as the lyric advances; on the early albums it falls further, because the ending returns to '
                 'material already sung.'), mobile)
    lx = pad
    for e in ('temprana', 'media', 'tardía'):
        svg.line(lx, y - 4, lx + 20, y - 4, ERA_COLOR[e], 2.5)
        svg.dot(lx + 10, y - 4, 3.5, ERA_COLOR[e])
        lab = f'{ERA_LABEL[e]}'
        svg.text(lx + 26, y, lab, 12, color=MUTED)
        lx += 44 + width_of(lab, 12)
    y += 22
    cols = 2 if mobile else 3
    gapx = 22 if mobile else 40
    pw = (W - 2 * pad - (cols - 1) * gapx) / cols
    ph = 120 if mobile else 160
    dom = (0.4, 1.3)
    for i, short in enumerate(ORDER):
        r, c = divmod(i, cols)
        px = pad + c * (pw + gapx) + (26 if c == 0 else 26)
        top = y + r * (ph + 64)
        w = pw - 26
        svg.text(px - 26, top + 12, NAMES[short], 12.5 if mobile else 13.5, weight='bold')
        top += 22
        sy = lambda v: top + ph - (v - dom[0]) / (dom[1] - dom[0]) * ph
        for t in (0.5, 0.75, 1.0, 1.25):
            svg.line(px, sy(t), px + w, sy(t), GRID)
            svg.text(px - 5, sy(t) + 4, dec(f'{t:.2f}'), 9.5, color=MUTED, anchor='end')
        sx = lambda q: px + 8 + (q - 1) / 3 * (w - 16)
        for q, lab in zip((1, 2, 3, 4), L(('1.º', '2.º', '3.º', '4.º'), ('Q1', 'Q2', 'Q3', 'Q4'))):
            svg.text(sx(q), top + ph + 14, lab, 10, color=MUTED, anchor='middle')
        prof = TRAJ['novelty_by_position'][short]
        for e in ('temprana', 'media', 'tardía'):
            pts = [(sx(p['quarter']), sy(p['median'])) for p in prof[e]]
            svg.polyline(pts, ERA_COLOR[e], 2.2)
            for x, yy in pts:
                svg.dot(x, yy, 3.2, ERA_COLOR[e])
        test = TRAJ['summary'][short]['novelty']['era_test_within_block_terciles']['p_greater']
        ptxt = dec('p < 0.001') if test < 0.001 else dec(f'p = {test:.3f}')
        svg.text(px + w, top + ph + 30, L(f'tardía > temprana: {ptxt}', f'late > early: {ptxt}'), 10, color=MUTED, anchor='end')
    rows = math.ceil(len(ORDER) / cols)
    y += rows * (ph + 64) - 8
    y = svg.block(pad, y, L('Eje horizontal: cuarto de la canción en que cae la estrofa.', 'Horizontal axis: quarter of the song in which the stanza falls.'), W - 2 * pad, 11, color=MUTED) + 4
    rec = [TRAJ['summary'][s]['recurrence']['era_test_within_block_terciles']['p_less'] for s in ORDER]
    k = sum(p < 0.05 for p in rec)
    note = L('Medianas por periodo y cuarto. Prueba: mediana de novedad media por canción, tardía frente a temprana, '
             'permutando el periodo dentro de tercios de número de estrofas. La correlación de la novedad con la fracción '
             'de líneas repetidas va de −0,59 a −0,75 según la representación: lo que se mide es, en buena parte, '
             f'cuántas líneas se repiten. Recurrencia menor en los discos tardíos en {k} de 6 '
             'representaciones (p < 0,05).',
             'Medians by period and quarter. Test: median of mean novelty per song, late versus early, permuting the '
             'period within thirds of stanza count. The correlation between novelty and the share of repeated lines runs '
             'from −0.59 to −0.75 depending on the representation: what is measured is, to a large extent, how '
             f'many lines repeat. Lower recurrence on the later albums in {k} of 6 representations (p < 0.05).')
    bottom = footer(svg, pad, y, note, mobile)
    svg.save('novelty-profile' + ('-mobile' if mobile else ''), bottom,
             L('El bucle se cierra al final de la canción', 'The loop closes at the end of the song'),
             L('Seis paneles, uno por representación: novedad mediana por cuarto de canción y periodo.',
               'Six panels, one per representation: median novelty by quarter of the song and period.'))


# ------------------------------------------------------------ PCA trajectories
HIGHLIGHT = {'temprana': ['Feel Good Hit Of The Summer', 'Regular John'],
             'media': ["I'm Designer", 'In My Head'],
             'tardía': ['Fortress', 'I Sat by the Ocean']}


def trajectory_pca(mobile, short='e5_large'):
    W = 380 if mobile else 1080
    pad = 16 if mobile else 30
    svg = Svg(W)
    ev = TRAJ['pca'][short]['within_song_explained_variance']
    NAMES = names()
    y = header(svg, pad, L('Trayectorias dentro de la canción', 'Trajectories within the song'),
               L(f'{NAMES[short]}. Cada línea recorre las estrofas de una letra en el plano de las dos direcciones '
                 'en que más varían las estrofas dentro de su canción. Todas parten del origen: el punto vacío es la primera '
                 'estrofa; el lleno, la última.',
                 f'{NAMES[short]}. Each line follows a lyric’s stanzas in the plane of the two directions along which '
                 'stanzas vary most within their song. All start at the origin: the hollow dot is the first stanza; '
                 'the filled dot, the last.'), mobile)
    songs = TRAJ['songs']
    era_of = lambda yr: 'temprana' if yr <= 2002 else ('media' if yr <= 2007 else 'tardía')
    paths = TRAJ['pca'][short]['paths_from_start']
    lim = 0
    for sid, p in paths.items():
        for x, yy in p:
            lim = max(lim, abs(x), abs(yy))
    lim *= 1.04
    cols = 1 if mobile else 3
    gapx = 30
    pw = (W - 2 * pad - (cols - 1) * gapx) / cols
    size = min(pw, 300 if mobile else 320)
    for i, e in enumerate(('temprana', 'media', 'tardía')):
        r, c = (i, 0) if mobile else (0, i)
        px = pad + c * (pw + gapx) + (pw - size) / 2
        top = y + r * (size + 92)
        ids = [s for s in songs if era_of(songs[s]['year']) == e]
        svg.text(px, top + 12, L(f'{ERA_LABEL[e]} · {len(ids)} letras', f'{ERA_LABEL[e]} · {len(ids)} lyrics'), 13.5, weight='bold')
        rec = sorted(songs[s][short]['recurrence'] for s in ids if songs[s][short])
        med = rec[len(rec) // 2] if len(rec) % 2 else (rec[len(rec) // 2 - 1] + rec[len(rec) // 2]) / 2
        svg.text(px, top + 28, L(f'mediana de estrofas que vuelven: {pct(med)}', f'median share of returning stanzas: {pct(med)}'), 11, color=MUTED)
        top += 38
        svg.rect(px, top, size, size, '#fdfcf9', rx=4, stroke=GRID)
        cx, cy = px + size / 2, top + size / 2
        sc = (size / 2 - 8) / lim
        svg.line(px + 6, cy, px + size - 6, cy, GRID)
        svg.line(cx, top + 6, cx, top + size - 6, GRID)
        hl = []
        for sid in ids:
            pts = [(cx + x * sc, cy - yy * sc) for x, yy in paths[sid]]
            if songs[sid]['title'] in HIGHLIGHT[e]:
                hl.append((sid, pts))
                continue
            svg.items.append(f'<path d="{path_d(pts)}" fill="none" stroke="#8fa19c" stroke-width="1" stroke-opacity="0.45"/>')
            svg.dot(pts[-1][0], pts[-1][1], 1.8, '#8fa19c', opacity=0.7)
        for k, (sid, pts) in enumerate(hl):
            col = ERA_COLOR[e] if k == 0 else INK
            svg.items.append(f'<path d="{path_d(pts)}" fill="none" stroke="{col}" stroke-width="2.2" stroke-linejoin="round"/>')
            for x, yy in pts[1:-1]:
                svg.dot(x, yy, 2.4, col)
            svg.dot(pts[0][0], pts[0][1], 4, PAPER, col)
            svg.dot(pts[-1][0], pts[-1][1], 4.5, col)
            title = songs[sid]['title']
            svg.text(px + 6, top + size + 16 + k * 15, f'━ {title} ({songs[sid]["year"]}, {songs[sid]["blocks"]} '
                     + L('estrofas)', 'stanzas)'), 11, color=col, weight='bold')
        svg.dot(cx, cy, 3.5, PAPER, INK)
    y += (3 * (size + 92) if mobile else size + 92) + 4
    note = L(f'El plano retiene {pct(ev[0] + ev[1])} de la variación de las estrofas respecto de la media de su '
             'canción: es una vista, no la medida. Las métricas del texto se calculan en las dimensiones completas. '
             'Los signos de los ejes son arbitrarios. Las mismas proyecciones para las seis representaciones están '
             'en arc-trajectories.json.',
             f'The plane retains {pct(ev[0] + ev[1])} of the stanzas’ variation around their song mean: it is a view, '
             'not the measurement. The metrics in the text use the full dimensions. Axis signs are arbitrary.')
    bottom = footer(svg, pad, y, note, mobile)
    svg.save('trajectory-pca' + ('-mobile' if mobile else ''), bottom,
             L('Trayectorias dentro de la canción', 'Trajectories within the song'),
             L('Tres paneles por periodo con las trayectorias de estrofas de cada letra en un plano PCA, desde el origen.',
               'Three panels by period with each lyric’s stanza trajectory in a PCA plane, starting at the origin.'))


# ------------------------------------------------------------ catalogue PCA centroids
def catalogue_centroids(mobile):
    W = 380 if mobile else 1080
    pad = 16 if mobile else 30
    svg = Svg(W)
    NAMES = names()
    y = header(svg, pad, L('El catálogo se desplaza, pero cada modelo lo dibuja distinto', 'The catalog drifts, but each model draws it differently'),
               L('Centro de las estrofas de cada disco en las dos primeras componentes principales de todo el catálogo. '
                 'La línea sigue el orden de publicación.',
                 'Center of each album’s stanzas on the first two principal components of the whole catalog. '
                 'The line follows release order.'), mobile)
    cols = 2 if mobile else 3
    gapx = 20 if mobile else 36
    pw = (W - 2 * pad - (cols - 1) * gapx) / cols
    ph = pw * 0.78
    for i, short in enumerate(ORDER):
        r, c = divmod(i, cols)
        px = pad + c * (pw + gapx)
        top = y + r * (ph + 70)
        info = TRAJ['pca'][short]
        cent = info['album_centroids']
        ev = info['catalogue_explained_variance']
        svg.text(px, top + 12, NAMES[short], 12.5 if mobile else 13.5, weight='bold')
        rho = max(abs(info['centroid_pc1_year_spearman']), abs(info['centroid_pc2_year_spearman']))
        svg.text(px, top + 27, L(dec(f'plano: {pct(ev[0] + ev[1])} · |ρ| año: {rho:.2f}'), f'plane: {pct(ev[0] + ev[1])} · |ρ| year: {rho:.2f}'), 10.5, color=MUTED)
        top += 34
        svg.rect(px, top, pw, ph, '#fdfcf9', rx=4, stroke=GRID)
        xs = [p['pc1'] for p in cent]
        ys = [p['pc2'] for p in cent]
        mx, my = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        span = max(max(xs) - min(xs), max(ys) - min(ys)) * 1.3 or 1
        sxf = lambda v: px + pw / 2 + (v - mx) / span * (pw - 20)
        syf = lambda v: top + ph / 2 - (v - my) / span * (ph - 20) * (pw / ph) * (ph / pw)
        pts = [(sxf(a), syf(b)) for a, b in zip(xs, ys)]
        svg.items.append(f'<path d="{path_d(pts)}" fill="none" stroke="#9fb0ab" stroke-width="1.6"/>')
        for k, (p, (x, yy)) in enumerate(zip(cent, pts)):
            e = 'temprana' if p['year'] <= 2002 else ('media' if p['year'] <= 2007 else 'tardía')
            svg.dot(x, yy, 4.2, ERA_COLOR[e])
            svg.text(x + 6, yy - 5, f'{p["year"] % 100:02d}', 9.5, color=INK)
    rows = math.ceil(len(ORDER) / cols)
    y += rows * (ph + 70)
    lx = pad
    for e in ('temprana', 'media', 'tardía'):
        svg.dot(lx + 5, y - 4, 4.2, ERA_COLOR[e])
        svg.text(lx + 14, y, ERA_LABEL[e], 11.5, color=MUTED)
        lx += 30 + width_of(ERA_LABEL[e], 11.5)
    y += 8
    mant = {s: TRAJ['pca'][s]['centroid_distance_vs_year_gap'] for s in ORDER}
    neural = [mant[s]['spearman'] for s in ORDER if s != 'tfidf']
    lo, hi, tf = min(neural), max(neural), mant['tfidf']['spearman']
    note = L(dec('Cada plano retiene entre el 2 % y el 10 % de la varianza de las estrofas: la distancia en el dibujo es una '
                 'sombra de la real. |ρ| año: mayor correlación de rangos entre el año y una coordenada, con solo ocho discos. '
                 'En todas las dimensiones, la distancia entre discos crece con los años que los separan en los cinco modelos '
                 f'neuronales (ρ de {lo:.2f} a {hi:.2f}, p entre 0.07 y 0.12, permutación exhaustiva) y no en '
                 f'TF–IDF (ρ = {tf:.2f}). Deriva débil, semántica y no léxica.'),
             'Each plane retains between 2% and 10% of the stanzas’ variance: distance in the drawing is a shadow of the '
             'real one. |ρ| year: the largest rank correlation between year and one coordinate, with only eight albums. '
             'In the full dimensions, the distance between albums grows with the years separating them in the five neural '
             f'models (ρ from {lo:.2f} to {hi:.2f}, p between 0.07 and 0.12, exhaustive permutation) but not in TF–IDF '
             f'(ρ = {tf:.2f}). A weak drift, semantic rather than lexical.')
    bottom = footer(svg, pad, y, note, mobile)
    svg.save('catalogue-pca-centroids' + ('-mobile' if mobile else ''), bottom,
             L('El catálogo se desplaza, pero cada modelo lo dibuja distinto', 'The catalog drifts, but each model draws it differently'),
             L('Seis paneles con la trayectoria de los centros de cada disco en PCA del catálogo, por representación.',
               'Six panels with the path of album centers in the catalog PCA, one per representation.'))


# ------------------------------------------------------------ OpenAI dimensions
DIMS = [('small', [('small_256', 256), ('small_512', 512), ('small', 1024), ('small_1536', 1536)]),
        ('large', [('large_256', 256), ('large_512', 512), ('large', 1024), ('large_3072', 3072)])]
MODEL_COLOR = {'small': '#008f83', 'large': '#5b5bd0'}


def dimension_check(mobile):
    W = 380 if mobile else 1080
    pad = 16 if mobile else 30
    svg = Svg(W)
    y = header(svg, pad, L('Más dimensiones no traen más sentido del arco', 'More dimensions bring no more sense of the arc'),
               L('text-embedding-3-small y -large, los modelos de embeddings más recientes disponibles en la cuenta, '
                 'pedidos a dimensión completa (1536 y 3072) y recortados a 1024, 512 y 256. Cada punto es una '
                 'comparación; relleno si p < 0,05.',
                 'text-embedding-3-small and -large, the most recent embedding models available to the account, '
                 'requested at full dimension (1536 and 3072) and truncated to 1024, 512 and 256. Each dot is a '
                 'comparison; filled if p < 0.05.'), mobile)
    le = L('tardía − temprana', 'late − early')
    measures = [
        (L('Novedad', 'Novelty'), le, lambda k: TRAJ['summary'][k]['novelty']['era_test_within_block_terciles'], 'p_greater', 'late_minus_early_median', (-0.05, 0.10)),
        (L('Recurrencia', 'Recurrence'), le, lambda k: TRAJ['summary'][k]['recurrence']['era_test_within_block_terciles'], 'p_less', 'late_minus_early_median', (-0.30, 0.05)),
        (L('Deriva', 'Drift'), le, lambda k: TRAJ['summary'][k]['drift_percentile']['era_test_within_block_terciles'], 'p_greater', 'late_minus_early_median', (-0.10, 0.15)),
        (L('Deriva con arco', 'Drift, arc songs') if mobile else L('Deriva: canciones con arco', 'Drift: songs with an arc'), L('con arco − sin arco', 'arc − no arc'), None, None, None, (-0.10, 0.15)),
    ]
    lab_w = 120 if not mobile else 92
    cols = 2 if mobile else 4
    gapx = 16 if mobile else 26
    pw = (W - 2 * pad - lab_w - (cols - 1) * gapx) / cols if not mobile else (W - 2 * pad - lab_w - gapx) / 2
    rowh = 22
    block_h = 8 * rowh + 22
    for mi, (title, sub, getter, pkey, vkey, dom) in enumerate(measures):
        r, c = divmod(mi, cols)
        px = pad + lab_w + c * (pw + gapx)
        top = y + r * (block_h + 74)
        svg.block(px, top, title, pw, 12.5 if mobile else 13, weight='bold')
        svg.text(px, top + 34, sub, 10.5, color=MUTED)
        top += 46
        sx = lambda v: px + (v - dom[0]) / (dom[1] - dom[0]) * pw
        svg.line(sx(0), top - 4, sx(0), top + block_h - 18, '#9fb0ab', 1.2)
        svg.text(sx(dom[0]), top + block_h - 4, dec(f'{dom[0]:+.2f}'), 9.5, color=MUTED, anchor='start')
        svg.text(sx(dom[1]), top + block_h - 4, dec(f'{dom[1]:+.2f}'), 9.5, color=MUTED, anchor='end')
        if px + 34 < sx(0) < px + pw - 34:
            svg.text(sx(0), top + block_h - 4, '0', 9.5, color=MUTED, anchor='middle')
        row = 0
        for model, variants in DIMS:
            for key, dim in variants:
                yy = top + row * rowh + 6 + (10 if model == 'large' else 0)
                if c == 0:
                    svg.text(pad + (0 if not mobile else 0), yy + 4, f'{model} · {dim}' + (' ★' if dim in (1536, 3072) else ''), 11, color=INK)
                svg.line(px, yy, px + pw, yy, GRID)
                if getter:
                    t = getter(key)
                    v, p = t[vkey], t[pkey]
                else:
                    sm = TRAJ['summary'][key]['drift_percentile']
                    v = sm['median_if_both_readers_see_arc'] - sm['median_otherwise']
                    p = sm['mannwhitney_p_two_sided']
                filled = p < 0.05
                col = MODEL_COLOR[model]
                x = max(min(sx(v), px + pw), px)
                if filled:
                    svg.dot(x, yy, 5, col)
                else:
                    svg.dot(x, yy, 4.2, PAPER, col)
                row += 1
    y += 2 * (block_h + 74) if (mobile or len(measures) > cols) else block_h + 74
    lx = pad
    for model, lab in (('small', 'text-embedding-3-small'), ('large', 'text-embedding-3-large')):
        svg.dot(lx + 5, y - 4, 5, MODEL_COLOR[model])
        svg.text(lx + 14, y, lab, 11.5, color=MUTED)
        lx += 30 + width_of(lab, 11.5)
        if mobile:
            pass
    y += 6
    note = L('★ dimensión nativa, pedida el 3 de noviembre de 2026. Los recortes conservan los primeros d componentes y se '
             'renormalizan, equivalente al parámetro dimensions de estos modelos. Por canción, la novedad a 256 dimensiones '
             'y a dimensión completa correlaciona entre 0,95 y 0,97. Las tres primeras columnas permutan el periodo dentro '
             'de tercios de número de estrofas; la cuarta compara las 14 letras con arco para ambos lectores con el resto '
             '(Mann–Whitney). Coste de la petición nativa: USD 0,0033.',
             '★ native dimension, requested on 3 November 2026. Truncations keep the first d components and are '
             're-normalized, equivalent to these models’ dimensions parameter. Per song, novelty at 256 dimensions and at '
             'full dimension correlates at 0.95 to 0.97. The first three columns permute the period within thirds of '
             'stanza count; the fourth compares the 14 lyrics with an arc for both readers against the rest '
             '(Mann–Whitney). Cost of the native request: USD 0.0033.')
    bottom = footer(svg, pad, y, note, mobile)
    svg.save('openai-dimensions' + ('-mobile' if mobile else ''), bottom,
             L('Más dimensiones no traen más sentido del arco', 'More dimensions bring no more sense of the arc'),
             L('Puntos por modelo y dimensión para cuatro comparaciones: novedad, recurrencia, deriva y deriva en canciones con arco.',
               'Dots by model and dimension for four comparisons: novelty, recurrence, drift, and drift in songs with an arc.'))


def main():
    for mobile in (False, True):
        topics_timeline(mobile)
        novelty_profile(mobile)
        trajectory_pca(mobile)
        catalogue_centroids(mobile)
        dimension_check(mobile)
    print('ok')


if __name__ == '__main__':
    main()
