#!/usr/bin/env python3
"""Draw paired narrative contrasts and their variance decomposition from frozen results."""

import json
from math import isclose
from pathlib import Path

import context_variance as stats
import renewal_figures as v

HERE = Path(__file__).resolve().parent
CASE_COLORS = (v.BLUE, v.RUST, v.TEAL, '#969c9c', '#68757a', '#413f59')
RELATIONS = {
    'CP01': ('Revaloración por superposición', 'Acceso bloqueado → ahogo y acceso bloqueado'),
    'CP02': ('Cambio de relación figurada', 'Paso distante → colisión; pueden coexistir'),
    'CP03': ('Dos fortalezas con funciones distintas', 'Su defensa → mi refugio si cae la suya'),
    'CP04': ('Persistencia de una enumeración', 'Enumeración → enumeración'),
    'CP05': ('Persistencia de mandato y negativa', 'Mandato y negativa → mandato y negativa'),
    'CP06': ('Persistencia de una promesa', 'Compromiso → compromiso renovado'),
}


def header(ops, pad, body, title, subtitle, mobile):
    y = v.text(ops, pad, 20, title, body, font=22 if mobile else 30, weight='bold', gap=10)
    return v.text(ops, pad, y, subtitle, body, font=12 if mobile else 15, color=v.MUTED, gap=18)


def endpoint_panel(ops, x, y, width, name, relation, rows, color):
    v.box(ops, x, y, width, 206)
    v.text(ops, x + 13, y + 12, name, width - 25, font=15, weight='bold')
    v.text(ops, x + 13, y + 36, relation[0], width - 25, font=10.5, color=v.INK, weight='bold')
    v.text(ops, x + 13, y + 53, relation[1], width - 25, font=10, color=v.MUTED)
    plot_left, plot_right = x + 45, x + width - 75

    def px(margin):
        return plot_left + (margin + .20) / .33 * (plot_right - plot_left)

    for tick in (-.20, -.10, 0., .10):
        xx = px(tick)
        v.line(ops, xx, y + 91, xx, y + 166, color=v.INK if tick == 0 else v.GRID, dashed=tick == 0)
        v.text(ops, xx - 13, y + 174, stats.number(tick, 1), 30, font=9, color=v.MUTED)

    v.text(ops, x + width - 63, y + 78, 'Δm', 38, font=9.5, weight='bold', color=v.MUTED)
    for index, (window, row) in enumerate(zip(stats.WINDOWS, rows)):
        yy = y + 102 + index * 25
        early = px(row['early_margin'])
        late = px(row['late_margin'])
        v.text(ops, x + 12, yy - 6, f'{window} lí.', 31, font=9.5, color=v.MUTED)
        v.line(ops, early, yy, late, yy, color=color, width=2)
        v.dot(ops, early, yy, color, radius=4.7, filled=False)
        v.dot(ops, late, yy, color, radius=3.2)
        delta = stats.number(row['delta_margin'])
        if row['delta_margin'] > 0:
            delta = '+' + delta
        v.text(ops, x + width - 63, yy - 6, delta, 54, font=10, weight='bold', color=v.INK)


def draw_endpoints(groups, mobile):
    width, pad = (386, 16) if mobile else (1120, 26)
    body = width - 2 * pad
    ops = []
    title = 'Qué cambia entre los dos pasajes de cada canción'
    subtitle = ('OpenAI large · redacción I. Círculo hueco = pasaje temprano. Punto lleno = pasaje tardío. '
                'A la izquierda de cero el margen favorece al perfil A de la canción; a la derecha, al B.')
    y = header(ops, pad, body, title, subtitle, mobile)
    y = v.text(ops, pad, y, 'Δm es el margen tardío menos el temprano. Un punto lleno dentro de un círculo indica el mismo margen.',
               body, font=11.5 if mobile else 13, color=v.MUTED, gap=15)
    columns = 1 if mobile else 3
    panel_width = (body - (columns - 1) * 12) / columns
    for index, (case_id, (name, _)) in enumerate(stats.CASES.items()):
        row, col = divmod(index, columns)
        values = [groups['large', 'A', w]['cases'][index] for w in stats.WINDOWS]
        assert all(value['case_id'] == case_id for value in values)
        endpoint_panel(ops, pad + col * (panel_width + 12), y + row * 219, panel_width,
                       name, RELATIONS[case_id], values, CASE_COLORS[index])
    y += (len(stats.CASES) // columns) * 219
    y = v.text(ops, pad, y, 'Las líneas unen dos observaciones. Las ventanas vuelven a medir los mismos anclajes. '
               'En los tres casos de persistencia, el texto de una línea es idéntico en ambos pasajes. También lo es con tres líneas en Feel Good Hit… y Sick, Sick, Sick.',
               body, font=11.5 if mobile else 13, color=v.MUTED, gap=15)
    name = 'arc-endpoints' + ('-mobile' if mobile else '')
    v.save(ops, width, y, name, title, 'Márgenes del pasaje temprano y tardío en los seis casos congelados.', mobile=mobile)


def short_number(value):
    return stats.number(value, 5)


def variance_panel(ops, x, y, width, groups, omissions, *, omission=False):
    v.box(ops, x, y, width, 172)
    title = '2   Varianza recalculada sin Fortress' if omission else '1   Aporte de cada canción a la varianza'
    v.text(ops, x + 13, y + 12, title, width - 24, font=13, weight='bold')
    plot_start, plot_width = x + 43, width - 100

    def px(value):
        return plot_start + value / .012 * plot_width

    for tick in (0, .004, .008, .012):
        xx = px(tick)
        v.line(ops, xx, y + 44, xx, y + 129)
        v.text(ops, xx - 14, y + 137, stats.number(tick), 40, font=9, color=v.MUTED)
    for index, window in enumerate(stats.WINDOWS):
        yy = y + 56 + index * 33
        group = groups['large', 'A', window]
        v.text(ops, x + 12, yy - 6, f'{window} lí.', 31, font=9.5, color=v.MUTED)
        if omission:
            contributions = [(omissions['large', 'A', 'CP03']['variances'][window], v.INK)]
        else:
            contributions = [(case['squared_deviation'] / group['n'], color)
                             for case, color in zip(group['cases'], CASE_COLORS)]
            assert isclose(sum(value for value, _ in contributions), group['variance_delta_margin'])
        running = 0
        for value, color in contributions:
            v.line(ops, px(running), yy, px(running + value), yy, color=color, width=9)
            running += value
        v.text(ops, px(running) + 6, yy - 6, short_number(running), 51, font=9.5, weight='bold')


def draw_variance(groups, omissions, mobile):
    width, pad = (386, 16) if mobile else (1120, 26)
    body = width - 2 * pad
    ops = []
    title = 'Qué canciones producen la dispersión'
    subtitle = ('OpenAI large · redacción I. Cada barra suma los desvíos cuadrados respecto de la media de su ventana, '
                'divididos por el número de canciones. Ambas gráficas tienen la misma escala.')
    y = header(ops, pad, body, title, subtitle, mobile)
    panel = body if mobile else (body - 14) / 2
    variance_panel(ops, pad, y, panel, groups, omissions)
    legend_y = y + 181
    for index, ((_, (name, _)), color) in enumerate(zip(stats.CASES.items(), CASE_COLORS)):
        row, col = divmod(index, 2)
        xx = pad + 14 + col * (panel - 18) / 2
        yy = legend_y + row * 19
        v.dot(ops, xx + 4, yy + 6, color, radius=3.4, square=True)
        v.text(ops, xx + 13, yy, name, (panel - 18) / 2 - 13, font=9.8, color=v.MUTED)
    variance_panel(ops, pad if mobile else pad + panel + 14,
                   legend_y + 66 if mobile else y, panel, groups, omissions, omission=True)
    y = legend_y + (255 if mobile else 71)
    three = groups['large', 'A', 3]
    fortress = next(case for case in three['cases'] if case['case_id'] == 'CP03')
    share = fortress['squared_deviation'] / three['n'] / three['variance_delta_margin']
    y = v.text(ops, pad, y, f'Con tres líneas, Fortress aporta {stats.number(100 * share, 1)} % de la varianza de los seis casos. '
               'Al retirarla, las otras canciones se miden respecto de una media nueva y se divide entre cinco.',
               body, font=11.5 if mobile else 13, color=v.INK, gap=15)
    name = 'arc-variance-decomposition' + ('-mobile' if mobile else '')
    v.save(ops, width, y, name, title, 'Contribuciones por canción y varianza al omitir Fortress.', mobile=mobile)


def build():
    frozen = json.loads(stats.SOURCE.read_text())
    groups = stats.summarize(frozen['rows'])
    omissions = stats.omit_cases(groups)
    v.OUT = HERE / 'specialist_figures'
    v.QA = Path('/private/tmp/qotsa-arc-variance-qa')
    for mobile in (False, True):
        draw_endpoints(groups, mobile)
        draw_variance(groups, omissions, mobile)


if __name__ == '__main__':
    build()
