#!/usr/bin/env python3
"""Rebuild the descriptive context-variance figure from frozen cosine results."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import fmean, pvariance

import renewal_figures as v

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'context-probe-results.json'
WINDOWS = (1, 3, 6)
ENCODERS = ('large', 'small', 'e5', 'tfidf_unigram', 'tfidf')
FORMULATIONS = ('A', 'B')
CASES = {
    'CP01': ('Un-Reborn Again', v.BLUE),
    'CP02': ('I Sat by the Ocean', v.RUST),
    'CP03': ('Fortress', v.TEAL),
    'CP04': ('Feel Good Hit…', v.MUTED),
    'CP05': ('Sick, Sick, Sick', v.MUTED),
    'CP06': ('Villains of Circumstance', v.MUTED),
}


def summarize(rows):
    index = {
        (row['encoder'], row['prototype_set'], row['window'], row['case_id']): row
        for row in rows
    }
    if len(rows) != len(index):
        raise ValueError('Duplicate observations in context probe')

    groups = {}
    for encoder in ENCODERS:
        for formulation in FORMULATIONS:
            for window in WINDOWS:
                changes = []
                for case_id in CASES:
                    row = index[encoder, formulation, window, case_id]
                    early = row['early']['margin_B_minus_A']
                    late = row['late']['margin_B_minus_A']
                    delta = late - early
                    if not isclose(delta, row['delta_margin'], abs_tol=1e-12):
                        raise ValueError(f'Inconsistent paired margin in {case_id}')
                    changes.append({
                        'case_id': case_id, 'early_margin': early, 'late_margin': late,
                        'delta_margin': delta,
                    })
                values = [change['delta_margin'] for change in changes]
                mean = fmean(values)
                for change in changes:
                    change['squared_deviation'] = (change['delta_margin'] - mean) ** 2
                groups[encoder, formulation, window] = {
                    'encoder': encoder, 'prototype_set': formulation, 'window': window,
                    'n': len(values), 'mean_delta_margin': mean,
                    'variance_delta_margin': pvariance(values), 'cases': changes,
                }
    return groups


def omit_cases(groups):
    """Omit the same case at every window before comparing variances."""
    results = {}
    for encoder in ENCODERS:
        for formulation in FORMULATIONS:
            for omitted in CASES:
                variances = {}
                for window in WINDOWS:
                    cases = groups[encoder, formulation, window]['cases']
                    retained = [
                        case['delta_margin'] for case in cases
                        if case['case_id'] != omitted
                    ]
                    variances[window] = pvariance(retained)
                results[encoder, formulation, omitted] = {
                    'encoder': encoder,
                    'prototype_set': formulation,
                    'omitted_case': omitted,
                    'n': len(CASES) - 1,
                    'variances': variances,
                    'peak_window': max(variances, key=variances.__getitem__),
                }
    return results


def number(value, places=3):
    return f'{value:.{places}f}'.replace('.', ',').replace('-', '−')


def draw_example(ops, group, x, y, width, labels, span):
    v.box(ops, x, y, width, 213)
    unit = 'línea' if group['window'] == 1 else 'líneas'
    v.text(ops, x + 14, y + 13, f"{group['window']} {unit}", width - 24,
           font=16, weight='bold')
    x0 = x + (143 if labels else 18)
    def px(delta):
        return x0 + (delta + .04) / .37 * span

    mean = group['mean_delta_margin']
    for tick in (0, .10, .20, .30):
        xx = px(tick)
        v.line(ops, xx, y + 46, xx, y + 157, color=v.GRID)
        v.text(ops, xx - 7, y + 163, number(tick, 1), 26, font=9.5, color=v.MUTED)
    v.line(ops, px(mean), y + 45, px(mean), y + 157, color=v.INK,
           width=1.3, dashed=True)

    for i, change in enumerate(group['cases']):
        name, color = CASES[change['case_id']]
        yy = y + 54 + i * 19
        if labels:
            v.text(ops, x + 12, yy - 6, name, 132, font=10, color=color)
        xx = px(change['delta_margin'])
        v.line(ops, px(mean), yy, xx, yy, color=color, width=1.5)
        v.dot(ops, xx, yy, color, radius=3.5)

    stat = number(group['variance_delta_margin'], 5)
    v.text(ops, x + 14, y + 189, f'Varianza = {stat}', width - 24,
           font=13, weight='bold', color=v.INK)


def draw_encoder(ops, groups, encoder, x, y, width):
    height = 164
    v.box(ops, x, y, width, height)
    v.text(ops, x + 14, y + 11, v.MODEL_NAMES[encoder], width - 24,
           font=13, weight='bold')
    plot_x = (x + 53, x + width * .56, x + width - 27)
    baseline = y + 124

    def py(variance):
        return baseline - variance / .020 * 79

    for tick in (0, .010, .020):
        yy = py(tick)
        v.line(ops, plot_x[0], yy, plot_x[-1], yy, color=v.GRID)
        v.text(ops, x + 13, yy - 5, number(tick), 35, font=9, color=v.MUTED)
    for xx, window in zip(plot_x, WINDOWS):
        v.text(ops, xx - 3, baseline + 10, str(window), 18, font=10, color=v.MUTED)
    for formulation, color in zip(FORMULATIONS, (v.BLUE, v.RUST)):
        points = [
            (xx, py(groups[encoder, formulation, window]['variance_delta_margin']))
            for xx, window in zip(plot_x, WINDOWS)
        ]
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            v.line(ops, x0, y0, x1, y1, color=color, width=1.7, dashed=formulation == 'B')
        for xx, yy in points:
            v.dot(ops, xx, yy, color, radius=3.4, square=formulation == 'B')


def draw_omission(ops, groups, omissions, x, y, width):
    v.box(ops, x, y, width, 164)
    v.text(ops, x + 14, y + 11, 'OpenAI large · redacción I', width - 24,
           font=13, weight='bold')
    positions = (x + 55, x + width * .56, x + width - 38)
    baseline = y + 124

    def py(variance):
        return baseline - variance / .012 * 79

    for tick in (0, .006, .012):
        yy = py(tick)
        v.line(ops, positions[0], yy, positions[-1], yy, color=v.GRID)
        v.text(ops, x + 12, yy - 5, number(tick), 35, font=9, color=v.MUTED)
    for xx, window in zip(positions, WINDOWS):
        v.text(ops, xx - 17, baseline + 10, f'{window} lí.', 35, font=10, color=v.MUTED)

    omission = omissions['large', 'A', 'CP03']['variances']
    complete = [groups['large', 'A', w]['variance_delta_margin'] for w in WINDOWS]
    omitted = [omission[window] for window in WINDOWS]
    for values, color, dashed in ((complete, v.BLUE, False), (omitted, v.RUST, True)):
        points = [(xx, py(value)) for xx, value in zip(positions, values)]
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            v.line(ops, x0, y0, x1, y1, color=color, width=1.7, dashed=dashed)
        for index, ((xx, yy), value) in enumerate(zip(points, values)):
            v.dot(ops, xx, yy, color, radius=3.4, square=dashed)
            above = value < .001 or value >= (complete if dashed else omitted)[index]
            label_y = min(yy + 5, baseline - 13) if not above else yy - 16
            v.text(ops, xx - 19, label_y, number(value, 5), 49, font=9, color=color)


def draw_figure(groups, omissions, *, mobile=False):
    width = 386 if mobile else 1130
    pad = 18 if mobile else 30
    body = width - 2 * pad
    ops = []
    title = 'Cómo cambia la varianza al ampliar el contexto'
    y = v.text(ops, pad, 21, title, body, font=22 if mobile else 32, weight='bold', gap=10)
    y = v.text(ops, pad, y,
               'Margen m = cos B − cos A. Cada punto muestra cuánto cambia ese margen del pasaje temprano al tardío (Δm) en una canción.',
               body, font=12 if mobile else 15, color=v.MUTED, gap=15)
    y = v.text(ops, pad, y, '1   De seis cambios a una varianza', body,
               font=16 if mobile else 21, weight='bold', gap=7)
    y = v.text(ops, pad, y,
               'OpenAI large · redacción I. La línea punteada es la media. Mide la distancia horizontal de cada punto a esa línea, elévala al cuadrado y promedia los seis cuadrados.',
               body, font=11.8 if mobile else 14, color=v.MUTED, gap=12)

    gap = 12
    if mobile:
        for window in WINDOWS:
            draw_example(ops, groups['large', 'A', window], pad, y, body,
                         labels=True, span=body - 160)
            y += 213 + gap
    else:
        label_panel = 390
        other_panels = (body - label_panel - 2 * gap) / 2
        panels = (label_panel, other_panels, other_panels)
        span = min(label_panel - 160, other_panels - 35)
        x = pad
        for window, panel in zip(WINDOWS, panels):
            draw_example(ops, groups['large', 'A', window], x, y, panel,
                         labels=window == WINDOWS[0], span=span)
            x += panel + gap
        y += 228

    y = v.text(ops, pad, y,
               'Con 3 líneas, Fortress se separa de los demás mientras las naves se acercan al cero. La varianza recoge la dispersión de todos los casos.',
               body, font=11.8 if mobile else 14, color=v.MUTED, gap=15)
    y = v.text(ops, pad, y, '2   Quita Fortress y vuelve a calcular', body,
               font=16 if mobile else 21, weight='bold', gap=7)
    y = v.text(ops, pad, y,
               'Azul ● = seis casos. Naranja ■ = cinco casos, sin Fortress en ninguna ventana.',
               body, font=11.8 if mobile else 14, color=v.MUTED, gap=12)
    chart_width = body if mobile else body * .51
    draw_omission(ops, groups, omissions, pad, y, chart_width)
    note_x = pad if mobile else pad + chart_width + 20
    note_y = y + 177 if mobile else y + 10
    note_width = body if mobile else body - chart_width - 20
    three_lines = groups['large', 'A', 3]
    remaining_mean = fmean(
        case['delta_margin'] for case in three_lines['cases'] if case['case_id'] != 'CP03'
    )
    note_y = v.text(
        ops, note_x, note_y,
        f'Con 3 líneas, Fortress está en {number(three_lines["cases"][2]["delta_margin"])}. Al quitarlo, la media baja de {number(three_lines["mean_delta_margin"])} a {number(remaining_mean)}. Se miden de nuevo las distancias a la media y se promedian cinco cuadrados.',
        note_width, font=11.8 if mobile else 14, color=v.INK, gap=9,
    )
    note_y = v.text(
        ops, note_x, note_y,
        'Al retirar Fortress, los dos modelos de OpenAI y las dos referencias léxicas pasan de un máximo a tres líneas a un máximo a una línea, con ambas redacciones.',
        note_width, font=11.8 if mobile else 14, color=v.MUTED, gap=9,
    )
    note_y = v.text(
        ops, note_x, note_y,
        'La caída de E5 también depende de los casos. Al retirar las naves, ambas redacciones tienen su máximo a tres líneas.',
        note_width, font=11.8 if mobile else 14, color=v.MUTED, gap=10,
    )
    y = max(y + 164, note_y) + 16
    y = v.text(ops, pad, y, '3   Misma medida, cinco representaciones', body,
               font=16 if mobile else 21, weight='bold', gap=7)
    y = v.text(ops, pad, y,
               'Eje horizontal: líneas por pasaje. Eje vertical: varianza de Δm. Azul ● = redacción I. Naranja ■ = redacción II.',
               body, font=11.8 if mobile else 14, color=v.MUTED, gap=12)

    columns = 1 if mobile else 3
    panel = (body - (columns - 1) * gap) / columns
    for i, encoder in enumerate(ENCODERS):
        row, col = divmod(i, columns)
        draw_encoder(ops, groups, encoder, pad + col * (panel + gap),
                     y + row * (164 + gap), panel)
    y += ((len(ENCODERS) + columns - 1) // columns) * (164 + gap)
    suffix = '-mobile' if mobile else ''
    v.save(ops, width, y, 'context-variance' + suffix, title,
           'Varianza descriptiva del cambio temprano–tardío de margen por contexto.',
           mobile=mobile)


def build():
    source = SOURCE.read_bytes()
    groups = summarize(json.loads(source)['rows'])
    omissions = omit_cases(groups)
    v.OUT = HERE / 'specialist_figures'
    v.QA = Path('/private/tmp/qotsa-context-variance-qa')
    for mobile in (False, True):
        draw_figure(groups, omissions, mobile=mobile)
    output = {
        'schema': 'qotsa-paired-context-variance-v1',
        'source': SOURCE.name,
        'source_sha256': sha256(source).hexdigest(),
        'statistic': 'population_variance_across_six_fixed_case_deltas',
        'delta_definition': '(cos_B - cos_A)_late - (cos_B - cos_A)_early',
        'variance_definition': 'sum((delta - mean_delta)^2) / n',
        'excluded_control': 'window=0 is the identical isolated word by design',
        'groups': list(groups.values()),
        'sensitivity': {
            'design': 'one case removed in all three windows for each encoder and formulation',
            'omissions': list(omissions.values()),
        },
        'layout_checks': v.LAYOUT_CHECKS,
    }
    (HERE / 'context-variance.json').write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + '\n'
    )


if __name__ == '__main__':
    build()
