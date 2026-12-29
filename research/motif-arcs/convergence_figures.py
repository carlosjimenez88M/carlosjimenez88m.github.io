"""Scientific figures for separating semantic echoes from agreement of ideas.

Only privacy-safe derived inputs are read. No new model calls, lyric excerpts,
new segmentations, or reference labels are introduced by this script.

Captions and limits are exported through CAPTIONS for the article builders.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import figures as f

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
SMALL = '#247F83'
LARGE = '#7653A1'
GOLD = '#AD771F'
OPENAI_ONLY = '#D39B44'
ANTHROPIC_ONLY = '#8668B0'
BOTH = '#258A80'
MOTIF_ES = {'bond': 'Vínculo', 'control': 'Control', 'autonomy': 'Autonomía'}
POLICY_ES = {'endpoints': 'Dos pasajes elegidos', 'ordered_song': 'Todos los bloques retenidos'}
MECHANISM = {
    'love_constant': 'Reafirmación del afecto',
    'dance_discovery': 'El afecto se reconoce explícitamente',
    'love_uncertainty': 'Apego presente; futuro incierto',
    'nowhere_valuation': 'Cambia la valoración de una condición',
    'master_address': 'Persiste el mandato; aparece el reclamo',
    'sanitarium_plea': 'Persiste la petición; cambia su contexto',
    'hp_autonomy': 'Autonomía atribuida; oferta del observador',
    'puesto_reply': 'Compromiso y negativa entre voces',
}
CAPTIONS = {
    'convergence-trajectories.svg': (
        'Cada punto compara un bloque con la primera aparición elegida, en el espacio original de 1.024 dimensiones. '
        'Las curvas de small y large comparten escala; los círculos señalan la pareja estudiada. '
        'Un descenso es menor similitud con esa referencia; no mide desacuerdo, emoción ni cambio de postura. '
        'Las zonas grises quedan fuera de la pareja. Las líneas sólo ayudan a seguir el orden de los bloques.'),
    'convergence-endpoints.svg': (
        'La similitud de los dos pasajes elegidos se presenta junto al mecanismo interpretativo propuesto por el autor. '
        'Una similitud alta puede acompañar constancia, reclamo o negativa entre voces. '
        'Los mecanismos no son etiquetas de referencia independientes; los modelos no comparten una escala calibrada de significado.'),
    'convergence-agreement.svg': (
        'Acuerdo exacto entre dos lectores de ocho parejas fijas, separado por campo y por contexto. '
        'Con todos los bloques retenidos coinciden en 8/8 relaciones, 7/8 voces y 2/8 etiquetas de suceso. '
        'La última variable mezcla realización y presentación: un hecho puede ser recordado o citado, por lo que las categorías no son conceptualmente excluyentes. '
        'Acuerdo no es precisión ni estos ocho casos constituyen una muestra aleatoria.'),
    'convergence-theme-overlap.svg': (
        'Co-selección de tres categorías temáticas en las mismas canciones por dos proveedores. '
        'Cada tramo cuenta canciones, una vez por categoría y lector, con direcciones de apoyo válidas. '
        'Unión/N muestra cuántas canciones seleccionó al menos un lector; Jaccard es intersección/unión. '
        'No seleccionar una categoría no prueba su ausencia; la tarea pedía motivos salientes y las categorías podían coexistir.'),
}


def read(path):
    return json.loads(path.read_text())


def inputs():
    analysis = read(RESULTS / 'convergence-analysis.json')
    cases = read(HERE / 'extension-cases.json')
    notes = {r['case_id']: r for r in read(HERE / 'close-reading-notes.es.json')['cases']}
    songs = {s['song_id']: s for s in read(RESULTS / 'songs.json')}
    return analysis, cases, notes, songs


def clean(ax):
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def legend_models(fig, y):
    fig.legend(handles=[
        Line2D([0], [0], color=SMALL, marker='o', markersize=4, lw=1.7, label='text-embedding-3-small'),
        Line2D([0], [0], color=LARGE, marker='s', markersize=4, lw=1.7, ls='--', label='text-embedding-3-large'),
        Line2D([0], [0], color=GOLD, marker='o', markersize=8, lw=0, markerfacecolor='none', label='Pasajes elegidos'),
    ], loc='upper left', bbox_to_anchor=(.065, y), ncol=3, frameon=False, fontsize=9, borderaxespad=0)


def trajectories():
    a, cases, notes, songs = inputs()
    gg = {(g['case_id'], g['model']): g for g in a['embedding_trajectories']['profiles']}
    fig, axes = plt.subplots(4, 2, figsize=(15.3, 14.7), sharey=True)
    fig.suptitle('¿Cuánto se parece cada bloque al primer pasaje elegido?',
                 x=.065, y=.994, ha='left', fontsize=20, weight='bold')
    fig.text(.065, .962, 'Ocho canciones · referencia fija dentro de cada canción · similitud coseno en el espacio original',
             color=f.MUTED, fontsize=10)
    legend_models(fig, .945)
    for ax, c in zip(axes.flat, cases):
        g = gg[(c['case_id'], 'small')]
        ids = g['block_ids']
        first, ret = ids.index(c['first']), ids.index(c['return'])
        n = len(ids)
        x = np.arange(1, n + 1)
        if first:
            ax.axvspan(.5, first + .5, color='#F1F3F6', zorder=0)
        if ret < n - 1:
            ax.axvspan(ret + 1.5, n + .5, color='#F1F3F6', zorder=0)
        for model, color, marker, ls in [('small', SMALL, 'o', '-'), ('large', LARGE, 's', '--')]:
            y = np.clip(np.asarray(gg[(c['case_id'], model)]['cosine_to_first_target']), -1, 1)
            ax.plot(x, y, marker=marker, ms=3.7, color=color, lw=1.6, ls=ls, alpha=.95, zorder=3)
            ax.scatter(x[[first, ret]], y[[first, ret]], s=110, facecolors='none',
                       edgecolors=GOLD, lw=1.2, zorder=4)
        ax.axvline(first + 1, color=GOLD, lw=.8, ls=':', zorder=1)
        ax.axvline(ret + 1, color=GOLD, lw=.8, ls=':', zorder=1)
        song = songs[c['song_id']]
        title = textwrap.fill(song['title'], 47)
        ax.set_title(title, fontsize=11.2, loc='left', weight='bold', color=f.ALBUM[song['album_id']], pad=27)
        ax.text(0, 1.045, MECHANISM[c['case_id']], transform=ax.transAxes,
                fontsize=8.3, color=f.MUTED, va='bottom')
        ax.text(.02, .04, f"{c['first']} → {c['return']}", transform=ax.transAxes,
                color=f.MUTED, fontsize=8, bbox={'facecolor': 'white', 'alpha': .88, 'pad': 2, 'edgecolor': 'none'})
        ax.set_xlim(.5, 13.5)
        ax.set_ylim(0, 1.055)
        ax.set_xticks(range(1, 14))
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.grid(axis='y', color=f.GRID, lw=.7)
        ax.tick_params(labelsize=8)
        clean(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel('Coseno con el primer pasaje', fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel('Posición del bloque dentro de la canción', fontsize=9)
    fig.text(.065, .034, 'Menor similitud con la referencia no equivale a oposición de ideas. El primer pasaje siempre tiene coseno 1 consigo mismo.',
             fontsize=9, color=f.MUTED)
    fig.text(.065, .016, 'Bloques de hasta seis líneas retenidas; omiten líneas de una palabra. Las curvas no son arcos emocionales ni un test causal del orden.',
             fontsize=9, color=f.MUTED)
    fig.subplots_adjust(left=.075, right=.985, top=.865, bottom=.085, wspace=.16, hspace=.60)
    f.save(fig, 'convergence-trajectories.svg')


def endpoints():
    a, cases, notes, songs = inputs()
    gg = {(g['case_id'], g['model']): g for g in a['embedding_trajectories']['profiles']}
    fig, ax = plt.subplots(figsize=(15.2, 8.5))
    fig.suptitle('Una misma cercanía puede acompañar ideas distintas', x=.04, y=.985,
                 ha='left', fontsize=20, weight='bold')
    fig.text(.04, .930, 'Dos pasajes por canción · el mecanismo de lectura se muestra junto a la geometría, sin convertirlo en otro puntaje',
             color=f.MUTED, fontsize=10)
    for i, c in enumerate(cases):
        lo = gg[(c['case_id'], 'small')]['endpoint_cosine']
        la = gg[(c['case_id'], 'large')]['endpoint_cosine']
        ax.plot([lo, la], [i, i], color='#C4CDD8', lw=1.5, zorder=1)
        for model, value, offset, color, marker in [('small', lo, -.12, SMALL, 'o'), ('large', la, .12, LARGE, 's')]:
            ax.scatter(value, i + offset, s=43, marker=marker, color=color, edgecolors='white', lw=.6, zorder=3)
            ax.text(value - .018, i + offset, f'{value:.3f}', ha='right', va='center', fontsize=8, color=color)
        ax.text(1.025, i - .11, MECHANISM[c['case_id']], transform=ax.get_yaxis_transform(),
                ha='left', va='center', fontsize=9.5, color=f.INK)
        ax.text(1.025, i + .19, f"{c['first']} → {c['return']}", transform=ax.get_yaxis_transform(),
                ha='left', va='center', fontsize=8, color=f.MUTED)
        if i in [1, 3, 5]:
            ax.axhline(i + .5, color=f.GRID, lw=1)
    ax.set_yticks(range(8), [textwrap.fill(songs[c['song_id']]['title'], 30) for c in cases], fontsize=9)
    ax.set_ylim(7.55, -.6)
    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel('Coseno entre los pasajes elegidos · cada modelo conserva su escala', fontsize=9)
    ax.grid(axis='x', color=f.GRID, lw=.7)
    clean(ax)
    fig.legend(handles=[
        Line2D([0], [0], color='none', marker='o', markerfacecolor=SMALL, label='text-embedding-3-small'),
        Line2D([0], [0], color='none', marker='s', markerfacecolor=LARGE, label='text-embedding-3-large'),
    ], loc='upper left', bbox_to_anchor=(.262, .896), ncol=2, frameon=False, fontsize=9)
    fig.text(.04, .045, 'Los mecanismos son lecturas editoriales de casos seleccionados; no son una referencia independiente para medir precisión.',
             fontsize=9, color=f.MUTED)
    fig.text(.04, .020, 'Los bloques pueden reunir varias proposiciones o voces. Una similitud alta no identifica qué proposición se mantiene ni quién la sostiene.',
             fontsize=9, color=f.MUTED)
    fig.subplots_adjust(left=.265, right=.665, top=.805, bottom=.14)
    f.save(fig, 'convergence-endpoints.svg')


def agreement():
    a, _, _, _ = inputs()
    policies = {(r['policy'], r['field']): r for r in a['agreement']['summary']}
    fields = [
        ('relation', 'Relación del retorno', '¿Se conserva o se recontextualiza?'),
        ('voice', 'Voz de los pasajes', '¿Habla el mismo papel o uno distinto?'),
        ('event', 'Etiqueta del suceso', '¿Qué clase de cambio se afirma?'),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 7.7), sharex=True, sharey=True)
    fig.suptitle('Coincidir en la relación no resuelve toda la interpretación', x=.055, y=.986,
                 ha='left', fontsize=19, weight='bold')
    fig.text(.055, .930, 'Acuerdo exacto OpenAI–Anthropic en ocho parejas fijas · mismos casos, dos contextos · no mide precisión',
             fontsize=10, color=f.MUTED)
    colors = {'endpoints': '#D49B45', 'ordered_song': BOTH}
    for ax, (field, title, subtitle) in zip(axes, fields):
        for y, policy in enumerate(['endpoints', 'ordered_song']):
            row = policies[(policy, field)]
            n, total = row['agreement_n'], row['eligible_pairs']
            ax.barh(y, total, height=.42, color='#EDF1F5', zorder=1)
            ax.barh(y, n, height=.42, color=colors[policy], zorder=2)
            ax.text(n + .15, y, f'{n}/{total}', va='center', fontsize=12, weight='bold', color=f.INK)
        ax.set_title(title, loc='left', fontsize=12, weight='bold', pad=35)
        ax.text(0, 1.075, subtitle, transform=ax.transAxes, fontsize=8.5, color=f.MUTED)
        ax.set_xlim(0, 9.4)
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_xlabel('Parejas con la misma etiqueta', fontsize=9)
        ax.set_yticks([0, 1], ['Sólo los dos pasajes', 'Todos los bloques'])
        ax.set_ylim(1.55, -.55)
        ax.grid(axis='x', color=f.GRID, lw=.7)
        clean(ax)
    fig.text(.055, .29, 'La variable «suceso» necesita dos preguntas separadas', fontsize=12, weight='bold')
    fig.text(.055, .232, 'Realización: ¿ocurrió, se desea o se imagina?\nPresentación: ¿se cuenta, se cita o se recuerda?',
             fontsize=10.2, linespacing=1.55, color=f.INK)
    fig.text(.52, .232, 'El esquema original exigía una sola etiqueta:\nactual / hypothetical / quoted / recalled / none.',
             fontsize=10.2, linespacing=1.55, color=f.MUTED)
    fig.text(.055, .113, 'Algo ocurrido puede estar recordado o citado. El desacuerdo mezcla diferencias de lectura con una clasificación que obliga a elegir entre ejes compatibles.',
             fontsize=9.5, color=f.MUTED)
    fig.text(.055, .059, 'La coincidencia 8/8 no valida una interpretación literaria. Estos casos fueron elegidos después del piloto; no son ocho pruebas independientes de generalización.',
             fontsize=9, color=f.MUTED)
    fig.subplots_adjust(left=.13, right=.985, top=.75, bottom=.41, wspace=.30)
    f.save(fig, 'convergence-agreement.svg')


def theme_overlap():
    a, _, _, _ = inputs()
    albums = read(HERE / 'albums.json')
    profiles = {(r['album_id'], r['motif']): r for r in a['motif_coselection']['by_album_motif']}
    fig, ax = plt.subplots(figsize=(14.6, 10.5))
    fig.suptitle('¿Los dos lectores seleccionan el mismo tema en las mismas canciones?',
                 x=.055, y=.988, ha='left', fontsize=19, weight='bold')
    fig.text(.055, .943, 'Intersección y diferencias dentro de tres categorías fijas · una canción puede contribuir a varias categorías',
             color=f.MUTED, fontsize=10)
    rows = []
    ys = []
    for j, album in enumerate(albums):
        pp = profiles[(album['id'], 'bond')]
        total = pp['lyrical_tracks']
        for k, motif in enumerate(['bond', 'control', 'autonomy']):
            y = j * 4 + k
            selected = profiles[(album['id'], motif)]['selected_song_ids']
            aa = set(selected['openai'])
            bb = set(selected['anthropic'])
            both, only_a, only_b = len(aa & bb), len(aa - bb), len(bb - aa)
            union = len(aa | bb)
            rows.append({'album_id': album['id'], 'motif': motif, 'both': both, 'openai_only': only_a,
                         'anthropic_only': only_b, 'union': union, 'total': total,
                         'jaccard': both / union if union else None})
            ys.append(y)
            left = 0
            for count, color in [(both, BOTH), (only_a, OPENAI_ONLY), (only_b, ANTHROPIC_ONLY)]:
                width = 100 * count / total
                if count:
                    ax.barh(y, width, left=left, height=.58, color=color, edgecolor='white', lw=.6)
                    ax.text(left + width / 2, y, str(count), ha='center', va='center', fontsize=8.5,
                            color='white' if color == BOTH or color == ANTHROPIC_ONLY else f.INK, weight='bold')
                left += width
            ax.text(1.045, y, f'{union}/{total}', transform=ax.get_yaxis_transform(), va='center', fontsize=9.2, ha='center')
            ax.text(1.225, y, f'{both / union:.2f}' if union else '—', transform=ax.get_yaxis_transform(), va='center', fontsize=9.2, ha='center')
        ax.text(-.285, j * 4 - .56, album['title'] + f" · {album['year']}",
                transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=10.6, weight='bold',
                color=f.ALBUM[album['id']])
        if j < 3:
            ax.axhline(j * 4 + 2.8, color=f.GRID, lw=.9, xmin=-.2, xmax=1)
    ax.set_yticks(ys, [MOTIF_ES[r['motif']] for r in rows], fontsize=9)
    ax.set_ylim(14.7, -1.35)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ['0%', '25%', '50%', '75%', '100%'])
    ax.set_xlabel('Canciones del disco · el número dentro de cada tramo es un recuento', fontsize=9)
    ax.text(1.045, -1.02, 'Unión / N', transform=ax.get_yaxis_transform(), ha='center', fontsize=9.3, weight='bold')
    ax.text(1.225, -1.02, 'Jaccard', transform=ax.get_yaxis_transform(), ha='center', fontsize=9.3, weight='bold')
    ax.grid(axis='x', color=f.GRID, lw=.6)
    clean(ax)
    fig.legend(handles=[
        Line2D([0], [0], color=BOTH, lw=8, label='Ambos'),
        Line2D([0], [0], color=OPENAI_ONLY, lw=8, label='Sólo OpenAI'),
        Line2D([0], [0], color=ANTHROPIC_ONLY, lw=8, label='Sólo Anthropic'),
    ], loc='upper left', bbox_to_anchor=(.27, .914), ncol=3, frameon=False, fontsize=9)
    fig.text(.055, .062, 'Jaccard = canciones seleccionadas por ambos / canciones seleccionadas por al menos uno. Sólo se cuentan motivos con direcciones de apoyo válidas.',
             fontsize=9, color=f.MUTED)
    fig.text(.055, .035, 'No seleccionar ≠ ausencia del tema. Se pidieron motivos salientes; el gráfico mide coincidencia de selección, no verdad ni calidad de un proveedor.',
             fontsize=9, color=f.MUTED)
    fig.subplots_adjust(left=.275, right=.775, top=.85, bottom=.13)
    f.save(fig, 'convergence-theme-overlap.svg')


def main():
    f.set_style()
    trajectories()
    endpoints()
    agreement()
    theme_overlap()
    for name, caption in CAPTIONS.items():
        print(name + ': ' + caption)


if __name__ == '__main__':
    main()
