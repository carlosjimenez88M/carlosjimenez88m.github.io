#!/usr/bin/env python3
"""Build the six-topic figures and a local song-level evidence explorer."""
from html import escape
from itertools import combinations
import json

from thematic_atlas import (
    BLUE, EMPTY, INK, MUTED, OUT, PAPER, PROVIDERS, RULE, RUST, SHORT_ALBUMS,
    TEAL, Figure, load,
)

LABELS = {
    'ST01': 'Posesión y retención',
    'ST02': 'Amparo ofrecido',
    'ST03': 'Rastros del vínculo',
    'ST04': 'Credibilidad, secreto y promesa',
    'ST05': 'El yo y el éxito como precio',
    'ST06': 'Remedio e intervención',
}
READERS = dict(zip(PROVIDERS, ('Mini', 'Haiku'), strict=True))
COLORS = dict(zip(PROVIDERS, (BLUE, RUST), strict=True))
CALLOUTS = {
    'ST01': (2017, ('both',)),
    'ST02': (2017, ('both', 'either')),
    'ST03': (2023, PROVIDERS),
    'ST04': (2013, ('both',)),
    'ST05': (2000, PROVIDERS),
    'ST06': (2023, ('both', 'either')),
}
SERIES_NAMES = {**READERS, 'both': 'en ambos', 'either': 'en al menos uno'}


def load_data():
    songs = load('songs.json')
    rows = load('subtopic-readings.json')['rows']
    analysis = load('subtopic-analysis.json')
    invalid = {
        (issue['song_id'], issue['provider'], issue['subtopic_id'])
        for issue in analysis['field_validation']['excluded_mechanism_fields']
    }
    blank = {
        (issue['song_id'], issue['provider'], issue['address'])
        for issue in analysis['field_validation']['excluded_empty_source_references']
    }
    by_song = {song['song_id']: {} for song in songs}
    for row in rows:
        song_id, provider = row['song_id'], row['provider']
        judgments = {}
        for topic in row['parsed']['subtopics']:
            topic_id = topic['id']
            judgments[topic_id] = {
                'status': topic['status'],
                'mechanism': topic['mechanism']
                if (song_id, provider, topic_id) not in invalid else '',
                'development': topic['development'],
                'evidence': [
                    addr for addr in topic['evidence']
                    if (song_id, provider, addr) not in blank
                ],
                'counterevidence': [
                    addr for addr in topic['counterevidence']
                    if (song_id, provider, addr) not in blank
                ],
            }
        assert set(judgments) == set(LABELS)
        assert provider not in by_song[song_id]
        by_song[song_id][provider] = judgments
    assert len(songs) == 88
    assert all(set(readers) == set(PROVIDERS) for readers in by_song.values())
    return [
        dict(id=song['song_id'], title=song['title'], year=song['year'],
             position=song['position'], readers=by_song[song['song_id']])
        for song in sorted(songs, key=lambda s: (s['year'], s['position']))
    ], analysis['subtopics']


def present_sets(songs, topic, provider):
    return {
        song['id'] for song in songs
        if song['readers'][provider][topic]['status'] == 'present'
    }


def timeline(songs, analysis):
    result = {}
    for topic in analysis:
        topic_id = topic['id']
        cells = []
        for cell in topic['albums']:
            album = [s for s in songs if s['year'] == cell['year']]
            mini, haiku = (present_sets(album, topic_id, provider) for provider in PROVIDERS)
            assert (len(album), len(mini & haiku), len(mini | haiku)) == (
                cell['n'], cell['present_both'], cell['present_either']
            )
            assert all(
                len(positive) == cell['providers'][provider]['present']
                for provider, positive in zip(PROVIDERS, (mini, haiku), strict=True)
            )
            cells.append({
                'year': cell['year'], 'n': len(album),
                'both': len(mini & haiku), 'either': len(mini | haiku),
                'openai': len(mini), 'anthropic': len(haiku),
            })
        result[topic_id] = cells
    return result


def cooccurrence(songs):
    present = {
        (provider, topic): present_sets(songs, topic, provider)
        for provider in PROVIDERS for topic in LABELS
    }
    result = {}
    for a, b in combinations(LABELS, 2):
        pair = {}
        joint = []
        for provider in PROVIDERS:
            left, right = present[provider, a], present[provider, b]
            intersection, union = left & right, left | right
            joint.append(intersection)
            pair[provider] = {
                'both': len(intersection), 'either': len(union),
                'left': len(left), 'right': len(right),
                'independent_expected_both': len(left) * len(right) / len(songs),
            }
        pair['shared_songs'] = sorted(joint[0] & joint[1])
        result[f'{a}:{b}'] = pair
    return result


def line(figure, x1, y1, x2, y2, color, width=1, dash='', tooltip=None):
    opening = (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
               f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"')
    if tooltip:
        figure.parts.append(f'{opening}><title>{escape(tooltip)}</title></line>')
    else:
        figure.parts.append(f'{opening}/>')


def timeline_figure(data, mobile):
    width, height = (410, 1605) if mobile else (1080, 887)
    margin = 17 if mobile else 26
    f = Figure(
        width, height, 'Seis subtemas a través de ocho discos',
        'Cada panel compara la proporción marcada presente por Mini y Haiku. '
        'El segmento vertical une la proporción que marcaron ambos con la que '
        'marcó al menos uno. El eje usa la misma escala en los seis paneles.',
    )
    f.text(margin, 34, 'Seis subtemas, ocho discos', 25 if mobile else 30, weight=700)
    f.text(margin, 57, 'Porcentaje de letras marcadas como presentes', 13, MUTED)
    for x, color, label, dash in (
        (margin, BLUE, 'Mini', ''), (margin + 82, RUST, 'Haiku', '4 3'),
        (margin + 170, TEAL, 'Ambos → al menos uno', ''),
    ):
        line(f, x, 76, x + 22, 76, color, 3, dash)
        f.text(x + 28, 80, label, 11, MUTED)
    f.text(margin, 101, 'Bajo cada año, número de letras del disco.', 11, MUTED)
    columns = 1 if mobile else 2
    panel_width = (width - 2 * margin - (columns - 1) * 14) / columns
    for index, (topic, cells) in enumerate(data.items()):
        x = margin + index % columns * (panel_width + 14)
        y = 116 + index // columns * 238
        f.rect(x, y, panel_width, 225, EMPTY, 9)
        f.text(x + 14, y + 23, f'{topic[-2:]}  {LABELS[topic]}', 15, weight=700)
        left, right, top, bottom = x + 45, x + panel_width - 21, y + 42, y + 157
        positions = [left + i * (right - left) / 7 for i in range(8)]
        for pct in (0, 50, 100):
            yy = bottom - (bottom - top) * pct / 100
            line(f, left, yy, right, yy, RULE)
            f.text(left - 6, yy + 3, f'{pct}', 10, MUTED, anchor='end')
        points = {provider: [] for provider in PROVIDERS}
        for xx, cell in zip(positions, cells, strict=True):
            heights = {
                key: bottom - (bottom - top) * cell[key] / cell['n']
                for key in (*PROVIDERS, 'both', 'either')
            }
            tooltip = (
                f'{cell["year"]} · {LABELS[topic]} · Mini {cell["openai"]}/{cell["n"]} · '
                f'Haiku {cell["anthropic"]}/{cell["n"]} · Ambos {cell["both"]}/{cell["n"]} · '
                f'Al menos uno {cell["either"]}/{cell["n"]}'
            )
            if cell['both'] == cell['either']:
                line(f, xx - 7, heights['both'], xx + 7, heights['both'],
                     TEAL, 1.5, tooltip=tooltip)
            else:
                f.rect(xx - 5, heights['either'], 10, heights['both'] - heights['either'],
                       '#a3c9bb', 2, tooltip=tooltip)
            for provider in PROVIDERS:
                points[provider].append((xx, heights[provider]))
            f.text(xx, bottom + 17, f'{cell["year"]}', 10, MUTED, anchor='middle')
            f.text(xx, bottom + 33, cell['n'], 10, MUTED, anchor='middle')
        for provider, series in points.items():
            dash = '4 3' if provider == 'anthropic' else ''
            for (x1, y1), (x2, y2) in zip(series, series[1:]):
                line(f, x1, y1, x2, y2, COLORS[provider], 1.7, dash)
            for xx, yy in series:
                # Distinct hollow and filled markers preserve exact overlap.
                if provider == 'openai':
                    f.rect(xx - 3.5, yy - 3.5, 7, 7, BLUE, 3.5)
                else:
                    f.rect(xx - 2.5, yy - 2.5, 5, 5, PAPER, 0, RUST)
        callout_year, metrics = CALLOUTS[topic]
        callout = next(cell for cell in cells if cell['year'] == callout_year)
        counts = ' · '.join(
            f'{callout[metric]}/{callout["n"]} {SERIES_NAMES[metric]}' for metric in metrics
        )
        f.text(x + 14, y + 212, f'{callout_year} · {counts}', 11, INK, 600)
    note_y = 116 + ((len(data) + columns - 1) // columns) * 238 + 11
    f.text(margin, note_y, 'Tramo vertical: desacuerdo. Raya horizontal: mismas letras.', 11, MUTED)
    f.text(margin, note_y + 17, 'Los discos están equiespaciados en orden de publicación.', 11, MUTED)
    f.save('subtopics-timeline', mobile)


def pairs_figure(pairs, mobile):
    width, height = (410, 875) if mobile else (930, 560)
    margin = 20 if mobile else 34
    f = Figure(
        width, height, 'Qué subtemas aparecen juntos',
        'Dos matrices triangulares muestran para cada lector el número de letras '
        'con ambos subtemas sobre las que tienen al menos uno. El color usa una '
        'escala común. Los numeradores y denominadores se imprimen en las celdas.',
    )
    f.text(margin, 35, 'Qué subtemas aparecen juntos', 24 if mobile else 29, weight=700)
    f.text(margin, 59, 'En cada celda, ambos temas / al menos uno.', 13, MUTED)
    f.text(margin, 78, 'El color crece con esa proporción en una escala común.', 11, MUTED)
    for panel, provider in enumerate(PROVIDERS):
        x = margin if mobile else margin + panel * 423
        y = 103 + panel * 305 if mobile else 111
        step = 54 if mobile else 60
        f.text(x, y + 15, READERS[provider], 17, COLORS[provider], 700)
        for col, topic in enumerate(LABELS):
            f.text(x + 36 + col * step + step / 2, y + 38, topic[-2:], 12, MUTED, anchor='middle')
        for row, a in enumerate(LABELS):
            f.text(x + 24, y + 61 + row * 35, a[-2:], 12, MUTED, anchor='end')
            for col, b in enumerate(LABELS):
                if row >= col:
                    continue
                cell = pairs[f'{a}:{b}'][provider]
                count, union = cell['both'], cell['either']
                frac = count / union
                cell_x, cell_y = x + 36 + col * step, y + 45 + row * 35
                f.rect(cell_x, cell_y, step - 3, 31, PAPER, 4, RULE)
                f.parts.append(
                    f'<rect x="{cell_x}" y="{cell_y}" width="{step - 3}" height="31" '
                    f'rx="4" fill="{COLORS[provider]}" opacity="{0.08 + 0.9 * frac:.3f}"/>'
                )
                f.text(cell_x + (step - 3) / 2, cell_y + 20, f'{count}/{union}',
                       12, INK, 600, anchor='middle')
    key_y = 710 if mobile else 404
    for index, (topic, label) in enumerate(LABELS.items()):
        x = margin if mobile else margin + (index // 3) * 423
        yy = key_y + (index if mobile else index % 3) * 18
        f.text(x, yy, f'{topic[-2:]}  {label}', 12, MUTED)
    last_y = 837 if mobile else 491
    f.text(margin, last_y, 'Cada letra cuenta una vez por lector y par de temas.', 11, MUTED)
    f.text(margin, last_y + 17, 'La proporción también depende de la frecuencia de cada etiqueta.', 11, MUTED)
    f.save('subtopics-pairs', mobile)


EXPLORER = '''<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Subtemas y evidencia por canción</title>
<style>
* { box-sizing: border-box; }
body { margin: 0; background: #fbfaf6; color: #24343a; font: 1rem/1.55 system-ui, sans-serif; }
main { max-width: 72rem; margin: auto; padding: 2.5rem clamp(1rem, 4vw, 3rem); }
h1 { font-size: clamp(1.8rem, 4vw, 3rem); line-height: 1.12; margin-bottom: .6rem; }
h2 { font-size: 1.23rem; margin-top: 1.7rem; }
a { color: #305d8a; }
p { max-width: 77ch; }
fieldset { border: 1px solid #cdd8d4; border-radius: .6rem; padding: 1rem; }
.controls { display: grid; grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr)); gap: 1rem; }
label, select { display: block; width: 100%; }
select { font: inherit; padding: .4rem; background: white; border: 1px solid #95a6a0; border-radius: .25rem; }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(12rem, 1fr)); gap: .65rem; }
.stats p { margin: 0; padding: .75rem; background: #e9eeea; border-radius: .4rem; }
.stats strong { display: block; font-size: 1.2rem; }
table { width: 100%; border-collapse: collapse; text-align: left; }
th, td { padding: .7rem; border-bottom: 1px solid #cdd8d4; vertical-align: top; }
thead { background: #e9eeea; }
small { color: #52666e; }
details { margin: .2rem 0; }
summary { cursor: pointer; }
.code { font: .82rem ui-monospace, monospace; overflow-wrap: anywhere; }
#table-wrap { overflow: auto; }
</style>
</head>
<body>
<main>
<p><a href="../../index.html">Volver al artículo</a></p>
<h1>Subtemas y evidencia por canción</h1>
<p>Compara dos lecturas automáticas de 88 letras. Puedes seguir una etiqueta, buscar la
coocurrencia de dos o abrir los juicios por canción. Los identificadores remiten a los pasajes
citados por cada lector. El corpus registra detecciones, ambigüedad y ausencia.</p>
<fieldset>
<legend>Selecciona qué comparar</legend>
<div class="controls">
<label>Subtema principal <select id="topic"></select></label>
<label>Segundo subtema <select id="partner"></select></label>
<label>Álbum <select id="year"></select></label>
<label>Mostrar canciones <select id="filter">
<option value="all">Todas</option>
<option value="shared">Detectadas por ambos</option>
<option value="split">Detectadas por un solo lector</option>
<option value="neither">Sin detección de ninguno</option>
</select></label>
</div>
</fieldset>
<h2>Detección en el álbum o corpus seleccionado</h2>
<div class="stats" id="stats" aria-live="polite"></div>
<p id="jaccard"></p>
<h2 id="caption"></h2>
<div id="table-wrap" tabindex="0" role="region" aria-label="Juicios por canción">
<table aria-labelledby="caption">
<thead><tr><th scope="col">Canción</th><th scope="col">Mini</th><th scope="col">Haiku</th></tr></thead>
<tbody id="rows"></tbody>
</table>
</div>
<p><small>Los mecanismos y tipos de desarrollo son las etiquetas originales de la rúbrica.
Las referencias vacías y los mecanismos fuera de vocabulario quedan fuera de esta vista.</small></p>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const {songs, topics, albums} = JSON.parse(document.querySelector("#data").textContent);
const $ = id => document.getElementById(id);
const providers = ["openai", "anthropic"];
const statusNames = {present: "Presente", ambiguous: "Ambiguo", absent: "Ausente"};

function option(select, value, label) {
  select.add(new Option(label, value));
}

function el(tag, label) {
  const node = document.createElement(tag);
  if (label !== undefined) node.textContent = label;
  return node;
}

option($("year"), "", "Todos los discos");
for (const [year, album] of Object.entries(albums)) option($("year"), year, album);
option($("partner"), "", "Ninguno");
for (const [id, name] of Object.entries(topics)) {
  option($("topic"), id, name);
  option($("partner"), id, name);
}

function judgment(readers, ids) {
  return ids.every(id => readers[id].status === "present");
}

function evidence(topic, entry) {
  const details = el("details");
  details.append(el("summary", topics[topic] + " · " + statusNames[entry.status]));
  if (entry.status !== "absent") {
    const attributes = [entry.mechanism, entry.development].filter(Boolean);
    details.append(el("p", attributes.join(" · ")));
  }
  for (const [kind, label] of [["evidence", "Apoyo"], ["counterevidence", "Contraevidencia"]]) {
    if (!entry[kind].length) continue;
    const line = el("p", label + " ");
    const addresses = el("span", entry[kind].join(" · "));
    addresses.className = "code";
    line.append(addresses);
    details.append(line);
  }
  return details;
}

function render() {
  const main = $("topic").value;
  const partner = $("partner");
  for (const item of partner.options) item.disabled = item.value === main;
  if (partner.value === main) partner.value = "";
  const ids = [main, partner.value].filter(Boolean);
  const year = $("year").value;
  const album = songs.filter(song => !year || String(song.year) === year);
  const rows = album.map(song => {
    const [mini, haiku] = providers.map(provider => judgment(song.readers[provider], ids));
    return {song, mini, haiku};
  });
  const summary = [
    ["Mini", row => row.mini],
    ["Haiku", row => row.haiku],
    ["Ambos lectores", row => row.mini && row.haiku],
    ["Un solo lector", row => row.mini !== row.haiku],
  ];
  $("stats").replaceChildren(...summary.map(([name, include]) => {
    const card = el("p");
    card.append(el("strong", rows.filter(include).length + " / " + album.length), name);
    return card;
  }));
  if (ids.length === 2) {
    const fractions = providers.map(provider => {
      const union = album.filter(song => ids.some(id => song.readers[provider][id].status === "present"));
      const intersection = union.filter(song => judgment(song.readers[provider], ids));
      const [left, right] = ids.map(id =>
        album.filter(song => song.readers[provider][id].status === "present").length
      );
      if (!union.length) return "sin detecciones";
      const expected = (left * right / album.length).toLocaleString("es", {maximumFractionDigits: 1});
      return intersection.length + "/" + union.length +
        " (" + expected + " coincidencias esperadas si las etiquetas se repartieran de forma independiente)";
    });
    $("jaccard").textContent =
      "Coocurrencia por lector, ambas etiquetas entre las letras con al menos una. Mini " +
      fractions[0] + " · Haiku " + fractions[1] + ".";
  } else {
    $("jaccard").textContent = "";
  }
  const include = {
    all: () => true,
    shared: row => row.mini && row.haiku,
    split: row => row.mini !== row.haiku,
    neither: row => !row.mini && !row.haiku,
  };
  const visible = rows.filter(include[$("filter").value]);
  $("caption").textContent = visible.length + " de " + rows.length + " canciones";
  $("rows").replaceChildren(...visible.map(({song}) => {
    const row = el("tr");
    const title = el("th", song.title);
    title.scope = "row";
    title.append(el("br"), el("small", song.year + " · pista " + song.position));
    row.append(title);
    for (const provider of providers) {
      const cell = el("td");
      cell.append(...ids.map(id => evidence(id, song.readers[provider][id])));
      row.append(cell);
    }
    return row;
  }));
}

for (const id of ["topic", "partner", "year", "filter"]) $(id).addEventListener("change", render);
render();
</script>
</body>
</html>
'''


def main():
    songs, analysis = load_data()
    chronological = timeline(songs, analysis)
    pairs = cooccurrence(songs)
    for mobile in (False, True):
        timeline_figure(chronological, mobile)
        pairs_figure(pairs, mobile)
    evidence = {'songs': songs, 'topics': LABELS, 'albums': SHORT_ALBUMS}
    data = json.dumps(evidence, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')
    (OUT / 'subtopics-explorer.html').write_text(EXPLORER.replace('__DATA__', data))
    summary = {'timeline': chronological, 'pairs': pairs}
    (OUT.parent / 'subtopics-exploration.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n'
    )


if __name__ == '__main__':
    main()
