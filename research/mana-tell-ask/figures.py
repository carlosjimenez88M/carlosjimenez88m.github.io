#!/usr/bin/env python3
"""Draws the figures of "In Maná's Songs, the Past Recedes" from the measures in data/.

Standard library only. Each figure comes out in English and Spanish, for desktop
and for phones. The data files hold measures, titles and single words: no lyrics.

Usage: python research/mana-tell-ask/figures.py
"""
from collections import Counter, defaultdict
import csv
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE.parents[1] / "static/img/mana-tell-ask"
PAPER, INK, MUTED, RULE = "#fbfaf6", "#1c1b19", "#6b665d", "#e4dec9"
PAST, ASK, OTHER, NONE = "#b4432c", "#2a5c8a", "#d3ccba", "#efebdf"
GROUPS = ["#b4432c", "#2a5c8a", "#2b6a52", "#c8902b", "#7a4f9a", "#4b9fae", "#94714a", "#c9658d", "#5f6b2d", "#8a8f98", "#d98c6a"]
HALO = ' stroke="#ffffff" stroke-width="4" paint-order="stroke"'
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
TITLES = {
    "ang-01": "Como un perro enloquecido", "ang-02": "Selva negra", "ang-03": "Hundido en un rincón", "ang-04": "El reloj cucú",
    "ang-05": "Mis ojos", "ang-06": "Ana", "ang-07": "Siembra el amor", "ang-08": "Cuando los ángeles lloran", "ang-09": "Déjame entrar",
    "ang-10": "No ha parado de llover", "ang-11": "Antifaz", "ang-12": "El borracho", "fal-06": "Falta amor", "fal-09": "La puerta azul",
    "nin-05": "¿Dónde jugarán los niños?", "nin-06": "El desierto", "nin-12": "Me vale", "sue-09": "La sirena",
    "sue-10": "Me voy a convertir en un ave", "rev-01": "Justicia, tierra y libertad", "rev-03": "Fe", "rev-05": "Pobre Juan",
    "rev-11": "Ángel de amor", "com-09": "Combatiente", "dra-05": "Sor María", "dra-08": "Latinoamérica", "dra-09": "El dragón",
    "dra-13": "Contra todo", "cam-10": "Somos más americanos",
}
GLOSS = dict(zip(
    "perro traer enloquecer selva negro pasar qué decir rincón hundir seguir corazón cucú papá luz llover parar vivir casa morir ángel caer dejar entrar alberca ombligo ojo ya clavar entender simple humano".split(),
    "dog|bring|go mad|jungle|black|happen|what|say|corner|sink|go on|heart|cuckoo|dad|light|rain|stop|live|house|die|angel|fall|let|come in|pool|navel|eye|now|dive|understand|simple|human".split("|")))

songs = list(csv.DictReader(open(DATA / "songs.csv", encoding="utf8")))
profiles = json.load(open(DATA / "profiles.json", encoding="utf8"))
networks = json.load(open(DATA / "networks.json", encoding="utf8"))
coupling = json.load(open(DATA / "coupling.json", encoding="utf8"))
lines = list(csv.DictReader(open(DATA / "lines_1995.csv", encoding="utf8")))


def number(value, lang, digits=2, sign=False):
    text = f"{value:{'+' if sign else ''}.{digits}f}".replace("-", "−")
    return text.replace(".", ",") if lang == "es" else text


class Figure:
    """A small SVG canvas; coordinates in pixels of the final size."""

    def __init__(self, name, lang, phone, title, subtitle, description):
        self.name, self.lang, self.phone, self.width = name, lang, phone, 380 if phone else 1080
        self.title, self.description, self.body = title, description, []
        self.left = 16 if phone else 30
        self.y = 34 if phone else 42
        self.y = self.paragraph(self.left, self.y, title, 19 if phone else 26, INK, 700) + (6 if phone else 8)
        self.y = self.paragraph(self.left, self.y, subtitle, 13 if phone else 15, MUTED) + (14 if phone else 18)

    def text(self, x, y, value, size=13, fill=INK, weight=400, anchor="start", style=""):
        self.body.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{style}>{html.escape(str(value))}</text>')

    def paragraph(self, x, y, value, size, fill, weight=400, width=None, anchor="start"):
        """Wraps by an average glyph width; returns the baseline below the last line."""
        limit = (width or self.width - x - self.left) / (size * (.56 if weight >= 600 else .5))
        row = ""
        for word in value.split():
            if row and len(row) + 1 + len(word) > limit:
                self.text(x, y, row, size, fill, weight, anchor)
                y, row = y + size * 1.3, word
            else:
                row = f"{row} {word}".strip()
        self.text(x, y, row, size, fill, weight, anchor)
        return y + size * 1.3

    def line(self, x1, y1, x2, y2, stroke=RULE, width=1.0, dash="", opacity=1.0):
        self.body.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}" stroke-linecap="round"' + (f' stroke-dasharray="{dash}"' if dash else "") + (f' stroke-opacity="{opacity}"' if opacity < 1 else "") + "/>")

    def curve(self, points, stroke, width=2.5):
        self.body.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}" fill="none" stroke="{stroke}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>')

    def circle(self, x, y, r, fill, stroke="none", width=0.0, opacity=1.0):
        self.body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"' + (f' fill-opacity="{opacity}"' if opacity < 1 else "") + "/>")

    def rect(self, x, y, w, h, fill, stroke="none", rx=0):
        self.body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" stroke="{stroke}" rx="{rx}"/>')

    def save(self, height):
        folder = OUT / ("es" if self.lang == "es" else "")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.name}{'-mobile' if self.phone else ''}.svg"
        path.write_text("\n".join([
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {height:.0f}" role="img" aria-labelledby="title description" xml:lang="{self.lang}">',
            f'<title id="title">{html.escape(self.title)}</title>', f'<desc id="description">{html.escape(self.description)}</desc>',
            f'<g font-family="{FONT}">', f'<rect width="{self.width}" height="{height:.0f}" fill="{PAPER}"/>', *self.body, "</g>", "</svg>", ""]), encoding="utf8")


def profile_panel(f, box, key, name, unit, ticks, big):
    """Past and forward verbs by fifths of the text, on a scale from 0 to the last tick."""
    es, phone, (x, y, w, h) = f.lang == "es", f.phone, box
    percent = lambda v: f"{v * 100:.0f} %" if es else f"{v:.0%}"
    at = lambda k, v: (x + w * k / 4, y + h * (1 - v / ticks[-1]))
    size, small = (15, 12.5) if not phone else (13.5, 11.5) if big else (11.5, 11)
    if phone and not big:
        f.paragraph(x - 8, y - 38, name, size, INK, 700, width=108)
    else:
        f.text(x - 8, y - 30, name, size, INK, 700)
    f.text(x - 8, y - (12 if big or not phone else 8), unit, small, MUTED)
    for v in ticks:
        f.line(x - 8, at(0, v)[1], x + w + 8, at(0, v)[1])
        if big or (x == f.left + (34 if not phone else 24)):
            f.text(x - 14, at(0, v)[1] + 4, percent(v), 11.5 if not phone else 10.5, MUTED, anchor="end")
    for field, colour in (("past", PAST), ("forward", ASK)):
        values, other = profiles[key][field], profiles[key]["forward" if field == "past" else "past"]
        f.curve([at(k, v) for k, v in enumerate(values)], colour, 3 if big else 2.4)
        for k, v in enumerate(values):
            f.circle(*at(k, v), 4.5 if big else 3.2, colour)
        for k in (0, 4):
            px, py = at(k, values[k])
            above = values[k] >= (other[0] if k == 0 else values[3])
            f.text(px + (10 if k == 0 else 0), py + (-11 if above else 20), percent(values[k]), 14 if big else 12 if not phone else 11, colour, 600, "middle", HALO.replace("#ffffff", PAPER))
    f.text(x - 8, y + h + 21, "inicio" if es else "start", small, MUTED)
    f.text(x + w + 8, y + h + 21, "final" if es else "end", small, MUTED, anchor="end")


def tell_ask_profile(lang, phone):
    es = lang == "es"
    f = Figure("tell-ask-profile", lang, phone,
               "El pasado baja en las tres épocas; la petición no sube en la última" if es else "The past falls in all three periods; requests don't rise in the last",
               "Parte de los verbos de cada quinto de la letra que está en pasado, y parte que ordena, ruega o anuncia. Cada verso cuenta una sola vez. El corte después de 2006 se eligió con los datos ya vistos." if es else
               "Share of the verbs in each fifth of the lyric that are in the past, and share that order, plead or announce. Each line counts once. The cut after 2006 was chosen with the data already in view.",
               "Tres gráficos de Maná. Los verbos en pasado bajan del principio al final en las 35 canciones de 1990 a 1995, en las 36 de 1997 a 2006 y en las 23 de 2011 y 2015. Las órdenes, ruegos y futuros suben en los dos primeros grupos y acaban casi donde empezaron en el tercero." if es else
               "Three charts of Maná. Past-tense verbs fall from start to end in the 35 songs from 1990 to 1995, the 36 from 1997 to 2006 and the 23 from 2011 and 2015. Orders, pleas and futures rise in the first two groups and end almost where they began in the third.")
    names = [("mana_first", "Donde apareció: 1990–1995" if es else "Where it turned up: 1990–1995"), ("mana_1997_2006", "Donde se probó: 1997–2006" if es else "Where it was tested: 1997–2006"),
             ("mana_2011_2015", "Donde se probó: 2011 y 2015" if es else "Where it was tested: 2011 and 2015")]
    top = f.y + (34 if phone else 40)
    for i, (key, name) in enumerate(names):
        box = (54, top + i * 292, 296, 200) if phone else (72 + i * 349, top, 270, 300)
        profile_panel(f, box, key, name, f"{profiles[key]['texts']} {'canciones' if es else 'songs'}", (0, .1, .2, .3, .4), True)
        if i == 0:
            x, y, w, h = box
            f.text(x + w * (.17 if phone else .16), y + h * .1, "cuentan: verbos en pasado" if es else "they tell: past-tense verbs", 13.5 if not phone else 12.5, PAST, 600)
            f.text(x + w * .5, y + h * .97, "piden: órdenes, ruegos y futuros" if es else "they ask: orders, pleas and futures", 13.5 if not phone else 12.5, ASK, 600, "middle")
    f.save(box[1] + box[3] + (34 if phone else 40))


def what_replaces_the_past(lang, phone):
    es = lang == "es"
    f = Figure("what-replaces-the-past", lang, phone,
               "Donde la enciclopedia pasa al presente, las canciones piden" if es else "Where the encyclopedia moves to the present, the songs ask",
               "Qué pierden y qué ganan los verbos entre el primer quinto del texto y el último, en puntos porcentuales." if es else
               "What the verbs lose and gain between the first fifth of the text and the last, in percentage points.",
               "Barras hacia la izquierda para lo que se pierde y hacia la derecha para lo que se gana. En Maná el pasado pierde 16 puntos y las órdenes, ruegos y futuros ganan 15. En las biografías el pasado pierde 13 puntos y lo que gana es el presente, 11." if es else
               "Bars to the left for losses and to the right for gains. In Maná the past loses 16 points and orders, pleas and futures gain 15. In the biographies the past loses 13 points and what gains is the present, 11.")
    names = dict(mana=("Maná", "canciones", "Maná", "songs"), rock=("Rock en español", "canciones", "Spanish-language rock", "songs"), pop=("Pop y balada", "canciones", "Pop and ballads", "songs"),
                 speeches=("Discursos", "textos", "Speeches", "texts"), letters=("Cartas", "textos", "Letters", "texts"), fables=("Fábulas de Samaniego", "textos", "Samaniego's fables", "texts"),
                 biographies=("Biografías de Wikipedia", "artículos", "Wikipedia biographies", "articles"))
    classes = [("past", PAST, "#ffffff", "pasado" if es else "past"), ("forward", ASK, "#ffffff", "órdenes, ruegos y futuros" if es else "orders, pleas and futures"),
               ("unreal", "#a9bccb", INK, "subjuntivo y condicional" if es else "subjunctive and conditional"), ("present", OTHER, INK, "presente" if es else "present")]
    x, y = f.left, f.y
    for _, colour, _, label in classes:
        w = 24 + len(label) * (7.2 if not phone else 6.6)
        if x + w > f.width - f.left:
            x, y = f.left, y + 20
        f.rect(x, y - 10, 12, 12, colour, rx=2)
        f.text(x + 18, y, label, 13 if not phone else 12, INK)
        x += w + 14
    y += 26 if not phone else 28
    rows = ["mana", *sorted((k for k in names if k not in ("mana", "biographies")), key=lambda k: -profiles[k]["change"]["forward"]["points"]), "biographies"]
    zero, unit = (628, 9.6) if not phone else (186, 4.1)
    height, step = (30, 47) if not phone else (24, 58)
    top = y
    for i, key in enumerate(rows):
        change = profiles[key]["change"]
        name = names[key][0 if es else 2]
        count = f"{change['texts']} {names[key][1 if es else 3]}"
        if phone:
            f.text(f.left, y + 9, name, 13, INK, 700 if key == "mana" else 600)
            f.text(f.width - f.left, y + 9, count, 11.5, MUTED, anchor="end")
            yy = y + 17
        else:
            f.text(f.left, y + 14, name, 15, INK, 700 if key == "mana" else 600)
            f.text(f.left, y + 31, count, 12.5, MUTED)
            yy = y + 3
        for side in (-1, 1):
            x = zero
            for field, colour, ink, _ in classes:
                points = change[field]["points"]
                if points * side <= 0:
                    continue
                w = abs(points) * unit
                f.rect(x if side > 0 else x - w, yy, w, height, colour, PAPER)
                label = number(points, lang, 0, True)
                if w > (24 if not phone else 21):
                    f.text(x + side * w / 2, yy + height / 2 + 4.5, label, 13 if not phone else 11.5, ink, 600, "middle")
                x += side * w
        y += step
    f.line(zero, top - 6, zero, y - (8 if not phone else 12), INK, 1.2)
    f.save(y + (6 if not phone else 0))


def word_network(lang, phone):
    es = lang == "es"
    net = networks["palabras"]
    f = Figure("word-network-1995", lang, phone,
               "Las palabras de 1995 se agrupan por canción" if es else "The words of 1995 cluster by song",
               "28 uniones entre palabras que comparten estrofa más de lo esperado. 25 salen de una sola canción; en rojo, las tres que cruzan." if es else
               "28 links between words that share a stanza more than expected. 25 come from a single song; the three that cross songs are in red.",
               "Diez grupos de palabras separados. Ocho pertenecen cada uno a una sola canción; pasar, qué y decir, y vivir y casa aparecen en más de una." if es else
               "Ten separate clusters of words. Eight belong to one song each; pasar, qué and decir, and vivir and casa, occur in more than one.")
    parent = {n["lema"]: n["lema"] for n in net["nodos"]}

    def root(a):
        while parent[a] != a:
            a = parent[a]
        return a
    for e in net["uniones"]:
        parent[root(e["item1"])] = root(e["item2"])
    parts = defaultdict(list)
    for n in net["nodos"]:
        parts[root(n["lema"])].append(n)
    clean = {t.lower(): t for t in TITLES.values()}
    boxes = []
    for nodes in parts.values():
        words = {n["lema"] for n in nodes}
        edges = [e for e in net["uniones"] if e["item1"] in words]
        where = Counter(s for e in edges for s in e["canciones"].split("|"))
        crossing = any("|" in e["canciones"] for e in edges)
        boxes.append(dict(nodes=nodes, edges=edges, crossing=crossing, songs=[clean[s.lower()] for s, _ in where.most_common()]))
    boxes.sort(key=lambda b: (b["crossing"], -len(b["nodes"]), b["songs"][0]))
    columns = 2 if phone else 6
    pad, gap = f.left, 10 if phone else 16
    width = (f.width - 2 * pad - gap * (columns - 1)) / columns
    tall, short = ((178, 128) if es else (212, 142)) if phone else ((208, 208) if es else (216, 216))
    rows, column = [[]], 0
    for b in boxes:
        span = 2 if len(b["nodes"]) > 3 else 1
        if column + span > columns:
            rows.append([])
            column = 0
        rows[-1].append((b, column, span))
        column += span
    tops, y = [], f.y
    for r in rows:
        chains = all(max(n["y"] for n in b["nodes"]) - min(n["y"] for n in b["nodes"]) < .35 or span == 1 for b, _, span in r)
        tops.append((y, short if chains else tall))
        y += tops[-1][1] + gap
    bottom = y
    for (y, height), (b, column, span) in ((t, item) for t, r in zip(tops, rows) for item in r):
        x, w = pad + column * (width + gap), width * span + gap * (span - 1)
        f.rect(x, y, w, height, "#ffffff", PAST if b["crossing"] else RULE, 6)
        label = " · ".join(b["songs"][:2] if len(b["nodes"]) < 3 else b["songs"])
        f.paragraph(x + 12, y + 21, label, 12.5 if not phone else 11.5, PAST if b["crossing"] else MUTED, 600, width=w - 20)
        xs, ys = [n["x"] for n in b["nodes"]], [n["y"] for n in b["nodes"]]
        left, right, up, down = x + 42, x + w - 42, y + (78 if b["crossing"] else 62), y + height - (44 if not es else 34)
        scale = lambda v, lo, hi, a, z: (a + z) / 2 if hi - lo < 1e-6 else a + (z - a) * (v - lo) / (hi - lo)
        flat = max(ys) - min(ys) < .35
        place = {n["lema"]: (scale(n["x"], min(xs), max(xs), left, right), (up + down) / 2 if flat else scale(n["y"], min(ys), max(ys), up, down)) for n in b["nodes"]}
        for e in b["edges"]:
            cross = "|" in e["canciones"]
            f.line(*place[e["item1"]], *place[e["item2"]], PAST if cross else "#a9a18d", 1 + 3 * e["phi"], opacity=.85)
        for n in b["nodes"]:
            px, py = place[n["lema"]]
            f.circle(px, py, 6, PAST if b["crossing"] else INK)
            f.text(px, py + 21, n["lema"], 13 if not phone else 12, INK, 600, "middle", HALO)
            if not es:
                f.text(px, py + 35, GLOSS[n["lema"]], 11 if not phone else 10.5, MUTED, 400, "middle", HALO)
    f.save(bottom + 8)


def song_network(lang, phone):
    es = lang == "es"
    net = networks["canciones"]
    nodes = net["nodos"]
    f = Figure("song-network-resampled", lang, phone,
               "Los grupos de canciones se deshacen con otra muestra de palabras" if es else "The song groups come apart with another sample of words",
               "Cada canción va unida a las tres que más vocabulario comparten con ella; el color es su grupo. A la derecha, los grupos que salen con otras dos muestras al azar de las mismas palabras: si fueran estables, cada fila tendría un solo color." if es and not phone else
               "Cada canción va unida a las tres que más vocabulario comparten con ella; el color es su grupo. Debajo, los grupos que salen con otras dos muestras al azar de las mismas palabras: si fueran estables, cada fila tendría un solo color." if es else
               "Each song is linked to the three that share most vocabulary with it; color is its group. On the right, the groups found with two more random samples of the same words: if they were stable, each row would have a single color." if not phone else
               "Each song is linked to the three that share most vocabulary with it; color is its group. Below, the groups found with two more random samples of the same words: if they were stable, each row would have a single color.",
               "Una red de 94 canciones con ocho grupos de color y, al lado, los grupos que salen con otras dos muestras de palabras, cuyas filas mezclan los colores originales." if es else
               "A network of 94 songs with eight colored groups and, beside it, the groups that come out of two other samples of words, whose rows mix the original colors.")
    base = {n["id"]: n["grupo"] for n in nodes}
    names = {k: i for i, (k, _) in enumerate(Counter(base.values()).most_common())}
    colour = lambda s: GROUPS[names[base[s]]]
    w, h = (348, 330) if phone else (500, 400)
    x0, y0 = f.left, f.y
    f.text(x0, y0 + 4, "Con todas las palabras: 8 grupos" if es else "With every word: 8 groups", 14.5 if not phone else 13.5, INK, 600)
    xs, ys = [n["x"] for n in nodes], [n["y"] for n in nodes]
    place = {n["id"]: (x0 + 10 + (w - 20) * (n["x"] - min(xs)) / (max(xs) - min(xs)), y0 + 28 + (h - 40) * (n["y"] - min(ys)) / (max(ys) - min(ys))) for n in nodes}
    for e in net["uniones"]:
        f.line(*place[e["from"]], *place[e["to"]], "#a9a18d", .9, opacity=.6)
    for s, (px, py) in place.items():
        f.circle(px, py, 6 if not phone else 5, colour(s), PAPER, 1)
    px, py = place["nin-09"]
    f.circle(px, py, 10 if not phone else 9, "none", INK, 1.8)
    f.text(px + 15, py + 4.5, "Te lloré un río", 13 if not phone else 12, INK, 600, "start", HALO.replace("#ffffff", PAPER))
    gap = 11.6 if not phone else 9.6
    for i, title in enumerate(("Otra muestra", "Otra más") if es else ("Another sample", "One more")):
        ox = (580 + i * 246) if not phone else x0 + i * 180
        oy = y0 if not phone else y0 + h + 40
        share = net["siguen_sorteos"][i]
        f.text(ox, oy + 4, title, 14.5 if not phone else 13.5, INK, 600)
        f.text(ox, oy + 23, f"siguen juntas: {share * 100:.0f} %" if es else f"still together: {share:.0%}", 13 if not phone else 12, MUTED)
        groups = defaultdict(list)
        for n in nodes:
            groups[n[f"sorteo_{i + 1}"]].append(n["id"])
        for j, members in enumerate(sorted(groups.values(), key=len, reverse=True)):
            yy = oy + 52 + j * (37 if not phone else 22)
            for k, s in enumerate(sorted(members, key=lambda s: names[base[s]])):
                f.circle(ox + 6 + k * gap, yy, 5.2 if not phone else 4.2, colour(s))
                if s == "nin-09":
                    f.circle(ox + 6 + k * gap, yy, 8 if not phone else 6.8, "none", INK, 1.6)
    f.save(y0 + (h + 28 if not phone else h + 40 + 52 + 9 * 22 + 4))


def distance_and_question(lang, phone):
    es = lang == "es"
    f = Figure("distance-vs-question", lang, phone,
               "La distancia no ve el giro; la pregunta sí" if es else "Distance misses the turn; the question sees it",
               "Cada punto es una canción. En horizontal, cuánto pasa de contar a pedir según sus verbos; en vertical, lo que ven los mismos embeddings de dos maneras." if es else
               "Each dot is a song. Across: how far it moves from telling to asking, by its verbs. Up: what the same embeddings see, used in two ways.",
               "Dos diagramas de dispersión con 90 canciones. La distancia entre estrofas apenas se relaciona con el giro gramatical, correlación 0,19; la pregunta contar o pedir sí, 0,66." if es else
               "Two scatter plots of 90 songs. Distance between stanzas barely relates to the grammatical turn, correlation 0.19; the tell-or-ask question does, 0.66.")
    points = [(float(s["z_giro"]), float(s["deriva_sin_repetir"]), float(s["eje_giro"]), s["id"]) for s in songs if s["z_giro"] and s["deriva_sin_repetir"]]
    rank = lambda v: [sorted(v).index(x) + v.count(x) / 2 for x in v]

    def rho(a, b):
        a, b = rank(a), rank(b)
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** .5
    w, h = (300, 250) if phone else (440, 340)
    for i, (k, title, up, low) in enumerate(((1, "¿Se alejan las estrofas entre sí?" if es else "Do the stanzas drift apart?", "se alejan" if es else "they drift", "no se alejan" if es else "they don't"),
                                             (2, "¿Esta estrofa cuenta o pide?" if es else "Does this stanza tell or ask?", "acaba pidiendo" if es else "ends asking", "acaba contando" if es else "ends telling"))):
        ox = (58 if phone else 80) + (0 if phone else i * (w + 90))
        oy = f.y + 26 + (i * (h + 104) if phone else 0)
        r = rho([p[0] for p in points], [p[k] for p in points])
        f.text(ox, oy - 14, title, 16 if not phone else 14, INK, 700)
        f.text(ox + w, oy - 14, f"ρ = {number(r, lang)}", 15 if not phone else 13, PAST if k == 1 else ASK, 600, "end")
        X = lambda v: ox + w * (v + 3) / 6
        Y = lambda v: oy + h * (1 - (v + 3) / 6.7)
        f.rect(ox, oy, w, h, "#ffffff", RULE, 4)
        f.line(X(0), oy, X(0), oy + h)
        f.line(ox, Y(0), ox + w, Y(0))
        for p in points:
            if p[3] != "nin-09":
                f.circle(X(p[0]), Y(p[k]), 4.2 if not phone else 3.6, PAST if k == 1 else ASK, opacity=.45)
        p = next(p for p in points if p[3] == "nin-09")
        f.circle(X(p[0]), Y(p[k]), 6, INK)
        f.text(X(p[0]) - 2, Y(p[k]) + 22, "Te lloré un río", 13 if not phone else 12, INK, 600, "middle" if not phone else "end", HALO)
        f.text(ox, oy + h + 19, "acaba contando" if es else "ends telling", 12.5 if not phone else 11.5, MUTED)
        f.text(ox + w, oy + h + 19, "acaba pidiendo" if es else "ends asking", 12.5 if not phone else 11.5, MUTED, anchor="end")
        f.text(ox + w / 2, oy + h + 19, "según los verbos" if es else "by its verbs", 12.5 if not phone else 11.5, MUTED, anchor="middle")
        for value, yy, anchor in ((up, oy, "end"), (low, oy + h, "start")):
            f.body.append(f'<text transform="translate({ox - 12:.1f} {yy:.1f}) rotate(-90)" font-size="{12.5 if not phone else 11.5}" fill="{MUTED}" text-anchor="{anchor}">{html.escape(value)}</text>')
    f.save(f.y + (2 * (h + 104) - 24 if phone else h + 64))


def lyrics_and_music(lang, phone):
    es = lang == "es"
    f = Figure("lyrics-and-music", lang, phone,
               "La música vuelve con el estribillo" if es else "The music comes back with the refrain",
               "Cuánto coinciden el parecido de dos estrofas en la letra y en el sonido, media de cinco canciones. A cada paso se quitan más repeticiones." if es else
               "How far two stanzas that are alike in words are alike in sound, mean of five songs. Each step removes more repetition.",
               "La correlación con los acordes baja de 0,37 a 0,34, 0,24 y 0,16; con el timbre, de 0,32 a 0,24, 0,06 y −0,07." if es else
               "Correlation with the chords falls from 0.37 to 0.34, 0.24 and 0.16; with timbre, from 0.32 to 0.24, 0.06 and −0.07.")
    keys = ["con todas las copias", "solo copias exactas", ">= 50% de palabras", "alguna línea en común"]
    steps = (["Todas las estrofas", "Sin copias exactas", "Tampoco variantes", "Ni un verso en común"] if es else ["Every stanza", "No exact copies", "No variants either", "Not one line in common"])
    runs = [coupling[k]["sin_control"] for k in keys]
    x0, w, h = (52, 296, 300) if phone else (96, 760, 330)
    top = f.y + 6
    low, high = -.45, .74
    X = lambda k: x0 + w * (k + (.35 if phone else .25)) / (3.6 if phone else 3.5)
    Y = lambda v: top + h * (high - v) / (high - low)
    for v in (-.4, -.2, 0, .2, .4, .6):
        f.line(x0 - 8, Y(v), x0 + w, Y(v), MUTED if v == 0 else RULE, 1)
        f.text(x0 - 14, Y(v) + 4, number(v, lang, 1), 12 if not phone else 11, MUTED, anchor="end")
    series = [("vad|chroma_orden", PAST, "acordes, en su orden" if es else "chords, in order", -7), ("vad|mert_L6_nv", ASK, "timbre, sin la voz" if es else "timbre, voice removed", 7)]
    for key, colour, label, shift in series:
        for k, run in enumerate(runs):
            for v in run["r"][key]["por_cancion"]:
                f.circle(X(k) + shift, Y(v), 3.4, colour, opacity=.32)
        means = [run["r"][key]["media"] for run in runs]
        f.curve([(X(k) + shift, Y(v)) for k, v in enumerate(means)], colour, 3)
        for k, v in enumerate(means):
            f.circle(X(k) + shift, Y(v), 5.5, colour, PAPER, 1.5)
            f.text(X(k) + shift, Y(v) + (-12 if shift < 0 else 21), number(v, lang), 13.5 if not phone else 12, colour, 700, "middle", f' stroke="{PAPER}" stroke-width="4" paint-order="stroke"')
        if not phone:
            f.text(X(3) + 30, Y(means[-1]) + 5, label, 14.5, colour, 600)
    for k, step in enumerate(steps):
        words = step.split()
        half = (len(words) + 1) // 2
        rows = [" ".join(words[:half]), " ".join(words[half:])]
        for j, t in enumerate(rows):
            f.text(X(k), top + h + 22 + j * 16, t, 13 if not phone else 11, INK, anchor="middle")
        f.text(X(k), top + h + 58, f"{sum(runs[k]['pares'])} {'pares' if es else 'pairs'}", 12 if not phone else 10.5, MUTED, anchor="middle")
    if phone:
        for j, (_, colour, label, _) in enumerate(series):
            f.circle(x0 + 4, top + h + 84 + j * 20, 5, colour)
            f.text(x0 + 15, top + h + 88 + j * 20, label, 12.5, colour, 600)
    f.save(top + h + (124 if phone else 78))


def lines_1995(lang, phone):
    es = lang == "es"
    f = Figure("lines-1995", lang, phone,
               "El disco de 1995, verso a verso" if es else "The 1995 album, line by line",
               "Cada casilla es un verso distinto, del primero al último. Las cinco canciones sociales van primero." if es else
               "Each cell is a distinct line, first to last. The five social songs come first.",
               "Doce canciones de 1995 con cada verso coloreado según cuente en pasado, pida u ordene, o ninguna de las dos cosas." if es else
               "Twelve songs from 1995 with each line colored by whether it tells in the past, asks or orders, or does neither.")
    colour = dict(past=PAST, forward=ASK, other=OTHER, none=NONE)
    key = [("past", "cuenta" if es else "tells"), ("forward", "pide, ordena o anuncia" if es else "asks, orders or announces"), ("other", "otro verbo" if es else "other verb"), ("none", "sin verbo" if es else "no verb")]
    x, y = f.left, f.y
    for name, label in key:
        w = 26 + len(label) * (7.4 if not phone else 6.7)
        if x + w > f.width - f.left:
            x, y = f.left, y + 21
        f.rect(x, y - 10, 13, 13, colour[name], "#c9c1ab" if name == "none" else "none", 2)
        f.text(x + 19, y + 1, label, 13 if not phone else 12, MUTED)
        x += w + 8
    y += 24 if not phone else 26
    social = ["ang-08", "ang-02", "ang-06", "ang-11", "ang-07"]
    rest = [f"ang-{k:02d}" for k in (1, 3, 4, 5, 9, 10, 12)]
    rows = defaultdict(list)
    for r in lines:
        rows[r["song"]].append(r["class"])
    x0 = f.left if phone else 262
    w = f.width - x0 - f.left
    for block, label in ((social, "Sociales" if es else "Social"), (rest, "Las demás" if es else "The rest")):
        f.text(f.left, y + 8, label, 13 if not phone else 12.5, MUTED, 600)
        y += 18 if not phone else 22
        for s in block:
            cells = rows[s]
            step = w / len(cells)
            if phone:
                f.text(x0, y + 8, TITLES[s], 12.5, INK)
                y += 14
            else:
                f.text(x0 - 14, y + 17, TITLES[s], 14, INK, anchor="end")
            for k, c in enumerate(cells):
                f.rect(x0 + k * step, y, step - (2 if not phone else 1.2), 24 if not phone else 17, colour[c], rx=1.5)
            y += 31 if not phone else 29
        y += 10
    f.save(y + 6)


def we_in_social_songs(lang, phone):
    es = lang == "es"
    f = Figure("we-in-social-songs", lang, phone,
               "En los noventa, ningún verbo en «nosotros»" if es else "In the nineties, no verb in the first person plural",
               "Las 22 canciones sociales. Punto lleno: al menos un verbo en «nosotros»." if es else "The 22 social songs. Filled dot: at least one verb with “we” as its subject (nosotros).",
               "De doce canciones sociales entre 1990 y 1997 ninguna tiene un verbo en nosotros; de diez entre 2002 y 2015, seis." if es else
               "Of twelve social songs from 1990 to 1997, none has a verb in the first person plural; of ten from 2002 to 2015, six do.")
    social = sorted((s for s in songs if s["tema_1"] in "Ss" and s["tema_1"]), key=lambda s: (int(s["anio"]), int(s["pista"])))
    step = 27 if not phone else 25
    y = f.y + 10
    ends = []
    for i, (a, b) in enumerate(((1990, 1997), (2002, 2015))):
        group = [s for s in social if a <= int(s["anio"]) <= b]
        yes = sum(int(s["verbos_nosotros"]) > 0 for s in group)
        x = f.left if phone else f.left + i * 530
        f.text(x, y, f"{a}–{b}", 17 if not phone else 15, INK, 700)
        f.text(x + (104 if not phone else 92), y, f"{yes} de {len(group)}" if es else f"{yes} of {len(group)}", 17 if not phone else 15, ASK, 700)
        for k, s in enumerate(group):
            yy = y + 32 + k * step
            has = int(s["verbos_nosotros"]) > 0
            f.circle(x + 8, yy - 5, 6.5, ASK if has else PAPER, ASK, 1.8)
            f.text(x + 26, yy, s["anio"], 13.5 if not phone else 12.5, MUTED)
            f.text(x + 68, yy, TITLES[s["id"]] + ((" (versión)" if es else " (a cover)") if s["id"] == "cam-10" else ""), 14.5 if not phone else 13.5, INK)
        ends.append(y + 32 + len(group) * step)
        if phone:
            y = ends[-1] + 22
    f.save(max(ends) + 4)


def opens_and_closes(lang, phone):
    """What the voice mainly does in the first and last fifths, according to each of two readers."""
    es = lang == "es"
    readings = list(csv.DictReader(open(DATA / "open_close.csv", encoding="utf8")))
    f = Figure("opens-and-closes", lang, phone,
               "Al final pide el triple de canciones; pocas habían empezado contando" if es else "Three times as many songs ask by the end; few had begun by telling",
               "Lo que la voz hace, sobre todo, en el primer quinto y en el último de las 94 letras. Cada raya es la lectura de un modelo; son dos." if es else
               "What the voice mainly does in the first and last fifths of the 94 lyrics. Each line is one model's reading; there are two.",
               "Según las dos lecturas, las letras que piden pasan de 10 y 11 al abrir a 30 y 31 al cerrar. Las que cuentan bajan de 17 y 19 a 7, y las que constatan, de 54 y 52 a 38 y 36." if es else
               "In both readings, lyrics that ask go from 10 and 11 at the opening to 30 and 31 at the close. Those that tell fall from 17 and 19 to 7, and those that state how things are, from 54 and 52 to 38 and 36.")
    acts = [("states", "Constata", "States"), ("asks", "Pide", "Asks"), ("tells", "Cuenta", "Tells"), ("wishes", "Desea", "Wishes"),
            ("promises", "Promete", "Promises"), ("questions", "Pregunta", "Questions"), ("warns", "Advierte", "Warns")]
    x0, x1 = (100, f.width - 26) if phone else (150, f.width - 50)
    at = lambda n: x0 + (x1 - x0) * n / 60
    small, step, y = 11.5 if phone else 13, 46 if phone else 50, f.y + 4
    f.circle(f.left + 6, y, 5.5, PAPER, INK, 1.8)
    f.text(f.left + 18, y + 4.5, "al abrir" if es else "opening", small)
    f.circle(f.left + 96, y, 5.5, INK)
    f.text(f.left + 108, y + 4.5, "al cerrar" if es else "close", small)
    top = y + 24
    for n in range(0, 61, 10):
        f.line(at(n), top, at(n), top + step * len(acts))
        f.text(at(n), top + step * len(acts) + 17, n, small - 1, MUTED, anchor="middle")
    for k, (act, name_es, name_en) in enumerate(acts):
        cy = top + step * (k + .5)
        colour = {"asks": ASK, "tells": PAST}.get(act, MUTED)
        f.text(f.left, cy + 5, name_es if es else name_en, 13.5 if phone else 16, colour if act in ("asks", "tells") else INK, 700 if act in ("asks", "tells") else 400)
        for j, reader in enumerate("AB"):
            a, b = (sum(r["reader"] == reader and r[end] == act for r in readings) for end in ("open_act", "close_act"))
            yy = cy + (-7 if j == 0 else 7)
            f.line(at(a), yy, at(b), yy, colour, 2.4)
            f.circle(at(a), yy, 5, PAPER, colour, 2)
            f.circle(at(b), yy, 5, colour)
    f.text((x0 + x1) / 2, top + step * len(acts) + 36, "canciones, de 94" if es else "songs, out of 94", small, MUTED, anchor="middle")
    f.save(top + step * len(acts) + 48)


if __name__ == "__main__":
    for language in ("en", "es"):
        for small in (False, True):
            for draw in (tell_ask_profile, what_replaces_the_past, word_network, song_network, distance_and_question, lyrics_and_music, lines_1995, we_in_social_songs, opens_and_closes):
                draw(language, small)
    print("wrote", len(list(OUT.rglob("*.svg"))), "files to", OUT)
