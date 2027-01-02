"""Redraw the essay's six figures from outputs/exports, in English and Spanish, wide and for phones.

The 2026 pictures had English titles that claimed more than the numbers say, and could not be read on a phone.
Run recheck_2027.py first. Run: python figures_2027.py (needs numpy and pandas)
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "outputs/exports"
OUT = ROOT.parents[1] / "static/img/beatles-four-albums"; OUT.mkdir(parents=True, exist_ok=True)
SHORT = ["Rubber Soul", "Revolver", "Sgt. Pepper's", "Abbey Road"]
COLOR = ["#D98E1F", "#C2402F", "#6F4FA0", "#2C7096"]
INK, SOFT, RULE, BAND = "#1c1b19", "#5f5a52", "#e4dfd3", "#d9d3c5"
FULL = ["Rubber Soul", "Revolver", "Sgt. Pepper's Lonely Hearts Club Band", "Abbey Road"]
esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;")


class Plate:
    def __init__(self, phone, title, sub, desc, lang):
        self.w = 380 if phone else 760; self.phone, self.lang, self.title, self.desc, self.o = phone, lang, title, desc, []
        self.y = 32
        for line in self.wrap(title, 31 if phone else 70): self.text(16, self.y, line, 19 if phone else 20, w=700); self.y += 24
        for line in self.wrap(sub, 52 if phone else 104): self.text(16, self.y, line, 13.5 if phone else 14, SOFT); self.y += 19
        self.y += 8

    @staticmethod
    def wrap(s, n):
        out = [""]
        for word in s.split():
            if len(out[-1]) + len(word) + 1 > n and out[-1]: out.append("")
            out[-1] = (out[-1] + " " + word).strip()
        return out

    def num(self, v, d=2):
        s = f"{v:.{d}f}".replace("-", "−")
        return s.replace(".", ",") if self.lang == "es" else s

    def pct(self, v): return f"{100 * v:.0f}" + (" %" if self.lang == "es" else "%")

    def text(self, x, y, s, size=13, c=INK, w=400, a="start", halo=False):
        h = ' stroke="#fbfaf6" stroke-width="4" stroke-linejoin="round" paint-order="stroke"' if halo else ""
        self.o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{w}" fill="{c}" text-anchor="{a}"{h}>{esc(s)}</text>')

    def line(self, x1, y1, x2, y2, c=RULE, w=1, extra=""):
        self.o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}" {extra}/>')

    def dot(self, x, y, r, c, extra=""): self.o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{c}" {extra}/>')

    def rect(self, x, y, w, h, c, rx=2): self.o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{c}" rx="{rx}"/>')

    def legend(self):
        x = 16
        for i, (n, c) in enumerate(zip(SHORT, COLOR)):
            if self.phone and i == 2: x = 16; self.y += 22
            self.dot(x + 6, self.y, 6, c); self.text(x + 18, self.y + 4.5, n, 13.5); x += 165 if self.phone else 140
        self.y += 22

    def save(self, name, out=OUT):
        h = self.y
        (out / f"{name}-{self.lang}{'-mobile' if self.phone else ''}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {h:.0f}" role="img" aria-labelledby="t d" xml:lang="{self.lang}">\n'
            f'<title id="t">{esc(self.title)}</title>\n<desc id="d">{esc(self.desc)}</desc>\n'
            f'<g font-family="system-ui, -apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif">\n<rect width="{self.w}" height="{h:.0f}" fill="#fbfaf6"/>\n'
            + "\n".join(self.o) + "\n</g></svg>\n")


check = json.loads((EXP / "recheck_2027.json").read_text())["models"]
NAMES = {"openai-3-large": "OpenAI 3-large", "gemini-embedding-001": "Gemini embedding-001", "all-mpnet-base-v2": "all-mpnet-base-v2"}


def trace(phone, lang):
    es = lang == "es"
    p = Plate(phone, "La mayoría de los enlaces cruza de un disco a otro" if es else "Most links cross from one record to another",
              "Proporción de enlaces entre canciones de discos distintos. La banda gris contiene el 95 % de 20.000 repartos al azar de los discos; la raya es su media." if es else
              "Share of links joining songs from different records. The grey band holds 95% of 20,000 random shuffles of the records; the tick is their mean.",
              "OpenAI 69 %, Gemini 73 %, MPNet 68 %. El azar da 76 %. Solo Gemini cae dentro de la banda del azar." if es else
              "OpenAI 69%, Gemini 73%, MPNet 68%. Chance gives 76%. Only Gemini falls inside the band of chance.", lang)
    left, right = (24, 350) if phone else (210, 720)
    X = lambda v: left + (v - .62) / .22 * (right - left)
    p.y += 6
    for key, name in NAMES.items():
        r = check[key]["58 songs"]["cross_album_share"]
        if phone: p.text(16, p.y + 8, name, 14, w=600); p.y += 46
        else: p.y += 22; p.text(16, p.y + 5, name, 14, w=600)
        y = p.y; p.line(left, y, right, y)
        lo, hi = r["shuffled_95"]; p.rect(X(lo), y - 10, X(hi) - X(lo), 20, BAND, 4); p.line(X(r["shuffled_mean"]), y - 12, X(r["shuffled_mean"]), y + 12, "#8d8677", 2)
        p.dot(X(r["observed"]), y, 7, COLOR[1]); p.text(X(r["observed"]), y - 14, p.pct(r["observed"]), 14, w=700, a="middle")
        p.y += 30
    for t in (.65, .70, .75, .80): p.line(X(t), p.y - 4, X(t), p.y + 2, SOFT); p.text(X(t), p.y + 18, p.pct(t), 12.5, SOFT, a="middle")
    p.y += 34; p.save("links-vs-chance")


def song_map(phone, lang):
    es = lang == "es"; d = pd.read_csv(EXP / "tsne_2027.csv")
    p = Plate(phone, "En el mapa, los cuatro discos se mezclan" if es else "On the map, the records mix",
              "Cada punto es la letra de una canción. El mapa aplana 3.072 dimensiones en dos: los ejes no significan nada y las distancias quedan deformadas." if es else
              "Each dot is one song's lyrics. The map flattens 3,072 dimensions into two: the axes mean nothing, and distances are distorted.",
              "Proyección t-SNE de 58 canciones. Los colores de los cuatro discos aparecen mezclados." if es else "t-SNE projection of 58 songs. The colors of the four records are mixed.", lang)
    p.legend(); h = 330 if phone else 400; m = 26
    x = (d.x - d.x.min()) / (d.x.max() - d.x.min()) * (p.w - 2 * m) + m; y = (d.y.max() - d.y) / (d.y.max() - d.y.min()) * (h - 30) + p.y + 12
    for i in d.index: p.dot(x[i], y[i], 7 if phone else 8, COLOR[FULL.index(d.album[i])], 'stroke="#fbfaf6" stroke-width="1.5"')
    for t, s in (("Drive My Car", "Drive My Car"), ("A Day in the Life", "A Day in the Life"), ("Her Majesty", "Her Majesty"), ("Yellow Submarine", "Yellow Submarine"),
                 ("Sgt. Pepper's Lonely Hearts Club Band (Reprise)", "Reprise" if phone else "Sgt. Pepper's (Reprise)")):
        i = d.index[d.title == t][0]; near_right = x[i] > p.w * .62 or "Sub" in s or "Rep" in s
        p.text(x[i] + (-12 if near_right else 12), y[i] + 4.5, s, 13, a="end" if near_right else "start", halo=True)
    p.y += h + 6; p.save("song-map")


def groups(phone, lang):
    es = lang == "es"; c = pd.read_csv(EXP / "community_album_composition.csv", index_col=0)
    c = c.loc[c.sum(axis=1).sort_values(ascending=False).index]
    p = Plate(phone, "Los grupos que encuentra el algoritmo cruzan los discos" if es else "The groups the algorithm finds cut across the records",
              "Cada cuadro es una canción, en el grupo que le dio Louvain con los vectores de OpenAI." if es else "Each square is a song, in the group Louvain gave it with OpenAI's vectors.",
              "; ".join(f"{i + 1}: " + ", ".join(f"{s} {v}" for s, v in zip(SHORT, r)) for i, r in enumerate(c.to_numpy())), lang)
    p.legend(); left = 16 if phone else 110; step = 17.8 if phone else 31; side = step - 3
    for i, r in enumerate(c.to_numpy()):
        label = f"{'Grupo' if es else 'Group'} {i + 1}"
        if phone: p.text(16, p.y + 12, f"{label} · {r.sum()}", 13.5, SOFT); p.y += 20
        else: p.text(16, p.y + 19, label, 14)
        k = 0
        for a, v in enumerate(r):
            for _ in range(v): p.rect(left + k * step, p.y, side, side, COLOR[a], 3); k += 1
        if not phone: p.text(left + k * step + 8, p.y + 19, r.sum(), 14, SOFT)
        p.y += side + (14 if phone else 12)
    p.y += 4; p.save("groups-by-record")


def network(phone, lang):
    es = lang == "es"; n = pd.read_csv(EXP / "graph_nodes.csv"); e = pd.read_csv(EXP / "graph_edges.csv")
    p = Plate(phone, "Con OpenAI, dos canciones hacen de puente" if es else "With OpenAI, two songs act as bridges",
              "Cada línea une dos letras parecidas. Cuanto más grande el punto, más caminos cortos entre otras canciones pasan por él." if es else
              "Each line joins two similar lyrics. The larger the dot, the more short paths between other songs run through it.",
              "Red de 58 canciones y 231 enlaces. Los puntos más grandes son A Day in the Life y Got to Get You into My Life." if es else
              "Network of 58 songs and 231 links. The largest dots are A Day in the Life and Got to Get You into My Life.", lang)
    p.legend(); h = 360 if phone else 500; m = 24
    x = (n.x - n.x.min()) / (n.x.max() - n.x.min()) * (p.w - 2 * m) + m; y = (n.y.max() - n.y) / (n.y.max() - n.y.min()) * (h - 40) + p.y + 16
    for r in e.itertuples(): p.line(x[r.src], y[r.src], x[r.dst], y[r.dst], "#cfc8b8", .8)
    for i in n.sort_values("betweenness").index: p.dot(x[i], y[i], (4.5 if phone else 6) + n.betweenness[i] * (34 if phone else 50), COLOR[n.album_order[i] - 1], 'stroke="#fbfaf6" stroke-width="1.2"')
    for i in n.sort_values("betweenness", ascending=False).index[:2 if phone else 5]:
        rad = (4.5 if phone else 6) + n.betweenness[i] * (34 if phone else 50); end = x[i] > p.w * .5
        if phone: p.text(min(max(x[i], 95), p.w - 110), y[i] - rad - 6, n.title[i], 13.5, w=700, a="middle", halo=True)
        else: p.text(x[i] + (rad + 5), y[i] + 4.5, n.title[i], 13.5, w=700, halo=True)
    p.y += h + 4; p.save("song-network")


def topics(phone, lang):
    es = lang == "es"; c = pd.read_csv(EXP / "album_topic_profile.csv", index_col=0).reindex(FULL)
    names = {str(t["Topic"]): t["label"] for t in json.loads((EXP / "topic_info.json").read_text())}
    names["5"] += " (2)"
    top = c.sum(axis=0).sort_values(ascending=False).index[:12]
    p = Plate(phone, "El mismo tema encabeza los cuatro discos" if es else "The same topic leads on all four records",
              "Porcentaje de las líneas agrupadas de cada disco. Son los doce temas con más peso de 24; los nombres los puso gpt-4o-mini, en inglés." if es else
              "Percentage of each record's clustered lines. These are the twelve heaviest of 24 topics; gpt-4o-mini wrote the names.",
              ("Ambition and Heartbreak: 35, 42, 33 y 43 %." if es else "Ambition and Heartbreak: 35, 42, 33 and 43%."), lang)
    left = 168 if phone else 260; cw = (p.w - left - 12) / 4; ch = 30
    for k, s in enumerate(SHORT):
        parts = {"Rubber Soul": ["Rubber", "Soul"], "Revolver": ["Revolver"], "Sgt. Pepper's": ["Sgt.", "Pepper's"], "Abbey Road": ["Abbey", "Road"]}[s] if phone else [s]
        for q, part in enumerate(parts): p.text(left + (k + .5) * cw, p.y + 12 + (q - len(parts) + 2) * 15, part, 11 if phone else 13.5, w=600, a="middle")
    p.y += 36
    for t in top:
        label = names[t][0].upper() + names[t][1:]
        p.text(16, p.y + 19, label, 11.5 if phone else 14)
        for k, v in enumerate(c[t]):
            f = min(1, v / .43) ** .7; rgb = [round(246 + (m - 246) * f) for m in (44,)] + [round(243 + (112 - 243) * f), round(236 + (150 - 236) * f)]
            p.rect(left + k * cw, p.y, cw - 2, ch - 2, f"rgb({rgb[0]},{rgb[1]},{rgb[2]})")
            p.text(left + (k + .5) * cw - 1, p.y + 19, f"{100 * v:.0f}" if v else "–", 13, "#fff" if f > .55 else INK if v else "#8d8677", a="middle")
        p.y += ch
    p.y += 14; p.save("topics-by-record")


def words(phone, lang):
    es = lang == "es"; g = pd.read_csv(EXP / "evolution_geometry.csv").set_index("album").reindex(FULL); s = pd.read_csv(EXP / "song_lexical.csv")
    p = Plate(phone, "La subida por disco se pierde en las canciones" if es else "The rise by record gets lost in the songs",
              "Palabras que aparecen una sola vez, como proporción de las palabras distintas (hápax)." if es else
              "Words that appear only once, as a share of the distinct words (hapax ratio).",
              "Por disco: 0,36, 0,41, 0,53 y 0,54. Por canción, los valores van de 0 a 0,81 y se solapan entre discos." if es else
              "By record: 0.36, 0.41, 0.53 and 0.54. By song, values run from 0 to 0.81 and overlap across records.", lang)
    p.line(16, p.y, 46, p.y, INK, 2.5); p.o.append(f'<rect x="26" y="{p.y - 5:.1f}" width="10" height="10" fill="{INK}"/>')
    p.text(54, p.y + 4.5, "todas las letras del disco juntas" if es else "all the record's lyrics pooled", 13.5)
    if phone: p.y += 22
    x0 = 16 if phone else 300
    p.dot(x0 + 14 if phone else x0, p.y, 5, SOFT); p.text(x0 + 38 if phone else x0 + 12, p.y + 4.5, "una canción" if es else "one song", 13.5); p.y += 24
    h = 260; left, right = 44, p.w - 12; Y = lambda v: p.y + h - v / .85 * h; cw = (right - left) / 4
    for t in (0, .2, .4, .6, .8): p.line(left, Y(t), right, Y(t)); p.text(left - 8, Y(t) + 4.5, p.num(t, 1), 12.5, SOFT, a="end")
    for k, a in enumerate(FULL):
        v = s[s.album == a].hapax_ratio.to_numpy(); cx = left + (k + .5) * cw
        for q, val in zip(np.argsort(np.argsort(v)), v): p.dot(cx + ((q * 5) % len(v) / len(v) - .5) * cw * .5, Y(val), 5, COLOR[k], 'fill-opacity=".75"')
        p.text(cx, p.y + h + 22, SHORT[k], 12 if phone else 14, a="middle")
    pts = [(left + (k + .5) * cw, Y(v)) for k, v in enumerate(g.hapax_ratio)]
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]): p.line(x1, y1, x2, y2, INK, 2.5)
    for (x1, y1), v in zip(pts, g.hapax_ratio): p.rect(x1 - 5, y1 - 5, 10, 10, INK, 0); p.text(x1 + 9, y1 + 18, p.num(v), 13.5, w=700, halo=True)
    p.y += h + 36; p.save("words-used-once")


if __name__ == "__main__":
    for lang in ("en", "es"):
        for phone in (False, True):
            for draw in (trace, song_map, groups, network, topics, words): draw(phone, lang)
