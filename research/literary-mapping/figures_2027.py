"""Redraw the charts of the Christmas-novels essay, in English and Spanish, wide and for phones (1 January 2027).

The 2026 run saved pictures and not the numbers behind them, and its vectors can't be computed again because Google
retired the model. So the curves are read back from the pixels of the original pictures (error: about one pixel, 0.0005
on the component and 0.0001 on the silhouette) and written to digitised-2026.json. The pairs of authors are the cosines
printed by the original run. The map keeps the original picture; only its title, axes and key are replaced.

Needs numpy, pandas, Pillow. Run: python research/literary-mapping/figures_2027.py
"""
import base64, io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tidytuesday/beatles-evolution-analysis"))
from figures_2027 import Plate, INK, SOFT, RULE, BAND  # noqa: E402  (the drawing helper lives there)
OUT = ROOT / "static/img/literary-mapping"
RED, BLUE = "#C2402F", "#2C7096"


def notebook_picture(cell):
    nb = json.loads((ROOT / "tidytuesday/2026-01-07.ipynb").read_text())
    data = next(o["data"]["image/png"] for o in nb["cells"][cell]["outputs"] if "image/png" in o.get("data", {}))
    return np.array(Image.open(io.BytesIO(base64.b64decode(data if isinstance(data, str) else "".join(data)))).convert("RGB")).astype(float)


def read_curve(im, color, xs, y0, per_unit, v0, rows, near=70):
    """Fit a straight line to the ink of each segment and read it at both ends, so dashes and mitred peaks don't matter."""
    ink = np.linalg.norm(im - np.array(color), axis=2) < near; ends = [[] for _ in xs]
    for k in range(len(xs) - 1):
        cols = np.arange(int(np.ceil(xs[k])) + 2, int(xs[k + 1]) - 1); found = []
        for c in cols:
            y = np.nonzero(ink[rows[0]:rows[1], c])[0]
            if len(y): found.append((c, y.mean() + rows[0]))
        slope, cut = np.polyfit(*np.array(found).T, 1)
        for e in (k, k + 1): ends[e].append(slope * xs[e] + cut)
    return np.array([v0 + (np.mean(e) - y0) / per_unit for e in ends])


arcs = notebook_picture(35); per = (458 - 74) / -.175
carol = read_curve(arcs, (230, 57, 70), 128 + 18.6 * np.arange(54), 74, per, -.1, (95, 495))
blake = read_curve(arcs, (69, 123, 157), 128 + 18.6 * np.arange(17), 74, per, -.1, (40, 185))
ks = notebook_picture(19); xk = 93 + 70.35 * np.arange(11)
sil = read_curve(ks, (31, 119, 180), xk, 62, -(392 - 62) / .035, .055, (30, 412))
ine = read_curve(ks, (214, 39, 40), xk, 92, -(384 - 92) / 80, 640, (30, 412))


def unpad(v):
    """np.convolve(mode='same') divided by five at the edges, where only three or four fragments exist."""
    v = v.copy(); v[[0, -1]] *= 5 / 3; v[[1, -2]] *= 5 / 4
    return v


(HERE / "digitised-2026.json").write_text(json.dumps({
    "what": "Values read from the pixels of the 2026 pictures", "a_christmas_carol": carol.round(4).tolist(), "mr_blake": blake.round(4).tolist(),
    "silhouette_k2_to_k12": sil.round(4).tolist(), "inertia_k2_to_k12": ine.round(1).tolist()}, indent=1))
PAIRS = [("McIntosh", "Hale", .8113), ("Finley", "Hale", .7945), ("Thackeray", "Hale", .7928), ("Allen", "Hale", .7855), ("McIntosh", "Allen", .7815),
         ("Finley", "Allen", .7778), ("McIntosh", "Finley", .7740), ("Thackeray", "Allen", .7663), ("McIntosh", "Thackeray", .7623), ("Thackeray", "Finley", .7520)]


def path(p, pts, c, w, dash=""):
    p.o.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round" {dash}/>')


def draw_arcs(phone, es, lang):
    p = Plate(phone, "La subida final de Scrooge desaparece al corregir el borde" if es else "Scrooge's final climb disappears once the edge is corrected",
              "Primera componente principal a lo largo de cada libro, suavizada de cinco en cinco fragmentos. No mide emoción." if es else
              "First principal component along each book, smoothed five fragments at a time. It doesn't measure emotion.",
              "A Christmas Carol oscila entre −0,28 y −0,14 y termina cerca de −0,27. El gráfico original terminaba en −0,16 por el relleno de ceros." if es else
              "A Christmas Carol swings between −0.28 and −0.14 and ends near −0.27. The original chart ended at −0.16 because of the zero-padding.", lang)
    for c, t in ((RED, "A Christmas Carol"), (BLUE, "Mr. Blake's Walking-Stick")):
        p.line(16, p.y, 44, p.y, c, 3.5); p.text(52, p.y + 4.5, t, 13.5); p.y += 21
    p.line(16, p.y, 44, p.y, SOFT, 2, 'stroke-dasharray="3 4"'); p.text(52, p.y + 4.5, "como salía en 2026, con ceros en los bordes" if es else "as drawn in 2026, with zeros at the edges", 13.5); p.y += 24
    h = 250 if phone else 300; left, right = 50, p.w - 14
    X = lambda i: left + i / 53 * (right - left); Y = lambda v: p.y + (-.08 - v) / .22 * h
    for t in (-.1, -.15, -.2, -.25, -.3): p.line(left, Y(t), right, Y(t)); p.text(left - 8, Y(t) + 4.5, p.num(t), 12.5, SOFT, a="end")
    for v, c in ((carol, RED), (blake, BLUE)):
        n = len(v)
        for side in (range(0, 3), range(n - 3, n)): path(p, [(X(i), Y(v[i])) for i in side], c, 2, 'stroke-dasharray="3 4"')
        path(p, [(X(i), Y(a)) for i, a in enumerate(unpad(v))], c, 3.5)
    for i in range(0, 51, 10): p.text(X(i), p.y + h + 20, i, 12.5, SOFT, a="middle")
    p.text((left + right) / 2, p.y + h + 40, "Fragmento del libro" if es else "Fragment of the book", 13, SOFT, a="middle")
    p.y += h + 54; p.save("carol-corrected", OUT)


def draw_k(phone, es, lang):
    p = Plate(phone, "Ningún número de grupos separa bien los fragmentos" if es else "No number of groups separates the fragments well",
              "Silhouette medio para cada número de grupos. Podría llegar a 1; el máximo que probé da 0,057." if es else
              "Mean silhouette for each number of groups. It could reach 1; the best I tried gives 0.057.",
              "Silhouette: 0,027 con 2 grupos, 0,019 con 3, 0,023 con 4 y 0,057 con 12." if es else "Silhouette: 0.027 with 2 groups, 0.019 with 3, 0.023 with 4 and 0.057 with 12.", lang)
    h = 170; left, right = 50, p.w - 20; p.y += 12
    X = lambda k: left + 14 + (k - 2) / 10 * (right - left - 28); Y = lambda v: p.y + h - v / .1 * h
    for t in (0, .05, .1): p.line(left, Y(t), right, Y(t)); p.text(left - 8, Y(t) + 4.5, p.num(t), 12.5, SOFT, a="end")
    path(p, [(X(k), Y(v)) for k, v in zip(range(2, 13), sil)], BLUE, 2.5)
    for k, v in zip(range(2, 13), sil):
        p.dot(X(k), Y(v), 7 if k == 4 else 4.5, RED if k == 4 else BLUE)
        if k in (4, 12): p.text(X(k), Y(v) - 13, p.num(v, 3), 13, w=700, a="middle")
        p.text(X(k), p.y + h + 20, k, 13, INK if k == 4 else SOFT, 700 if k == 4 else 400, "middle")
    p.text(X(7), p.y + h + 41, "Número de grupos (en rojo, el que usé)" if es else "Number of groups (in red, the one I used)", 13, SOFT, a="middle")
    p.y += h + 56; p.save("silhouette-by-k", OUT)


def draw_pairs(phone, es, lang):
    p = Plate(phone, "El par de fragmentos más parecido entre cada dos autores" if es else "The closest pair of fragments between every two authors",
              "Similitud del coseno, entre los cinco autores con más fragmentos." if es else "Cosine similarity, among the five authors with the most fragments.",
              "; ".join(f"{a}–{b} {f'{v:.2f}'.replace('.', ',') if es else f'{v:.2f}'}" for a, b, v in PAIRS), lang)
    left, right = (160, 330) if phone else (190, 680); X = lambda v: left + (v - .74) / .08 * (right - left); p.y += 6
    for i, (a, b, v) in enumerate(PAIRS):
        c = RED if i == 0 else BLUE
        p.text(left - 12, p.y + 4.5, f"{a} – {b}", 13 if phone else 14, a="end"); p.line(left, p.y, X(v), p.y, "#cfc8b8", 1.5); p.dot(X(v), p.y, 6, c)
        p.text(X(v) + 12, p.y + 4.5, p.num(v), 13.5, w=700 if i == 0 else 400); p.y += 27
        if i == 0: p.text(X(v) + (40 if phone else 6), p.y - 6, NOTE[lang], 13, RED, a="end"); p.y += 12
    p.y += 2; p.save("closest-pairs", OUT)


def draw_map(phone, es, lang):
    p = Plate(phone, "Las islas más claras son libros" if es else "The clearest islands are books",
              "Los 1.867 fragmentos, aplanados en dos dimensiones con t-SNE. Cada punto es un fragmento; el color, el grupo de k-means." if es else
              "The 1,867 fragments, flattened into two dimensions with t-SNE. Each dot is a fragment; the color, its k-means group.",
              "Una isla es A Christmas Carol, en dos ediciones. Otra reúne Rosemary y Angel Unawares." if es else "One island is A Christmas Carol, in two editions. Another gathers Rosemary and Angel Unawares.", lang)
    x = 16
    for g, c in enumerate(("#7a5489", "#4c7fa5", "#4fbf8b", "#f2dc2e")):
        p.dot(x + 6, p.y, 6, c); p.text(x + 18, p.y + 4.5, f"{'Grupo' if es else 'Group'} {g}", 13.5); x += 88 if phone else 110
    p.y += 18
    pic = notebook_picture(20); pic[pic.max(2) - pic.min(2) < 34] = 255  # drops the grid and the illegible 2026 labels; every dot is coloured
    im = Image.fromarray(pic.astype("uint8")).crop((60, 32, 800, 644)); buf = io.BytesIO(); im.quantize(64).save(buf, "PNG", optimize=True)
    w = p.w - 32; h = w * 612 / 740; k = w / 740
    p.o.append(f'<image x="16" y="{p.y:.1f}" width="{w}" height="{h:.1f}" href="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"/>')
    two = "dos ediciones" if es else "two editions"
    for px, py, s, a in ((172, 68, "A Christmas Carol,", "start"), (172, 68, two, "start"), (482, 392, "Rosemary, Angel Unawares", "middle"), (305, 548, "Christmas with Grandma Elsie", "middle"), (468, 592, "The Upas Tree", "middle")):
        y = p.y + (py - 0) * k + (16 if s == two else 0)
        p.text(16 + px * k, y, s, 12.5 if phone else 14, w=700, a=a, halo=True)
    p.y += h + 14; p.save("book-islands", OUT)


NOTE = {"es": "dos catálogos con precios", "en": "two price lists"}
if __name__ == "__main__":
    for lang in ("en", "es"):
        for phone in (False, True):
            for draw in (draw_arcs, draw_k, draw_pairs, draw_map): draw(phone, lang == "es", lang)
    print("carol", carol.round(3).tolist()); print("unpadded ends", unpad(carol)[[0, 1, 2, -3, -2, -1]].round(3), unpad(blake)[[0, 1, 2, -3, -2, -1]].round(3)); print("blake", blake.round(3).tolist())
    print("sil", sil.round(4).tolist(), "inertia", ine.round(0).tolist())
