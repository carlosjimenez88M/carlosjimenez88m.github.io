"""Draw the who-wins figure (EN/ES, wide and phone) from results/. Run: python research/attention-windows/figure.py"""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = HERE.parents[1] / "static/img/attention-windows"
NAMES = {"bge-m3": "BGE-M3", "minilm": "MiniLM"}; B, P, INK, SOFT = "#1f5f99", "#c2401f", "#1c1b19", "#6b665d"
data = {}
for k in NAMES:
    rows = next(iter(json.loads((HERE / f"results/windows-{k}.json").read_text())["models"].values()))
    r = next(r for r in rows if r["kind"] == "percentile" and r["label"] == 95)
    s = json.loads((HERE / "results/without-repeats-by-song.json").read_text())[f"{k} p95"]
    data[k] = [(r["all_lines"]["The Beatles"]["mean"], r["all_lines"]["Pink Floyd"]["mean"]),
               (s["beatles"], s["pink_floyd"]), (s["beatles"], s["pink_floyd_without_eclipse"])]
T = {"es": dict(title="El ganador cambia dos veces", sub="Ventana media, en líneas, con el percentil 95 de cada modelo", rows=["Todas las líneas", "Sin líneas repetidas", "Sin repetidas ni Eclipse"], dec=",",
                desc="Con todas las líneas, la ventana media de Abbey Road es mayor. Sin líneas repetidas es mayor la de The Dark Side of the Moon. Sin Eclipse vuelve a ser mayor la de Abbey Road. Pasa igual en BGE-M3 y MiniLM."),
     "en": dict(title="The winner changes twice", sub="Mean window, in lines, at each model's 95th percentile", rows=["All lines", "Without repeated lines", "Without repeats or Eclipse"], dec=".",
                desc="With all lines, Abbey Road has the longer mean window. Without repeated lines, The Dark Side of the Moon does. Without Eclipse, Abbey Road does again. The same happens in BGE-M3 and MiniLM.")}
for lang, t in T.items():
    for phone in (False, True):
        W = 380 if phone else 760; left = 16 if phone else 230; right = W - 52; y = 118; o = []
        tx = lambda x, y, s, size=13, c=INK, w=400, a="start": o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>')
        tx(16, 34, t["title"], 20, w=700); tx(16, 58, t["sub"], 12.5 if phone else 14, SOFT)
        for x, c, n in ((16, B, "Abbey Road"), (126, P, "The Dark Side of the Moon")):
            o.append(f'<circle cx="{x+6}" cy="81" r="6" fill="{c}"/>'); tx(x + 18, 85.5, n, 13)
        X = lambda v: left + v / 1.8 * (right - left)
        for k, n in NAMES.items():
            tx(16, y, n, 15, w=700); y += 12
            for label, (b, p) in zip(t["rows"], data[k]):
                if phone: y += 18; tx(16, y, label, 13, SOFT); y += 20
                else: y += 30; tx(16, y + 4.5, label, 14)
                o.append(f'<line x1="{left}" x2="{right}" y1="{y}" y2="{y}" stroke="#e4dfd3"/><line x1="{X(b):.1f}" x2="{X(p):.1f}" y1="{y}" y2="{y}" stroke="#b9b2a3" stroke-width="3"/>')
                hi = max(b, p)
                for v, c in ((b, B), (p, P)):
                    o.append(f'<circle cx="{X(v):.1f}" cy="{y}" r="6.5" fill="{c}"/>')
                    s = f"{v:.2f}".replace(".", t["dec"])
                    if v == hi: tx(X(v) + 12, y + 4.5, s, 13, w=700)
                    else: tx(X(v) - 11, y + 4.5, s, 13, a="end") if X(v) - 42 > left else tx(X(v), y + 20, s, 12, a="middle")
                if phone: y += 14
            y += 44 if not phone else 34
        H = y - 14
        (OUT / f"winner-changes-{lang}{'-mobile' if phone else ''}.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d" xml:lang="{lang}">\n<title id="t">{t["title"]}</title>\n<desc id="d">{t["desc"]}</desc>\n<g font-family="system-ui, -apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif">\n<rect width="{W}" height="{H}" fill="#fbfaf6"/>\n' + "\n".join(o) + "\n</g></svg>\n")
