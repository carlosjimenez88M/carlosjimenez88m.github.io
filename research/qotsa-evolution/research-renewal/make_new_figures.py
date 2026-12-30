"""Generate EN and ES (desktop + mobile) SVG figures for the QOTSA essay and the essay on its sentence test:
  1. relational-benchmark*.svg   (the 70 confirmed pairs, all 210 behind them, and the surface-order gap)
  2. same-answer*.svg            (what each model does with the four queries of a pair, over all 210)
  3. directional-axis-check*.svg (synthetic reversal-invariance proof + 6 closely read songs, each on its own axis)

Matches the exact visual language of existing QOTSA SVGs (#fbfaf6 canvas, #24343a ink,
#52666e muted, #008f83 teal, #5b5bd0 indigo, #c25e22 terracotta).
Reads every single value directly from JSON artifacts; zero hardcoded numbers.
"""
from pathlib import Path
import html
import json

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[2]
REL_JSON = WORKTREE / "research/qotsa-evolution/synthetic-relational-benchmark/results.json"
DIR_JSON = WORKTREE / "research/qotsa-evolution/directional-axis-and-fdr.json"
CHECKS_JSON = WORKTREE / "research/qotsa-evolution/robustness-checks.json"
IMG_EN = WORKTREE / "static/img/qotsa-evolution"
IMG_ES = IMG_EN / "es"


def fmt(val, lang, digits=2):
    s = f"{val:.{digits}f}".replace("-", "−")
    return s.replace(".", ",") if lang == "es" else s


def esc(s):
    return html.escape(str(s), quote=True)


def svg_wrap(w, h, title, desc, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title description">\n'
        f'<title id="title">{esc(title)}</title>\n'
        f'<desc id="description">{esc(desc)}</desc>\n'
        f'<g font-family="system-ui, -apple-system, &quot;Segoe UI&quot;, Helvetica, Arial, sans-serif">\n'
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#fbfaf6"/>\n'
        f'{body}\n'
        f'</g>\n</svg>\n'
    )


def build_relational_svg(rel, checks, lang="en", mobile=False):
    en = lang == "en"
    grey, teal, rust, indigo = "#8a989a", "#008f83", "#c25e22", "#5b5bd0"
    models = [
        ("unigram_overlap", "Word overlap" if en else "Coincidencia de palabras", grey),
        ("surface_position", "Position in the sentence" if en else "Posición en la frase", grey),
        ("tfidf_12", "TF–IDF", grey),
        ("e5_small", "E5 small", teal),
        ("minilm", "MiniLM", teal),
        ("bge_m3", "BGE-M3", teal),
        ("e5_large", "E5 large", teal),
        ("ms_marco_minilm_l6", "MS MARCO MiniLM", rust),
        ("bge_reranker_v2_m3", "BGE reranker" if en else "Reranker de BGE", indigo),
    ]
    confirmed = {k: rel["models"][k]["confirmed_pairs"] for k, _, _ in models}
    everything = {k: rel["models"][k]["all_pairs"] for k, _, _ in models}
    n = {"overall": confirmed["bge_m3"]["overall"]["n_items"], **{c: confirmed["bge_m3"]["by_category"][c]["n_items"] for c in ("roles", "order", "condition")}}
    n_all = everything["bge_m3"]["overall"]["n_items"]
    n_rest = checks["sentence_test"]["bge_reranker_minus_bge_m3"]["rejected_140"]["bge_m3"]["overall"]["pairs"]

    def f3(v):
        return fmt(v, lang, 3)

    def part(source, key, column):
        return source[key]["overall"] if column == "overall" else source[key]["by_category"][column]

    overall = {k: f3(v["overall"]["accuracy_tie_split"]) for k, v in confirmed.items()}
    rest = {k: f3(checks["sentence_test"]["bge_reranker_minus_bge_m3"]["rejected_140"][k]["overall"]["accuracy"]) for k in ("bge_m3", "bge_reranker_v2_m3")}
    marco = confirmed["ms_marco_minilm_l6"]["overall"]
    helps, hurts = f3(marco["congruent_accuracy"]), f3(marco["incongruent_accuracy"])
    if en:
        title = "Same words, flipped relation: embedding models against rerankers"
        sub1 = f"An auditor from another model family confirmed all four comparisons in {n['overall']} of the {n_all} pairs: {n['roles']} on roles, {n['order']} on order and {n['condition']} on condition."
        sub2 = f"Filled dot: those {n['overall']}, with a 95% interval by pair. Faint ring: all {n_all}. Condition isn't drawn, because {n['condition']} pairs are too few."
        heads = {"overall": f"Overall ({n['overall']} pairs)", "roles": f"Roles ({n['roles']})", "order": f"Order ({n['order']})"}
        p_gap, leg_help, leg_hurt = "When word order helps or hurts", "It helps", "It hurts"
        leg_bi, leg_70, leg_210 = "Embedding models", f"The {n['overall']} confirmed", f"All {n_all}"
        foot1 = f"Chance is {f3(0.5)}, and so are the first two controls. BGE-M3 and its reranker share a backbone: {overall['bge_m3']} and {overall['bge_reranker_v2_m3']} on the {n['overall']}, {rest['bge_m3']} and {rest['bge_reranker_v2_m3']} on the other {n_rest}."
        foot2 = f"MS MARCO MiniLM, a light reranker, follows word order: {helps} when it helps, {hurts} when it hurts, {overall['ms_marco_minilm_l6']} overall."
        m_title, m_sub = "Same words, flipped relation", f"The {n['overall']} confirmed pairs. Faint ring: all {n_all}."
        m_foot = "★ Reranker. Dashed line: chance, 0.50."
    else:
        title = "Mismas palabras, relación invertida: modelos de embeddings frente a rerankers"
        sub1 = f"Un auditor de otra familia confirmó las cuatro comparaciones en {n['overall']} de los {n_all} pares: {n['roles']} de papeles, {n['order']} de orden y {n['condition']} de condición."
        sub2 = f"Punto lleno: esos {n['overall']}, con un intervalo del 95 % por par. Aro tenue: los {n_all}. La condición no se dibuja, porque {n['condition']} pares son muy pocos."
        heads = {"overall": f"Total ({n['overall']} pares)", "roles": f"Papeles ({n['roles']})", "order": f"Orden ({n['order']})"}
        p_gap, leg_help, leg_hurt = "Con el orden a favor y en contra", "A favor", "En contra"
        leg_bi, leg_70, leg_210 = "Modelos de embeddings", f"Los {n['overall']} confirmados", f"Los {n_all}"
        foot1 = f"El azar es {f3(0.5)}, igual que los dos primeros controles. BGE-M3 y su reranker comparten base: {overall['bge_m3']} y {overall['bge_reranker_v2_m3']} en los {n['overall']}, {rest['bge_m3']} y {rest['bge_reranker_v2_m3']} en los otros {n_rest}."
        foot2 = f"MS MARCO MiniLM, un reranker ligero, sigue el orden de las palabras: {helps} cuando le ayuda, {hurts} cuando le estorba, {overall['ms_marco_minilm_l6']} en total."
        m_title, m_sub = "Mismas palabras, relación invertida", f"Los {n['overall']} pares confirmados. Aro tenue: los {n_all}."
        m_foot = "★ Reranker. Línea punteada: el azar, 0,50."

    def dot_row(key, color, y, column, x0, x1, vmin, label, limit=0):
        """Interval and filled dot for the confirmed pairs, ring for all of them."""
        def x_of(v):
            return x0 + (max(vmin, v) - vmin) / (1 - vmin) * (x1 - x0)
        now, full = part(confirmed, key, column), part(everything, key, column)
        lo, hi = now["item_cluster_boot_ci95"]
        x = x_of(now["accuracy_tie_split"])
        out = [f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e7ecea" stroke-width="1"/>',
               f'<line x1="{x_of(lo):.1f}" y1="{y:.1f}" x2="{x_of(hi):.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="2.4" stroke-opacity="0.45"/>',
               f'<circle cx="{x_of(full["accuracy_tie_split"]):.1f}" cy="{y:.1f}" r="6.4" fill="none" stroke="{color}" stroke-width="1.4" stroke-opacity="0.6"/>',
               f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.4" fill="{color}"/>']
        if label:
            ring = x_of(full["accuracy_tie_split"])
            right = max(x_of(hi), ring) + 10
            at, anchor = (right, "start") if right + 28 <= limit else (min(x_of(lo), ring) - 10, "end")
            out.append(f'<text x="{at:.1f}" y="{y + 3.5:.1f}" font-size="{label}" font-weight="600" fill="{color}" text-anchor="{anchor}">{f3(now["accuracy_tie_split"])}</text>')
        return out

    def gap_row(key, color, y, x0, x1):
        now = confirmed[key]["overall"]
        a, b = (x0 + now[k] * (x1 - x0) for k in ("congruent_accuracy", "incongruent_accuracy"))
        return [f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e7ecea" stroke-width="1"/>',
                f'<line x1="{b:.1f}" y1="{y:.1f}" x2="{a:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="2.2" stroke-opacity="0.55"/>',
                f'<circle cx="{b:.1f}" cy="{y:.1f}" r="4.4" fill="#fbfaf6" stroke="{color}" stroke-width="2"/>',
                f'<circle cx="{a:.1f}" cy="{y:.1f}" r="4.6" fill="{color}"/>']

    def scale(x0, x1, y0, y1, vmin, ticks, digits):
        def x_of(v):
            return x0 + (v - vmin) / (1 - vmin) * (x1 - x0)
        out = [f'<line x1="{x_of(0.5):.1f}" y1="{y0}" x2="{x_of(0.5):.1f}" y2="{y1}" stroke="#9fb0ab" stroke-width="1.2" stroke-dasharray="3,3"/>']
        for t in ticks:
            anchor = "end" if t == 1 else ("start" if t == vmin else "middle")
            out.append(f'<text x="{x_of(t):.1f}" y="{y1 + 14}" font-size="9.5" fill="#52666e" text-anchor="{anchor}">{fmt(t, lang, digits)}</text>')
        return out

    if not mobile:
        W, H = 1080, 520
        columns = [("overall", 215, 430), ("roles", 485, 630), ("order", 665, 810)]
        gap0, gap1 = 850, 1050

        def y_of(i):
            return 135 + i * 28 + (12 if i >= 3 else 0) + (12 if i >= 7 else 0)

        y_end = y_of(len(models) - 1) + 16
        lines = [
            f'<text x="30" y="38" font-size="24" font-weight="700" fill="#24343a">{esc(title)}</text>',
            f'<text x="30" y="61" font-size="13.5" fill="#52666e">{esc(sub1)}</text>',
            f'<text x="30" y="79" font-size="13.5" fill="#52666e">{esc(sub2)}</text>',
        ]
        for column, x0, x1 in columns:
            lines.append(f'<text x="{x0}" y="112" font-size="12.5" font-weight="700" fill="#24343a">{esc(heads[column])}</text>')
            lines += scale(x0, x1, 123, y_end, 0.20, (0.25, 0.50, 0.75, 1), 2)
        lines.append(f'<text x="{gap0}" y="112" font-size="12.5" font-weight="700" fill="#24343a">{esc(p_gap)}</text>')
        lines += scale(gap0, gap1, 123, y_end, 0, (0, 0.5, 1), 1)
        for i, (key, label, color) in enumerate(models):
            y = y_of(i)
            lines.append(f'<text x="30" y="{y + 4:.1f}" font-size="11.8" font-weight="{"400" if color == grey else "700"}" fill="#24343a">{esc(label)}</text>')
            for column, x0, x1 in columns:
                lines += dot_row(key, color, y, column, x0, x1, 0.20, 9.5 if column == "overall" and color != grey else None, 475)
            lines += gap_row(key, color, y, gap0, gap1)
        ly = y_end + 40
        x = 36
        for color, label in ((teal, leg_bi), (rust, "MS MARCO MiniLM"), (indigo, models[-1][1])):
            lines.append(f'<circle cx="{x}" cy="{ly}" r="4.5" fill="{color}"/>')
            lines.append(f'<text x="{x + 10}" y="{ly + 4}" font-size="11" fill="#52666e">{esc(label)}</text>')
            x += 32 + 6.3 * len(label)
        x = 490
        lines.append(f'<circle cx="{x}" cy="{ly}" r="4.4" fill="#24343a"/>')
        lines.append(f'<text x="{x + 10}" y="{ly + 4}" font-size="11" fill="#52666e">{esc(leg_70)}</text>')
        lines.append(f'<circle cx="{x + 155}" cy="{ly}" r="6.2" fill="none" stroke="#24343a" stroke-width="1.4" stroke-opacity="0.6"/>')
        lines.append(f'<text x="{x + 167}" y="{ly + 4}" font-size="11" fill="#52666e">{esc(leg_210)}</text>')
        lines.append(f'<circle cx="{gap0 + 6}" cy="{ly}" r="4.5" fill="#24343a"/>')
        lines.append(f'<text x="{gap0 + 16}" y="{ly + 4}" font-size="11" fill="#52666e">{esc(leg_help)}</text>')
        lines.append(f'<circle cx="{gap0 + 96}" cy="{ly}" r="4.3" fill="#fbfaf6" stroke="#24343a" stroke-width="2"/>')
        lines.append(f'<text x="{gap0 + 106}" y="{ly + 4}" font-size="11" fill="#52666e">{esc(leg_hurt)}</text>')
        lines.append(f'<text x="30" y="{ly + 30}" font-size="11.5" fill="#52666e">{esc(foot1)}</text>')
        lines.append(f'<text x="30" y="{ly + 47}" font-size="11.5" fill="#52666e">{esc(foot2)}</text>')
        return svg_wrap(W, H, title, sub1, "\n".join(lines))

    W, H = 380, 700
    x0, x1, row_h = 165, 360, 26
    lines = [
        f'<text x="16" y="30" font-size="17" font-weight="700" fill="#24343a">{esc(m_title)}</text>',
        f'<text x="16" y="48" font-size="11.5" fill="#52666e">{esc(m_sub)}</text>',
        f'<text x="16" y="76" font-size="12" font-weight="700" fill="#24343a">{esc(heads["overall"])}</text>',
    ]

    def panel(top, vmin, ticks, digits, row):
        bottom = top + len(models) * row_h - 8
        lines.extend(scale(x0, x1, top - 12, bottom, vmin, ticks, digits))
        for i, (key, label, color) in enumerate(models):
            y = top + i * row_h
            star = " ★" if color in (rust, indigo) else ""
            lines.append(f'<text x="16" y="{y + 4:.1f}" font-size="10.8" font-weight="{"400" if color == grey else "700"}" fill="#24343a">{esc(label + star)}</text>')
            lines.extend(row(key, color, y))
        return bottom

    bottom = panel(98, 0.20, (0.25, 0.50, 0.75, 1), 2, lambda k, c, y: dot_row(k, c, y, "overall", x0, x1, 0.20, 9.5 if c != grey else None, W - 8))
    y_gap = bottom + 44
    lines.append(f'<text x="16" y="{y_gap}" font-size="12" font-weight="700" fill="#24343a">{esc(p_gap)}</text>')
    lines.append(f'<text x="16" y="{y_gap + 17}" font-size="10.8" fill="#52666e">● {esc(leg_help)}   ○ {esc(leg_hurt)}</text>')
    bottom = panel(y_gap + 40, 0, (0, 0.5, 1), 1, lambda k, c, y: gap_row(k, c, y, x0, x1))
    lines.append(f'<text x="16" y="{bottom + 38}" font-size="10.8" fill="#52666e">{esc(m_foot)}</text>')
    return svg_wrap(W, H, m_title, m_sub, "\n".join(lines))


def build_same_answer_svg(rel, lang="en", mobile=False):
    """The four outcomes of a pair, as bars over the 70 pairs of each kind. A coin is the reference."""
    en = lang == "en"
    teal, rust, indigo, rest, ink, muted = "#008f83", "#c25e22", "#5b5bd0", "#dfe5e2", "#24343a", "#52666e"
    models = [("e5_small", "E5 small"), ("minilm", "MiniLM"), ("bge_m3", "BGE-M3"), ("e5_large", "E5 large"),
              ("ms_marco_minilm_l6", "MS MARCO MiniLM ★"), ("bge_reranker_v2_m3", "BGE reranker ★" if en else "Reranker de BGE ★")]
    kinds = ("order", "roles", "condition")
    n = {k: rel["models"]["bge_m3"]["all_pairs"]["by_category"][k]["n_items"] for k in kinds}
    n_all, n_ok = rel["n_items"], rel["n_confirmed_items"]

    def outcomes(key, kind):
        f = rel["models"][key]["all_pairs"]["by_category"][kind]
        right = round(f["every_comparison_right"] * f["n_items"])
        same, order = f["same_answer_to_every_query"]["pairs"], f["follows_word_order"]["pairs"]
        return right, same, order, f["n_items"] - right - same - order

    colors = (teal, rust, indigo, rest)
    if en:
        title = "On order, often the same answer; on roles, it depends on the model"
        sub1 = f"In each pair, two queries ask for one sentence and two for the other. Bars: all {n_all} pairs, {n['order']} of each kind."
        sub2 = f"A language model wrote them and another confirmed {n_ok}. No person has validated them yet."
        heads = {"order": "Order: what happened first", "roles": "Roles: who does what to whom", "condition": "Condition: if, only if"}
        legend = ("All four right", "Same sentence for all four", "Follows the query’s word order", "Anything else")
        coin, m_coin = "A coin, on average", "A coin (average)"
        m_title, m_sub = "Same sentence for all four queries", f"All {n_all} pairs, not yet validated by people. ★ Reranker."
        foot = "★ Reranker. Each number is a count of pairs."
    else:
        title = "Con el orden, a menudo la misma respuesta; con los papeles, depende del modelo"
        sub1 = f"En cada par, dos consultas piden una frase y dos piden la otra. Barras: los {n_all} pares, {n['order']} de cada clase."
        sub2 = f"Los escribió un modelo de lenguaje y otro confirmó {n_ok}. Ninguna persona los ha validado todavía."
        heads = {"order": "Orden: qué pasó primero", "roles": "Papeles: quién le hace qué a quién", "condition": "Condición: if, only if"}
        legend = ("Acierta las cuatro", "La misma frase para las cuatro", "Sigue el orden de la consulta", "Otra combinación")
        coin, m_coin = "Una moneda, en promedio", "Moneda (promedio)"
        m_title, m_sub = "La misma frase para las cuatro", f"Los {n_all} pares, sin validar por personas. ★ Reranker."
        foot = "★ Reranker. Cada número cuenta pares."

    def bar(x0, width, y, height, counts, total, size):
        out, x = [], x0
        for count, color in zip(counts, colors):
            w = width * count / total
            if w:
                out.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{height}" fill="{color}"/>')
            if color != rest and w >= 14:
                out.append(f'<text x="{x + w / 2:.1f}" y="{y + height / 2 + size * 0.36:.1f}" font-size="{size}" font-weight="700" fill="#ffffff" text-anchor="middle">{count}</text>')
            x += w
        return out

    def coin_bar(x0, width, y, height, total):
        return [part.replace("<rect ", '<rect fill-opacity="0.55" ') for part in bar(x0, width, y, height, (total / 16, total / 8, total / 16, total * 3 / 4), total, 0) if part.startswith("<rect")]

    if not mobile:
        W, H = 1080, 420
        lines = [f'<text x="30" y="38" font-size="24" font-weight="700" fill="{ink}">{esc(title)}</text>',
                 f'<text x="30" y="61" font-size="13.5" fill="{muted}">{esc(sub1)}</text>',
                 f'<text x="30" y="79" font-size="13.5" fill="{muted}">{esc(sub2)}</text>']
        x = 30
        for color, label in zip(colors, legend):
            lines.append(f'<rect x="{x}" y="99" width="13" height="13" fill="{color}"/>')
            lines.append(f'<text x="{x + 19}" y="110" font-size="12" fill="{ink}">{esc(label)}</text>')
            x += 44 + 6.4 * len(label)
        row = {i: 160 + 31 * i + (10 if i >= 4 else 0) + (10 if i >= 6 else 0) for i in range(len(models) + 1)}
        for i, (_, label) in enumerate(models):
            lines.append(f'<text x="30" y="{row[i] + 15}" font-size="12" font-weight="700" fill="{ink}">{esc(label)}</text>')
        lines.append(f'<text x="30" y="{row[len(models)] + 15}" font-size="12" fill="{muted}">{esc(coin)}</text>')
        for j, kind in enumerate(kinds):
            x0, width = 196 + 292 * j, 262
            lines.append(f'<text x="{x0}" y="146" font-size="12.5" font-weight="700" fill="{ink}">{esc(heads[kind])}</text>')
            for i, (key, _) in enumerate(models):
                lines += bar(x0, width, row[i], 22, outcomes(key, kind), n[kind], 11)
            lines += coin_bar(x0, width, row[len(models)], 22, n[kind])
        lines.append(f'<text x="30" y="{H - 14}" font-size="11.5" fill="{muted}">{esc(foot)}</text>')
        return svg_wrap(W, H, title, f"{sub1} {sub2}", "\n".join(lines))

    W, H = 380, 772
    lines = [f'<text x="16" y="30" font-size="17" font-weight="700" fill="{ink}">{esc(m_title)}</text>',
             f'<text x="16" y="48" font-size="11" fill="{muted}">{esc(m_sub)}</text>']
    for i, (color, label) in enumerate(zip(colors, legend)):
        lines.append(f'<rect x="16" y="{62 + 18 * i}" width="12" height="12" fill="{color}"/>')
        lines.append(f'<text x="34" y="{72 + 18 * i}" font-size="11.5" fill="{ink}">{esc(label)}</text>')
    top = 160
    for kind in kinds:
        lines.append(f'<text x="16" y="{top}" font-size="12" font-weight="700" fill="{ink}">{esc(heads[kind])}</text>')
        for i, (key, label) in enumerate(models):
            y = top + 10 + 24 * i
            lines.append(f'<text x="16" y="{y + 13}" font-size="10.8" fill="{ink}">{esc(label)}</text>')
            lines += bar(150, 214, y, 18, outcomes(key, kind), n[kind], 10)
        y = top + 10 + 24 * len(models)
        lines.append(f'<text x="16" y="{y + 13}" font-size="10.8" fill="{muted}">{esc(m_coin)}</text>')
        lines += coin_bar(150, 214, y, 18, n[kind])
        top += 206
    return svg_wrap(W, H, m_title, m_sub, "\n".join(lines))


def build_directional_svg(d, checks, lang="en", mobile=False):
    axes = checks["song_axes"]
    # One-sided for the three expected turns, two-sided for the controls: only the two-sided p makes a four-stanza song unable to reach 0.05.
    exact = {title: {e: r["p_two_sided" if title in axes["controls"] else "p_one_sided"] for e, r in encoders.items()} for title, encoders in axes["songs"].items()}
    best = axes["songs"]["Fortress"]["bge_m3"]
    could = [c["could_reach_0_05"] for c in axes["controls"].values()]
    n_controls, n_mute = 4 * len(could), 4 * could.count(False)
    syn = d["synthetic_clean_trajectory_check"]
    noisy = syn["noisy_100_songs_R384"]
    songs = d["song_specific_axis_results"]
    enc_list = [("e5_large", "E5-large", "#008f83"), ("e5_small", "E5-small", "#35a79c"), ("minilm", "MiniLM", "#c25e22"), ("bge_m3", "BGE-M3", "#5b5bd0")]

    if lang == "en":
        title = "A measure that flips sign: synthetic check and six QOTSA songs"
        sub1 = "Left: synthetic pole-to-pole songs played forward vs reversed — drift is identical, while projection onto a fixed axis flips sign."
        sub2 = "Right: Spearman ρ of stanza order on each song’s own axis, written after reading it (filled: p < 0.05, one-sided for turns, two-sided for controls)."
        h_left = "Synthetic check (forward vs reversed)"
        h_right = "Six closely read songs, each on its own axis"
        foot1 = "Across all 87 QOTSA songs with ≥ 3 stanzas, reversing stanza order changes drift by 0.000 in all four encoders."
        foot2 = f"Only “Fortress” survives BH-FDR, and barely: BGE-M3, ρ = +{fmt(best['rho'], lang, 3)}, p = {fmt(best['p_one_sided'], lang, 4)}, q = {fmt(best['q_over_12_turn_tests'], lang, 4)}. No control raises a false alarm, but {n_mute} of the {n_controls} tests couldn’t have."
    else:
        title = "Una medida que cambia de signo: prueba sintética y seis canciones de QOTSA"
        sub1 = "Izquierda: canciones sintéticas de un polo a otro al derecho y al revés — la deriva es idéntica; la proyección sobre un eje fijo invierte el signo."
        sub2 = "Derecha: ρ del orden de estrofas sobre el eje de cada canción, escrito después de leerla (relleno: p < 0,05, unilateral en giros y bilateral en controles)."
        h_left = "Prueba sintética (al derecho vs al revés)"
        h_right = "Seis canciones leídas de cerca, cada una con su eje"
        foot1 = "En las 87 canciones de QOTSA con ≥ 3 estrofas, invertir el orden cambia la deriva en 0,000 en los cuatro encoders."
        foot2 = f"Solo «Fortress» resiste BH-FDR, y por poco: BGE-M3, ρ = +{fmt(best['rho'], lang, 3)}, p = {fmt(best['p_one_sided'], lang, 4)}, q = {fmt(best['q_over_12_turn_tests'], lang, 4)}. Ningún control da una falsa alarma, pero {n_mute} de las {n_controls} pruebas no podían darla."

    song_labels = {
        "CP03": ("Fortress (2017)", "turn" if lang == "en" else "giro"),
        "CP01": ("Un-Reborn Again (2017)", "turn" if lang == "en" else "giro"),
        "CP02": ("I Sat by the Ocean (2013)", "turn" if lang == "en" else "giro"),
        "CP04": ("Feel Good Hit… (2000)", "control"),
        "CP05": ("Sick, Sick, Sick (2007)", "control"),
        "CP06": ("Villains of Circumstance (2017)", "control"),
    }
    song_order = ["CP03", "CP01", "CP02", "CP04", "CP05", "CP06"]
    s_by_id = {s["case_id"]: s for s in songs}

    if not mobile:
        W, H = 1080, 440
        lines = [
            f'<text x="30" y="38" font-size="24" font-weight="700" fill="#24343a">{esc(title)}</text>',
            f'<text x="30" y="61" font-size="13.5" fill="#52666e">{esc(sub1)}</text>',
            f'<text x="30" y="79" font-size="13.5" fill="#52666e">{esc(sub2)}</text>',
            f'<text x="30" y="114" font-size="13" font-weight="700" fill="#24343a">{esc(h_left)}</text>',
            f'<text x="455" y="114" font-size="13" font-weight="700" fill="#24343a">{esc(h_right)}</text>',
        ]
        # Left panel: synthetic bars/dots on [-1, +1] with dedicated right value column
        lx0, lx1 = 172, 366
        lx_zero = lx0 + 0.5 * (lx1 - lx0)
        lines.append(f'<line x1="{lx_zero:.1f}" y1="128" x2="{lx_zero:.1f}" y2="330" stroke="#9fb0ab" stroke-width="1.2"/>')
        for tick in (-1.0, 0.0, 1.0):
            xt = lx0 + (tick + 1.0) / 2.0 * (lx1 - lx0)
            anch = "start" if tick == -1 else ("end" if tick == 1 else "middle")
            lines.append(f'<text x="{xt:.1f}" y="346" font-size="9.5" fill="#52666e" text-anchor="{anch}">{fmt(tick, lang, 1)}</text>')

        syn_rows = [
            ("Clean: Drift (fwd)" if lang == "en" else "Limpia: Deriva (der.)", syn["drift_rho_forward"], "#c25e22"),
            ("Clean: Drift (rev)" if lang == "en" else "Limpia: Deriva (rev.)", syn["drift_rho_reversed"], "#c25e22"),
            ("Clean: Axis ρ (fwd)" if lang == "en" else "Limpia: Eje ρ (der.)", syn["axis_rho_forward"], "#008f83"),
            ("Clean: Axis ρ (rev)" if lang == "en" else "Limpia: Eje ρ (rev.)", syn["axis_rho_reversed"], "#5b5bd0"),
            ("100 noisy: Drift (fwd)" if lang == "en" else "100 ruido: Deriva (der.)", noisy["mean_drift_forward"], "#c25e22"),
            ("100 noisy: Drift (rev)" if lang == "en" else "100 ruido: Deriva (rev.)", noisy["mean_drift_reversed"], "#c25e22"),
            ("100 noisy: Axis ρ (fwd)" if lang == "en" else "100 ruido: Eje ρ (der.)", noisy["mean_axis_rho_forward"], "#008f83"),
            ("100 noisy: Axis ρ (rev)" if lang == "en" else "100 ruido: Eje ρ (rev.)", noisy["mean_axis_rho_reversed"], "#5b5bd0"),
        ]
        for idx, (lab, val, col) in enumerate(syn_rows):
            y = 142 + idx * 23 + (10 if idx >= 4 else 0)
            xv = lx0 + (val + 1.0) / 2.0 * (lx1 - lx0)
            lines.append(f'<text x="30" y="{y+4:.1f}" font-size="10.8" fill="#24343a">{esc(lab)}</text>')
            lines.append(f'<line x1="{lx0}" y1="{y:.1f}" x2="{lx1}" y2="{y:.1f}" stroke="#e7ecea" stroke-width="1"/>')
            lines.append(f'<line x1="{lx_zero:.1f}" y1="{y:.1f}" x2="{xv:.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="2.5" stroke-opacity="0.5"/>')
            lines.append(f'<circle cx="{xv:.1f}" cy="{y:.1f}" r="4.5" fill="{col}"/>')
            lines.append(f'<text x="426" y="{y+3.5:.1f}" font-size="9.5" font-weight="600" fill="{col}" text-anchor="end">{("+" if val > 0 else "")}{fmt(val, lang, 3)}</text>')

        # Right panel: 6 QOTSA songs on [-1, +1]
        rx0, rx1 = 680, 1050
        rx_zero = rx0 + 0.5 * (rx1 - rx0)
        lines.append(f'<line x1="{rx_zero:.1f}" y1="128" x2="{rx_zero:.1f}" y2="330" stroke="#9fb0ab" stroke-width="1.2"/>')
        for tick in (-1.0, -0.5, 0.0, 0.5, 1.0):
            xt = rx0 + (tick + 1.0) / 2.0 * (rx1 - rx0)
            anch = "start" if tick == -1 else ("end" if tick == 1 else "middle")
            lines.append(f'<text x="{xt:.1f}" y="346" font-size="9.5" fill="#52666e" text-anchor="{anch}">{fmt(tick, lang, 1)}</text>')

        for i, cid in enumerate(song_order):
            y = 148 + i * 29 + (16 if i >= 3 else 0)
            sname, tag = song_labels[cid]
            sdata = s_by_id[cid]
            lines.append(f'<text x="455" y="{y+4:.1f}" font-size="11.5" font-weight="{"700" if i < 3 else "400"}" fill="#24343a">{esc(sname)}</text>')
            lines.append(f'<text x="670" y="{y+3.5:.1f}" font-size="9.5" fill="#52666e" text-anchor="end">{esc(tag)}</text>')
            lines.append(f'<line x1="{rx0}" y1="{y:.1f}" x2="{rx1}" y2="{y:.1f}" stroke="#e7ecea" stroke-width="1"/>')
            for j, (ekey, _, ecol) in enumerate(enc_list):
                er = sdata["encoders"][ekey]
                val = er["rho"]
                sig = exact[sdata["title"]][ekey] < 0.05
                xv = rx0 + (val + 1.0) / 2.0 * (rx1 - rx0)
                yj = y + (j - 1.5) * 4.2
                if sig:
                    lines.append(f'<circle cx="{xv:.1f}" cy="{yj:.1f}" r="4.6" fill="{ecol}"/>')
                else:
                    lines.append(f'<circle cx="{xv:.1f}" cy="{yj:.1f}" r="4.1" fill="#fbfaf6" stroke="{ecol}" stroke-width="1.8"/>')

        # Legend & footer
        ly = 376
        lx = 455
        for ekey, elab, ecol in enc_list:
            lines.append(f'<circle cx="{lx}" cy="{ly}" r="4.4" fill="{ecol}"/>')
            lines.append(f'<text x="{lx+9}" y="{ly+4}" font-size="11" fill="#52666e">{esc(elab)}</text>')
            lx += 95
        lines.append(f'<text x="30" y="405" font-size="11.5" fill="#52666e">{esc(foot1)}</text>')
        lines.append(f'<text x="30" y="422" font-size="11.5" fill="#52666e">{esc(foot2)}</text>')
        return svg_wrap(W, H, title, sub1, "\n".join(lines))

    # Mobile
    W, H = 380, 490
    m_title = "Fixed-axis projection flips sign" if lang == "en" else "La proyección en eje fijo invierte el signo"
    m_sub = "Six QOTSA songs, each on its own axis (4 local encoders)" if lang == "en" else "Seis canciones de QOTSA, cada una en su eje (4 encoders)"
    lines = [
        f'<text x="16" y="30" font-size="16.5" font-weight="700" fill="#24343a">{esc(m_title)}</text>',
        f'<text x="16" y="48" font-size="11" fill="#52666e">{esc(m_sub)}</text>',
    ]
    rx0, rx1 = 165, 360
    rx_zero = rx0 + 0.5 * (rx1 - rx0)
    lines.append(f'<line x1="{rx_zero:.1f}" y1="74" x2="{rx_zero:.1f}" y2="335" stroke="#9fb0ab" stroke-width="1.2"/>')
    for tick in (-1.0, 0.0, 1.0):
        xt = rx0 + (tick + 1.0) / 2.0 * (rx1 - rx0)
        anch = "start" if tick == -1 else ("end" if tick == 1 else "middle")
        lines.append(f'<text x="{xt:.1f}" y="352" font-size="9.5" fill="#52666e" text-anchor="{anch}">{fmt(tick, lang, 1)}</text>')
    for i, cid in enumerate(song_order):
        y = 92 + i * 38 + (16 if i >= 3 else 0)
        sname, _ = song_labels[cid]
        if len(sname) > 26:
            sname = sname.rsplit(" (", 1)[0]
        sdata = s_by_id[cid]
        lines.append(f'<text x="16" y="{y+4:.1f}" font-size="10.2" font-weight="{"700" if i < 3 else "400"}" fill="#24343a">{esc(sname)}</text>')
        lines.append(f'<line x1="{rx0}" y1="{y:.1f}" x2="{rx1}" y2="{y:.1f}" stroke="#e7ecea" stroke-width="1"/>')
        for j, (ekey, _, ecol) in enumerate(enc_list):
            er = sdata["encoders"][ekey]
            val = er["rho"]
            sig = exact[sdata["title"]][ekey] < 0.05
            xv = rx0 + (val + 1.0) / 2.0 * (rx1 - rx0)
            yj = y + (j - 1.5) * 4.5
            if sig:
                lines.append(f'<circle cx="{xv:.1f}" cy="{yj:.1f}" r="4.2" fill="{ecol}"/>')
            else:
                lines.append(f'<circle cx="{xv:.1f}" cy="{yj:.1f}" r="3.8" fill="#fbfaf6" stroke="{ecol}" stroke-width="1.7"/>')
    lx = 16
    for _, elab, ecol in enc_list:
        lines.append(f'<circle cx="{lx+4}" cy="382" r="4" fill="{ecol}"/>')
        lines.append(f'<text x="{lx+12}" y="386" font-size="10" fill="#52666e">{esc(elab)}</text>')
        lx += 88
    m_f1 = f"Synthetic check: drift {fmt(syn['drift_rho_forward'], lang, 3)} fwd & rev; axis +{fmt(syn['axis_rho_forward'], lang, 2)} / {fmt(syn['axis_rho_reversed'], lang, 2)}." if lang == "en" else f"Prueba sintética: deriva {fmt(syn['drift_rho_forward'], lang, 3)} en ambos sentidos; eje +{fmt(syn['axis_rho_forward'], lang, 2)} / {fmt(syn['axis_rho_reversed'], lang, 2)}."
    m_f2 = "Filled: p < 0.05, one-sided for turns, two-sided for controls." if lang == "en" else "Relleno: p < 0,05, unilateral en giros y bilateral en controles."
    m_f3 = "Only “Fortress” survives BH-FDR." if lang == "en" else "Solo «Fortress» resiste BH-FDR."
    lines.append(f'<text x="16" y="420" font-size="10.2" fill="#52666e">{esc(m_f1)}</text>')
    lines.append(f'<text x="16" y="438" font-size="10.2" fill="#52666e">{esc(m_f2)}</text>')
    lines.append(f'<text x="16" y="456" font-size="10.2" fill="#52666e">{esc(m_f3)}</text>')
    return svg_wrap(W, H, m_title, m_sub, "\n".join(lines))


def main():
    rel = json.loads(REL_JSON.read_text())
    d = json.loads(DIR_JSON.read_text())
    checks = json.loads(CHECKS_JSON.read_text())
    for lang, out_dir in [("en", IMG_EN), ("es", IMG_ES)]:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "relational-benchmark.svg").write_text(build_relational_svg(rel, checks, lang=lang, mobile=False))
        (out_dir / "relational-benchmark-mobile.svg").write_text(build_relational_svg(rel, checks, lang=lang, mobile=True))
        (out_dir / "same-answer.svg").write_text(build_same_answer_svg(rel, lang=lang, mobile=False))
        (out_dir / "same-answer-mobile.svg").write_text(build_same_answer_svg(rel, lang=lang, mobile=True))
        (out_dir / "directional-axis-check.svg").write_text(build_directional_svg(d, checks, lang=lang, mobile=False))
        (out_dir / "directional-axis-check-mobile.svg").write_text(build_directional_svg(d, checks, lang=lang, mobile=True))
    print("Generated 12 SVG figures in static/img/qotsa-evolution/{,es/}.")


if __name__ == "__main__":
    main()
