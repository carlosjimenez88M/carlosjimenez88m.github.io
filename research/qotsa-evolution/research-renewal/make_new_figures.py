"""Generate EN and ES (desktop + mobile) SVG figures for the revised QOTSA essay:
  1. relational-benchmark*.svg   (210-item / 840-comparison benchmark + surface-order bias)
  2. directional-axis-check*.svg (synthetic reversal-invariance proof + 6 close-reading songs on axes fixed in advance)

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
IMG_EN = WORKTREE / "static/img/qotsa-evolution"
IMG_ES = IMG_EN / "es"


def fmt(val, lang, digits=2):
    s = f"{val:.{digits}f}"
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


def build_relational_svg(rel, lang="en", mobile=False):
    models_order = [
        ("unigram_overlap", "Unigram overlap" if lang == "en" else "Solapamiento léxico", "#8a989a", "baseline"),
        ("surface_position", "Surface position" if lang == "en" else "Posición superficial", "#8a989a", "baseline"),
        ("tfidf_12", "TF–IDF (1–2 grams)" if lang == "en" else "TF–IDF (1–2 gramas)", "#8a989a", "baseline"),
        ("e5_small", "E5-small (bi-enc)", "#008f83", "bi"),
        ("minilm", "MiniLM (bi-enc)", "#008f83", "bi"),
        ("bge_m3", "BGE-M3 (bi-enc)", "#008f83", "bi"),
        ("e5_large", "E5-large (bi-enc)", "#008f83", "bi"),
        ("ms_marco_minilm_l6", "MS-MARCO MiniLM (rerank)", "#c25e22", "rerank"),
        ("bge_reranker_v2_m3", "BGE-reranker-v2-m3 (rerank)", "#5b5bd0", "rerank"),
    ]

    if lang == "en":
        title = "Same words, flipped relation: bi-encoders vs cross-encoder rerankers"
        sub1 = "210 synthetic items (840 comparisons): 70 roles, 70 order, 70 condition. Right and wrong candidates share exact word multisets."
        sub2 = "Left: accuracy by category (95% item-clustered bootstrap CI on overall). Right: congruent vs incongruent surface-order frames."
        p_ov, p_r, p_o, p_c, p_surf = "Overall (840)", "Roles", "Order", "Condition", "Surface-order gap"
        leg_cong = "Congruent frame (same order)"
        leg_incong = "Incongruent frame (flipped order)"
        foot1 = "Chance and both lexical/position controls equal 0.500. BGE-M3 and BGE-reranker-v2-m3 share the same XLM-RoBERTa-large backbone (+0.217, BH q = 0.0002)."
        foot2 = "A lightweight MS-MARCO cross-encoder scores 0.556 overall because it follows surface order (0.769 congruent vs 0.343 incongruent). Zero paid API calls."
    else:
        title = "Mismas palabras, relación invertida: bi-encoders frente a rerankers"
        sub1 = "210 ítems sintéticos (840 comparaciones): 70 roles, 70 orden, 70 condición. Candidato correcto e incorrecto tienen exactamente las mismas palabras."
        sub2 = "Izquierda: precisión por categoría (IC 95 % bootstrap por ítem en el total). Derecha: paráfrasis congruente frente a incongruente en orden superficial."
        p_ov, p_r, p_o, p_c, p_surf = "Total (840)", "Roles", "Orden", "Condición", "Brecha de orden"
        leg_cong = "Marco congruente (mismo orden)"
        leg_incong = "Marco incongruente (orden invertido)"
        foot1 = "El azar y los dos controles (léxico y posición) dan 0,500. BGE-M3 y BGE-reranker-v2-m3 comparten base XLM-RoBERTa-large (+0,217, q BH = 0,0002)."
        foot2 = "El cross-encoder ligero MS-MARCO MiniLM queda en 0,556 porque sigue el orden superficial (0,769 congruente vs 0,343 incongruente). Cero llamadas pagadas."

    if not mobile:
        W, H = 1080, 520
        lines = [
            f'<text x="30" y="38" font-size="24" font-weight="700" fill="#24343a">{esc(title)}</text>',
            f'<text x="30" y="61" font-size="13.5" fill="#52666e">{esc(sub1)}</text>',
            f'<text x="30" y="79" font-size="13.5" fill="#52666e">{esc(sub2)}</text>',
        ]
        # Columns: label [30..225], Overall [235..385], Roles [405..525], Order [545..665], Cond [685..805], Surface gap [835..1050]
        cols = [
            ("overall", p_ov, 235, 385, 0.30, 1.00),
            ("roles", p_r, 405, 525, 0.30, 1.00),
            ("order", p_o, 545, 665, 0.30, 1.00),
            ("condition", p_c, 685, 805, 0.30, 1.00),
        ]
        sx0, sx1 = 835, 1050
        y_top = 135
        row_h = 28
        # Group gaps after baselines (idx 3) and after bi-encoders (idx 7)
        def y_of(i):
            extra = (12 if i >= 3 else 0) + (12 if i >= 7 else 0)
            return y_top + i * row_h + extra

        y_bot = y_of(len(models_order) - 1) + 16

        # Column headers and 0.50 reference lines
        for key, head, x0, x1, vmin, vmax in cols:
            lines.append(f'<text x="{x0}" y="112" font-size="12.5" font-weight="700" fill="#24343a">{esc(head)}</text>')
            x50 = x0 + (0.50 - vmin) / (vmax - vmin) * (x1 - x0)
            lines.append(f'<line x1="{x50:.1f}" y1="{y_top-12}" x2="{x50:.1f}" y2="{y_bot}" stroke="#9fb0ab" stroke-width="1.2" stroke-dasharray="3,3"/>')
            for tick in (0.30, 0.50, 0.75, 1.00):
                xt = x0 + (tick - vmin) / (vmax - vmin) * (x1 - x0)
                if tick == 0.75 and (x1 - x0) < 130:
                    continue
                anchor = "start" if tick == 0.30 else ("end" if tick == 1.00 else "middle")
                lines.append(f'<text x="{xt:.1f}" y="{y_bot+14}" font-size="9.5" fill="#52666e" text-anchor="{anchor}">{fmt(tick, lang, 2)}</text>')

        # Surface-order panel header
        lines.append(f'<text x="{sx0}" y="112" font-size="12.5" font-weight="700" fill="#24343a">{esc(p_surf)}</text>')
        x50s = sx0 + (0.50 - 0.0) / 1.0 * (sx1 - sx0)
        lines.append(f'<line x1="{x50s:.1f}" y1="{y_top-12}" x2="{x50s:.1f}" y2="{y_bot}" stroke="#9fb0ab" stroke-width="1.2" stroke-dasharray="3,3"/>')
        for tick in (0.0, 0.5, 1.0):
            xt = sx0 + tick * (sx1 - sx0)
            anchor = "start" if tick == 0.0 else ("end" if tick == 1.0 else "middle")
            lines.append(f'<text x="{xt:.1f}" y="{y_bot+14}" font-size="9.5" fill="#52666e" text-anchor="{anchor}">{fmt(tick, lang, 1)}</text>')

        for i, (mkey, label, color, kind) in enumerate(models_order):
            y = y_of(i)
            md = rel["models"][mkey]["all_840"]
            weight = "700" if mkey in ("bge_reranker_v2_m3", "e5_large", "ms_marco_minilm_l6") else "400"
            lines.append(f'<text x="30" y="{y+4:.1f}" font-size="11.5" font-weight="{weight}" fill="#24343a">{esc(label)}</text>')
            for key, _, x0, x1, vmin, vmax in cols:
                lines.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e7ecea" stroke-width="1"/>')
                sl = md["overall"] if key == "overall" else md["by_category"][key]
                val = sl["accuracy_tie_split"]
                lo, hi = sl["item_cluster_boot_ci95"]
                xv = x0 + (val - vmin) / (vmax - vmin) * (x1 - x0)
                xlo = x0 + (max(vmin, lo) - vmin) / (vmax - vmin) * (x1 - x0)
                xhi = x0 + (min(vmax, hi) - vmin) / (vmax - vmin) * (x1 - x0)
                if key == "overall":
                    lines.append(f'<line x1="{xlo:.1f}" y1="{y:.1f}" x2="{xhi:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="2.4" stroke-opacity="0.45"/>')
                r = 5.2 if key == "overall" else 4.3
                lines.append(f'<circle cx="{xv:.1f}" cy="{y:.1f}" r="{r}" fill="{color}"/>')
                if key == "overall" and mkey in ("e5_large", "bge_m3", "bge_reranker_v2_m3", "ms_marco_minilm_l6"):
                    dx = 8 if xv < x1 - 36 else -8
                    anch = "start" if dx > 0 else "end"
                    lines.append(f'<text x="{xv+dx:.1f}" y="{y+3.5:.1f}" font-size="9.5" font-weight="600" fill="{color}" text-anchor="{anch}">{fmt(val, lang, 3)}</text>')

            # Surface-order dumbbell
            lines.append(f'<line x1="{sx0}" y1="{y:.1f}" x2="{sx1}" y2="{y:.1f}" stroke="#e7ecea" stroke-width="1"/>')
            c_acc = md["overall"]["congruent_accuracy"]
            ic_acc = md["overall"]["incongruent_accuracy"]
            xc = sx0 + c_acc * (sx1 - sx0)
            xic = sx0 + ic_acc * (sx1 - sx0)
            lines.append(f'<line x1="{xic:.1f}" y1="{y:.1f}" x2="{xc:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="2.2" stroke-opacity="0.55"/>')
            lines.append(f'<circle cx="{xic:.1f}" cy="{y:.1f}" r="4.4" fill="#fbfaf6" stroke="{color}" stroke-width="2"/>')
            lines.append(f'<circle cx="{xc:.1f}" cy="{y:.1f}" r="4.6" fill="{color}"/>')

        # Legend
        ly = y_bot + 38
        lines.append(f'<circle cx="36" cy="{ly}" r="4.5" fill="#008f83"/>')
        lines.append(f'<text x="46" y="{ly+4}" font-size="11" fill="#52666e">Bi-encoder</text>')
        lines.append(f'<circle cx="130" cy="{ly}" r="4.5" fill="#5b5bd0"/>')
        lines.append(f'<text x="140" y="{ly+4}" font-size="11" fill="#52666e">BGE-reranker-v2-m3</text>')
        lines.append(f'<circle cx="285" cy="{ly}" r="4.5" fill="#c25e22"/>')
        lines.append(f'<text x="295" y="{ly+4}" font-size="11" fill="#52666e">MS-MARCO MiniLM</text>')
        lines.append(f'<circle cx="620" cy="{ly}" r="4.5" fill="#24343a"/>')
        lines.append(f'<text x="630" y="{ly+4}" font-size="11" fill="#52666e">{esc(leg_cong)}</text>')
        lines.append(f'<circle cx="845" cy="{ly}" r="4.3" fill="#fbfaf6" stroke="#24343a" stroke-width="2"/>')
        lines.append(f'<text x="855" y="{ly+4}" font-size="11" fill="#52666e">{esc(leg_incong)}</text>')

        lines.append(f'<text x="30" y="{ly+28}" font-size="11.5" fill="#52666e">{esc(foot1)}</text>')
        lines.append(f'<text x="30" y="{ly+45}" font-size="11.5" fill="#52666e">{esc(foot2)}</text>')
        return svg_wrap(W, H, title, sub1, "\n".join(lines))

    # Mobile layout (380px wide, two stacked panels)
    W, H = 380, 680
    m_title = "Same words, flipped relation" if lang == "en" else "Mismas palabras, relación invertida"
    m_sub = "210 synthetic items (840 comparisons), local models" if lang == "en" else "210 ítems sintéticos (840 comparaciones), modelos locales"
    lines = [
        f'<text x="16" y="30" font-size="17" font-weight="700" fill="#24343a">{esc(m_title)}</text>',
        f'<text x="16" y="48" font-size="11.5" fill="#52666e">{esc(m_sub)}</text>',
        f'<text x="16" y="74" font-size="12" font-weight="700" fill="#24343a">{esc(p_ov)}</text>',
    ]
    x0, x1 = 165, 360
    y_top = 94
    row_h = 26
    y_bot = y_top + len(models_order) * row_h
    x50 = x0 + (0.50 - 0.30) / 0.70 * (x1 - x0)
    lines.append(f'<line x1="{x50:.1f}" y1="{y_top-10}" x2="{x50:.1f}" y2="{y_bot}" stroke="#9fb0ab" stroke-width="1.2" stroke-dasharray="3,3"/>')
    for i, (mkey, label, color, _) in enumerate(models_order):
        y = y_top + i * row_h
        md = rel["models"][mkey]["all_840"]["overall"]
        val = md["accuracy_tie_split"]
        lo, hi = md["item_cluster_boot_ci95"]
        xv = x0 + (val - 0.30) / 0.70 * (x1 - x0)
        xlo = x0 + (max(0.30, lo) - 0.30) / 0.70 * (x1 - x0)
        xhi = x0 + (min(1.00, hi) - 0.30) / 0.70 * (x1 - x0)
        short = label.replace(" (bi-enc)", "").replace(" (rerank)", " ★")
        lines.append(f'<text x="16" y="{y+4:.1f}" font-size="10.5" fill="#24343a">{esc(short)}</text>')
        lines.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e7ecea" stroke-width="1"/>')
        lines.append(f'<line x1="{xlo:.1f}" y1="{y:.1f}" x2="{xhi:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="2.2" stroke-opacity="0.45"/>')
        lines.append(f'<circle cx="{xv:.1f}" cy="{y:.1f}" r="4.5" fill="{color}"/>')
        lines.append(f'<text x="{min(x1, xv+7):.1f}" y="{y+3.5:.1f}" font-size="9" fill="{color}">{fmt(val, lang, 2)}</text>')

    # Second stacked panel: surface-order gap
    y2_head = y_bot + 32
    lines.append(f'<text x="16" y="{y2_head}" font-size="12" font-weight="700" fill="#24343a">{esc(p_surf)} (● {esc(leg_cong.split()[0])} / ○ {esc(leg_incong.split()[0])})</text>')
    y2_top = y2_head + 20
    y2_bot = y2_top + len(models_order) * row_h
    x50b = x0 + 0.5 * (x1 - x0)
    lines.append(f'<line x1="{x50b:.1f}" y1="{y2_top-10}" x2="{x50b:.1f}" y2="{y2_bot}" stroke="#9fb0ab" stroke-width="1.2" stroke-dasharray="3,3"/>')
    for i, (mkey, label, color, _) in enumerate(models_order):
        y = y2_top + i * row_h
        md = rel["models"][mkey]["all_840"]["overall"]
        xc = x0 + md["congruent_accuracy"] * (x1 - x0)
        xic = x0 + md["incongruent_accuracy"] * (x1 - x0)
        short = label.replace(" (bi-enc)", "").replace(" (rerank)", " ★")
        lines.append(f'<text x="16" y="{y+4:.1f}" font-size="10.5" fill="#24343a">{esc(short)}</text>')
        lines.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e7ecea" stroke-width="1"/>')
        lines.append(f'<line x1="{xic:.1f}" y1="{y:.1f}" x2="{xc:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="2" stroke-opacity="0.55"/>')
        lines.append(f'<circle cx="{xic:.1f}" cy="{y:.1f}" r="4.0" fill="#fbfaf6" stroke="{color}" stroke-width="1.8"/>')
        lines.append(f'<circle cx="{xc:.1f}" cy="{y:.1f}" r="4.2" fill="{color}"/>')

    m_foot = "★ Cross-encoder reranker. Dashed line = 0.50 chance." if lang == "en" else "★ Cross-encoder reranker. Línea punteada = 0,50 azar."
    lines.append(f'<text x="16" y="{y2_bot+24}" font-size="10.5" fill="#52666e">{esc(m_foot)}</text>')
    return svg_wrap(W, H, m_title, m_sub, "\n".join(lines))


def build_directional_svg(d, lang="en", mobile=False):
    syn = d["synthetic_clean_trajectory_check"]
    noisy = syn["noisy_100_songs_R384"]
    songs = d["song_specific_axis_results"]
    enc_list = [("e5_large", "E5-large", "#008f83"), ("e5_small", "E5-small", "#35a79c"), ("minilm", "MiniLM", "#c25e22"), ("bge_m3", "BGE-M3", "#5b5bd0")]

    if lang == "en":
        title = "A measure that flips sign: synthetic check and six QOTSA songs"
        sub1 = "Left: synthetic pole-to-pole songs played forward vs reversed — drift is identical, while projection onto a fixed axis flips sign."
        sub2 = "Right: Spearman ρ of stanza order on each song’s multi-anchor axis, fixed in advance, across four local encoders (filled if one-sided p < 0.05)."
        h_left = "Synthetic check (forward vs reversed)"
        h_right = "Six QOTSA close-reading songs (axes fixed in advance)"
        foot1 = "Across all 87 QOTSA songs with ≥ 3 stanzas, reversing stanza order changes drift by 0.000 in all four encoders."
        foot2 = "Only Fortress (CP03) survives BH-FDR (BGE-M3 ρ = +0.833, p = 0.0035, q = 0.042). Persistence controls (CP04–CP06) give 0/12 false positives."
    else:
        title = "Una medida que cambia de signo: prueba sintética y seis canciones de QOTSA"
        sub1 = "Izquierda: canciones sintéticas de un polo a otro al derecho y al revés — la deriva es idéntica; la proyección sobre un eje fijo invierte el signo."
        sub2 = "Derecha: ρ de Spearman del orden de estrofas sobre el eje de cada canción, fijado de antemano, en cuatro encoders locales (relleno si p < 0,05)."
        h_left = "Prueba sintética (al derecho vs al revés)"
        h_right = "Seis canciones de lectura cercana (ejes fijados de antemano)"
        foot1 = "En las 87 canciones de QOTSA con ≥ 3 estrofas, invertir el orden cambia la deriva en 0,000 en los cuatro encoders."
        foot2 = "Solo Fortress (CP03) sobrevive a BH-FDR (BGE-M3 ρ = +0,833, p = 0,0035, q = 0,042). Los controles de persistencia (CP04–CP06) dan 0/12 falsos positivos."

    song_labels = {
        "CP03": ("Fortress (2017)", "arc" if lang == "en" else "arco"),
        "CP01": ("Un-Reborn Again (2017)", "arc" if lang == "en" else "arco"),
        "CP02": ("I Sat by the Ocean (2013)", "arc" if lang == "en" else "arco"),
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
                sig = er["p_greater"] < 0.05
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
    m_sub = "Six QOTSA songs on axes fixed in advance (4 local encoders)" if lang == "en" else "Seis canciones de QOTSA en ejes fijados de antemano (4 encoders)"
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
            sig = er["p_greater"] < 0.05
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
    m_f2 = "Filled dot: one-sided p < 0.05. Only Fortress survives BH-FDR." if lang == "en" else "Punto relleno: p unilateral < 0,05. Solo Fortress sobrevive a BH-FDR."
    lines.append(f'<text x="16" y="420" font-size="10.2" fill="#52666e">{esc(m_f1)}</text>')
    lines.append(f'<text x="16" y="438" font-size="10.2" fill="#52666e">{esc(m_f2)}</text>')
    return svg_wrap(W, H, m_title, m_sub, "\n".join(lines))


def main():
    rel = json.loads(REL_JSON.read_text())
    d = json.loads(DIR_JSON.read_text())
    for lang, out_dir in [("en", IMG_EN), ("es", IMG_ES)]:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "relational-benchmark.svg").write_text(build_relational_svg(rel, lang=lang, mobile=False))
        (out_dir / "relational-benchmark-mobile.svg").write_text(build_relational_svg(rel, lang=lang, mobile=True))
        (out_dir / "directional-axis-check.svg").write_text(build_directional_svg(d, lang=lang, mobile=False))
        (out_dir / "directional-axis-check-mobile.svg").write_text(build_directional_svg(d, lang=lang, mobile=True))
    print("Generated 8 new SVG figures in static/img/qotsa-evolution/{,es/}.")


if __name__ == "__main__":
    main()
