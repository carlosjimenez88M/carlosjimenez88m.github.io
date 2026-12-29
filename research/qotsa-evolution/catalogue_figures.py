#!/usr/bin/env python3
"""Publishable QOTSA catalogue figures from saved, validated numerical results.

No API calls and no lyric text exports. Analysis tables remain owned by their
respective analysis scripts. Figure captions identify the measured unit and the
limits of projections and model-produced labels. Full/unique/source views are
never silently pooled as independent songs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import html
import json
import math
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import PercentFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE / "empirical_figures"
QA = Path("/private/tmp/qotsa-empirical-qa")
PAPER, INK, MUTED, TEAL, RUST = "#fbfaf6", "#24343a", "#5c6e73", "#157d79", "#b46038"
COLORS = [TEAL, RUST, "#795da2", "#407ca3", "#8b7851", "#668860", "#b56178"]
THEMES = {
    "attachment_desire": "Vínculo / deseo", "loss_separation": "Pérdida / separación",
    "agency_control": "Agencia / control", "escape_intoxication": "Escape / intoxicación",
    "identity_performance": "Identidad / actuación", "mortality_time": "Finitud / tiempo",
    "social_alienation": "Alienación social", "material_exchange": "Intercambio material",
    "other_unclear": "Otro / indeterminado",
}
ARCS = {
    "reaffirmation": "Reafirmación", "qualification": "Matiz / límite",
    "refusal_or_countervoice": "Rechazo / contrapunto", "revaluation": "Revaloración",
    "reported_transition": "Transición relatada", "juxtaposition": "Yuxtaposición",
    "indeterminate": "Indeterminado",
}
FLAGS = {"knowledge_limits": "Límite de saber", "other_perspective": "Otra perspectiva", "consequences": "Consecuencias", "speech_act_change": "Cambio discursivo"}
PROVIDERS = {"openai": "OpenAI · GPT-5.4 mini", "anthropic": "Anthropic · Haiku 4.5"}
CAPTIONS = []

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"], "svg.fonttype": "none", "figure.facecolor": PAPER, "axes.facecolor": PAPER, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False})


def read(name):
    return json.loads((RESULTS / name).read_text())


def wrap(value, width=36):
    return "\n".join(textwrap.wrap(str(value), width, break_long_words=False))


def title(fig, heading, subtitle):
    fig.text(.055, .955, heading, fontsize=22, fontweight="bold", va="top")
    fig.text(.055, .91, subtitle, fontsize=11, color=MUTED, va="top")


def save(fig, filename, heading, caption):
    OUT.mkdir(parents=True, exist_ok=True); QA.mkdir(parents=True, exist_ok=True)
    fig.text(.055, .12, wrap(caption, 150), fontsize=9.4, color=MUTED, va="top", linespacing=1.65)
    fig.savefig(OUT / f"{filename}.svg", facecolor=PAPER)
    fig.savefig(QA / f"{filename}.png", facecolor=PAPER, dpi=140)
    plt.close(fig)
    CAPTIONS.append({"file": filename + ".svg", "title": heading, "caption_es": caption})


def finite_tree(obj):
    if isinstance(obj, float):
        assert math.isfinite(obj), "Nonfinite numerical export"
    elif isinstance(obj, dict):
        for value in obj.values(): finite_tree(value)
    elif isinstance(obj, list):
        for value in obj: finite_tree(value)


def model_label(m, detailed=False):
    name = m.get("id", m.get("key", ""))
    if "text-embedding-3-small" in name: name = "OpenAI small"
    elif "text-embedding-3-large" in name: name = "OpenAI large"
    elif "e5" in name.lower(): name = "E5 multilingual"
    elif "english_stopwords" in name: name = "TF–IDF + LSA · sin stopwords"
    elif "tfidf" in name: name = "TF–IDF + LSA"
    elif "gemini" in name: name = "Gemini embeddings"
    else: name = name.rsplit("/", 1)[-1]
    if detailed or "dimensions" in m: name += f" · {m.get('dimensions', '?')} d"
    if m.get("view") not in (None, "full"): name += " · " + {"unique_lines": "sin líneas repetidas", "alternative_source": "fuente alternativa", "source_alternative": "fuente alternativa"}.get(m["view"], m["view"])
    return name


def primary_models(geometry):
    models = geometry["models"]
    chosen = []
    for stem in ("text-embedding-3-small", "text-embedding-3-large"):
        cand = [m for m in models if m["id"] == stem and m["view"] == "full"]
        if cand: chosen.append(min(cand, key=lambda m: abs(m["dimensions"] - 1024)))
    others = [m for m in models if "e5" in m["id"].lower() and m["view"] == "full"]
    if others: chosen.append(others[0])
    else:
        cand = [m for m in models if m["id"] == "tfidf_lsa_no_stopwords"]
        if cand: chosen.append(cand[0])
    assert len(chosen) >= 2
    return chosen


def heat(ax, values, xlabels, ylabels, *, percent=False, cmap="YlGnBu", vmin=0, vmax=1, counts=None, rotate=45, fontsize=9):
    values = np.asarray(values, dtype=float)
    im = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(xlabels)), labels=xlabels, rotation=rotate, ha="right" if rotate else "center", fontsize=fontsize)
    ax.set_yticks(range(len(ylabels)), labels=ylabels, fontsize=fontsize)
    ax.tick_params(length=0, pad=7)
    if values.size <= 150:
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                value = values[i, j]
                label = "—" if not np.isfinite(value) else (f"{value:.0%}" if percent else f"{value:.3f}" if vmax < .03 else f"{value:.2f}")
                if counts is not None: label = str(counts[i][j])
                ax.text(j, i, label, ha="center", va="center", fontsize=fontsize - .5, color="white" if np.isfinite(value) and value > vmin + .6 * (vmax - vmin) else INK)
    return im


def atlas(geometry, songs):
    models = primary_models(geometry)
    fig, axes = plt.subplots(1, len(models), figsize=(17, 7))
    fig.subplots_adjust(left=.055, right=.935, top=.77, bottom=.20, wspace=.23)
    years = np.asarray([songs[sid]["year"] for sid in geometry["song_ids"]])
    for ax, m in zip(np.atleast_1d(axes), models):
        z = np.asarray(m["umap"]["coords"])
        im = ax.scatter(z[:, 0], z[:, 1], c=years, cmap="viridis", norm=Normalize(1998, 2023), s=35, edgecolors=PAPER, linewidth=.45, alpha=.9)
        t = m["umap"].get("trustworthiness_cosine_k5")
        overlap = m["umap"].get("knn10_original_projection_overlap")
        ax.set_title(model_label(m) + f"\nT(5) = {t:.3f} · vecinos k10 retenidos: {overlap:.0%}", fontsize=11, loc="left", pad=14)
        ax.set_xlabel("UMAP 1 · sin unidad semántica"); ax.set_ylabel("UMAP 2")
        ax.set_xticks([]); ax.set_yticks([])
    cax = fig.add_axes([.95, .26, .012, .40]); cb = fig.colorbar(im, cax=cax); cb.set_ticks([1998, 2005, 2013, 2017, 2023]); cb.set_label("Publicación")
    title(fig, "Los años se mezclan en el mapa", "88 canciones, un punto por letra · ajuste global por representación; el año solo aporta el color")
    save(fig, "catalogue-umap", "Atlas semántico por fecha", "UMAP es una proyección exploratoria, no una escala de maduración. T(5) mide conservación local; la coincidencia k10 compara vecinos proyectados y originales. Un mapa vistoso puede perder vecindades. Paneles ajustados por separado: ni sus ejes ni sus distancias entre islas son comparables entre encoders.")


def pca_and_distances(geometry):
    models = primary_models(geometry)
    fig = plt.figure(figsize=(17, 12)); gs = fig.add_gridspec(2, 3, left=.07, right=.94, top=.84, bottom=.19, hspace=.55, wspace=.36, height_ratios=[.8, 1.2])
    top = fig.add_subplot(gs[0, :2])
    full = [m for m in geometry["models"] if m["view"] == "full"]
    for i, m in enumerate(full):
        vals = np.cumsum(m["pca"]["explained_variance_ratio"])
        top.plot(range(1, len(vals) + 1), vals, label=model_label(m), color=COLORS[i % len(COLORS)], linewidth=1.7)
    top.axvline(3, color=MUTED, linestyle=":", linewidth=1); top.yaxis.set_major_formatter(PercentFormatter(1)); top.set_xlabel("Número de componentes globales"); top.set_ylabel("Varianza explicada acumulada"); top.legend(fontsize=8.5, ncol=2, frameon=False, loc="lower right"); top.grid(axis="y", alpha=.15)
    note = fig.add_subplot(gs[0, 2]); note.axis("off")
    note.text(0, 1, "Lo que cabe en tres ejes", fontsize=14, fontweight="bold", va="top")
    for i, m in enumerate(models): note.text(0, .77 - i * .23, model_label(m) + "\n" + f"PCA 1–3: {m['pca']['first3_explained_variance']:.1%}", fontsize=11, va="top", color=COLORS[i])
    labels = [str(a["year"]) for a in geometry["albums"]]
    for j, m in enumerate(models):
        ax = fig.add_subplot(gs[1, j]); matrix = np.asarray(m["albums"]["cosine_distance_matrix"])
        vmax = max(.01, np.quantile(matrix, .95)); im = heat(ax, matrix, labels, labels, vmax=vmax, fontsize=9)
        ax.set_title(model_label(m), fontsize=11, loc="left", pad=15)
        fig.colorbar(im, ax=ax, shrink=.8, fraction=.045, pad=.035)
        ax.set_xlabel("Álbum · fecha de publicación");
    title(fig, "La geometría completa dice más que tres componentes", "Arriba: todas las configuraciones de texto completo · abajo: distancia coseno entre centroides unitarios de álbumes")
    save(fig, "catalogue-pca-distances", "Varianza y distancia entre álbumes", "Cada canción tiene peso uno; los centroides de álbum se calculan en el espacio original y luego se normalizan. La diagonal de las matrices es cero y cada panel tiene escala propia. La fracción de varianza retenida por PCA 3D es limitada: una trayectoria en esos tres ejes ilustra una parte pequeña del repertorio, no una prueba de progreso.")


def dispersion(geometry):
    models = primary_models(geometry); years = [a["year"] for a in geometry["albums"]]
    fig, axes = plt.subplots(2, len(models), figsize=(17, 10.5)); fig.subplots_adjust(left=.08, right=.95, top=.81, bottom=.20, hspace=.44, wspace=.35)
    for j, m in enumerate(models):
        st = m["albums"]["statistics"]
        radius = np.asarray([s["mean_cosine_to_centroid"] for s in st]); interval = np.asarray([s["composition_bootstrap_mean_radius_p025_p975"] for s in st])
        axes[0, j].plot(years, radius, "o-", color=COLORS[j], linewidth=1.5)
        axes[0, j].vlines(years, interval[:, 0], interval[:, 1], color=COLORS[j], alpha=.55, linewidth=3)
        axes[0, j].set_title(model_label(m), loc="left", fontsize=11); axes[0, j].set_ylabel("Distancia coseno media al centro")
        trace = [s["original_space_covariance_trace_sample"] for s in st]
        axes[1, j].plot(years, trace, "o-", color=COLORS[j], linewidth=1.5); axes[1, j].set_ylabel("Traza de covarianza muestral")
        for ax in axes[:, j]:
            ax.set_xticks(years, labels=[str(y) for y in years], rotation=45, ha="right"); ax.grid(axis="y", alpha=.18); ax.tick_params(length=0); ax.set_xlabel("Publicación · álbumes observados")
    title(fig, "Desplazarse y dispersarse son preguntas distintas", "Vectores unitarios en el espacio original, antes de PCA o UMAP · cada encoder conserva su propia escala vertical")
    save(fig, "catalogue-dispersion", "Dispersión semántica y varianza por álbum", "Arriba, distancia media al centroide unitario; barras: percentiles 2,5–97,5 de 500 remuestreos, sensibilidad a la composición del álbum. Abajo, suma de varianzas de todas las dimensiones (traza muestral). Las magnitudes de encoders distintos no están calibradas; las líneas unen lanzamientos reales. El control posterior de longitud atenúa la asociación temporal: no atribuir el patrón solo a madurez o concentración temática.")


def topic_heatmaps(topics, geometry):
    chosen_keys = {m["key"] for m in primary_models(geometry)}
    models = [m for m in topics["models"] if m["key"] in chosen_keys]
    fig, axes = plt.subplots(1, len(models), figsize=(17, 9)); fig.subplots_adjust(left=.075, right=.96, top=.78, bottom=.37, wspace=.35)
    labels = [f"{a['year']}" for a in topics["albums"]]
    for ax, m in zip(np.atleast_1d(axes), models):
        ts = sorted(m["primary"]["topics"], key=lambda t: t["topic"])
        matrix = [[next(v["proportion"] for v in t["by_album"] if v["album_id"] == a["album_id"]) for t in ts] for a in topics["albums"]]
        names = ["−1\nNo asignado" if t["topic"] == -1 else f"T{t['topic']}\n" + " / ".join(t["words"][:2]) for t in ts]
        counts = [[str(next(v["count"] for v in t["by_album"] if v["album_id"] == a["album_id"])) for t in ts] for a in topics["albums"]]
        denominator_labels = [f"{a['year']} · n={next(v['denominator'] for v in ts[0]['by_album'] if v['album_id'] == a['album_id'])}" for a in topics["albums"]]
        im = heat(ax, matrix, names, denominator_labels, counts=counts, fontsize=8.5, rotate=60)
        p = m["primary"]; key = next(x for x in geometry["models"] if x["key"] == m["key"])
        ax.set_title(model_label(key) + f"\n{p['n_topics_excluding_outliers']} grupos · {p['outlier_n']}/88 no asignadas\nsilueta original: {p['silhouette_original_cosine_nonoutliers']:.3f}", fontsize=10.5, loc="left", pad=14)
        ax.set_ylabel("Álbum / publicación"); ax.set_xlabel("Grupo y dos términos c-TF-IDF")
    title(fig, "BERTopic descubre agrupaciones frágiles, no etapas de madurez", "Color: proporción de canciones del álbum · número: canciones · un documento por letra completa")
    save(fig, "catalogue-bertopic", "Tópicos por álbum con cobertura explícita", "BERTopic se ajusta globalmente sin títulos, años ni biografía. El grupo −1 conserva canciones no asignadas; no significa ambivalencia. Los IDs son locales a cada encoder: T0 de small no equivale a T0 de large. Palabras como vocalizaciones pueden distinguir registro y repetición más que asunto. Las siluetas originales cercanas a cero exigen leer ejemplos antes de asignar nombres interpretativos.")


def valid_refs(refs, exposed):
    return isinstance(refs, list) and bool(refs) and all(isinstance(x, str) and x in exposed for x in refs)


def reading_tables(raw, songs, albums):
    """Field-level address validation; semantic support is a separate audit."""
    parsed = {}
    for row in raw["rows"]:
        p = row.get("parsed"); sid = row["song_id"]; provider = row["provider"]
        if not isinstance(p, dict): continue
        exposed = set(row.get("exposure_ids", []))
        themes = set(row["theme_labels"]) if "theme_labels" in row else {x["label"] for x in p.get("themes", []) if isinstance(x, dict) and x.get("label") in THEMES and valid_refs(x.get("evidence"), exposed)}
        arcs = p.get("arc_labels", [])
        arcs_valid = isinstance(arcs, list) and bool(arcs) and all(x in ARCS for x in arcs) and valid_refs(p.get("arc_evidence"), exposed)
        flags = dict(row.get("flags_valid", {}))
        for key in FLAGS:
            field = p.get(key)
            if isinstance(field, dict) and isinstance(field.get("present"), bool):
                if field["present"] and valid_refs(field.get("evidence"), exposed): flags[key] = True
                elif not field["present"] and field.get("evidence") == []: flags[key] = False
        arc_values = set(row["arc_labels_valid"]) if "arc_labels_valid" in row else (set(arcs) if arcs_valid else None)
        parsed[(sid, provider)] = {"themes": themes, "arcs": arc_values, "flags": flags, "summary": p.get("summary", ""), "stages": p.get("stages", []), "external_outcome": p.get("external_outcome"), "counterreading": p.get("counterreading", "")}
    data = {}
    for provider in PROVIDERS:
        data[provider] = []
        for a in albums:
            ids = [sid for sid, s in songs.items() if s["album_id"] == a["album_id"]]
            rows = [parsed.get((sid, provider)) for sid in ids]
            theme_n = sum(r is not None for r in rows)
            arcs_n = sum(r is not None and r["arcs"] is not None for r in rows)
            themes = {k: sum(r is not None and k in r["themes"] for r in rows) for k in THEMES}
            arcs = {k: sum(r is not None and r["arcs"] is not None and k in r["arcs"] for r in rows) for k in ARCS}
            flags = {k: {"n": sum(r is not None and k in r["flags"] for r in rows), "positive": sum(r is not None and r["flags"].get(k) is True for r in rows)} for k in FLAGS}
            data[provider].append({"album_id": a["album_id"], "year": a["year"], "n": len(ids), "theme_n": theme_n, "arcs_n": arcs_n, "themes": themes, "arcs": arcs, "flags": flags})
    authoritative = RESULTS / "readings-analysis.json"
    if authoritative.exists():
        analysis = json.loads(authoritative.read_text())
        data = {provider: [] for provider in PROVIDERS}
        for a in analysis["albums"]:
            for provider in PROVIDERS:
                p = a["providers"][provider]
                data[provider].append({"album_id": a["album_id"], "year": a["year"], "n": a["n_songs"], "theme_n": p["n"], "arcs_n": p["n"], "themes": {k: p["themes"][k]["count"] for k in THEMES}, "theme_denominators": {k: p["themes"][k]["n"] for k in THEMES}, "arcs": {k: p["arcs"][k]["count"] for k in ARCS}, "arc_denominators": {k: p["arcs"][k]["n"] for k in ARCS}, "flags": {k: {"n": p["flags"][k]["n"], "positive": p["flags"][k]["count"]} for k in FLAGS}})
    return data, parsed


def reader_figures(data, albums):
    fig, axes = plt.subplots(1, 2, figsize=(17, 10)); fig.subplots_adjust(left=.07, right=.94, top=.80, bottom=.31, wspace=.18)
    for ax, provider in zip(axes, PROVIDERS):
        rows = data[provider]; matrix = [[r["themes"][k] / r.get("theme_denominators", {}).get(k, r["theme_n"]) if r.get("theme_denominators", {}).get(k, r["theme_n"]) else np.nan for k in THEMES] for r in rows]
        labels = [f"{r['year']} · n={r['theme_n']}" for r in rows]
        heat(ax, matrix, list(THEMES.values()), labels, percent=True, fontsize=9, rotate=55)
        ax.set_title(PROVIDERS[provider], loc="left", fontsize=13, pad=15); ax.set_ylabel("Álbum · respuestas parseables"); ax.set_xlabel("Categorías fijadas en la rúbrica")
    title(fig, "Un mismo catálogo, dos formas de destacar sus asuntos", "Etiquetas propuestas por lectores con evidencia direccionable; no son tópicos descubiertos por BERTopic")
    save(fig, "catalogue-reader-themes", "Temas interpretados por proveedor", "Porcentaje de canciones con cada tema entre respuestas parseables de cada álbum y lector. Una canción puede tener varios temas: cada fila no suma 100 %. Se cuentan etiquetas permitidas con al menos una referencia expuesta; dirección válida no prueba apoyo semántico. No seleccionar un tema no demuestra su ausencia. El contraste entre proveedores se conserva, sin convertir el consenso en verdad.")

    fig = plt.figure(figsize=(17, 12)); gs = fig.add_gridspec(2, 2, left=.075, right=.94, top=.81, bottom=.23, wspace=.27, hspace=.43, width_ratios=[1.4, 1])
    for i, provider in enumerate(PROVIDERS):
        rows = data[provider]
        ax = fig.add_subplot(gs[i, 0]); matrix = [[r["arcs"][k] / r.get("arc_denominators", {}).get(k, r["arcs_n"]) if r.get("arc_denominators", {}).get(k, r["arcs_n"]) else np.nan for k in ARCS] for r in rows]
        heat(ax, matrix, list(ARCS.values()), [f"{r['year']} · n={r['arcs_n']}" for r in rows], percent=True, fontsize=8.5, rotate=35)
        ax.set_title(PROVIDERS[provider] + " · mecanismos del desarrollo", loc="left", fontsize=11, pad=10)
        ax = fig.add_subplot(gs[i, 1]); matrix = [[r["flags"][k]["positive"] / r["flags"][k]["n"] if r["flags"][k]["n"] else np.nan for k in FLAGS] for r in rows]
        counts = [[f"{r['flags'][k]['positive']}/{r['flags'][k]['n']}" for k in FLAGS] for r in rows]
        heat(ax, matrix, list(FLAGS.values()), [str(r["year"]) for r in rows], counts=counts, fontsize=8.5, rotate=35)
        ax.set_title("Rasgos discursivos · positivos / campos válidos", loc="left", fontsize=11, pad=10)
    title(fig, "Una oferta puede cambiar el discurso sin consumar un rescate", "Arcos multietiqueta y rasgos discursivos se contabilizan por separado; no se suman en una puntuación de madurez")
    q1 = sum(r["arcs"]["qualification"] for r in data["openai"]); q2 = sum(r["arcs"]["qualification"] for r in data["anthropic"])
    save(fig, "catalogue-arcs-discourse", "Arcos y rasgos discursivos", f"Izquierda: proporción por mecanismo entre campos de arco válidos. Derecha: positivos / booleanos válidos en cada rasgo. OpenAI etiqueta matiz o límite en {q1} canciones; Anthropic en {q2}: el sesgo entre lectores es parte del resultado. Se verifica vocabulario y referencias, no verdad literaria. Deseos, promesas, condiciones y cambios realizados son distintos; una persona mencionada no acredita una contravoz.")


def chronograms(notes):
    wanted = ["C02", "C04", "C06", "C07", "C09", "C10"]
    cases = [next(c for c in notes["cases"] if c["case_id"] == key) for key in wanted]
    fig, axes = plt.subplots(3, 2, figsize=(17, 15)); fig.subplots_adjust(left=.055, right=.95, top=.865, bottom=.14, hspace=.50, wspace=.18)
    for ax, case in zip(axes.flat, cases):
        ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.text(0, 1.02, f"{case['year']} · {case['title']}", fontsize=13, fontweight="bold", va="bottom")
        phases = case["phases"]
        xs = np.linspace(.02, .71, len(phases))
        for j, (x, phase) in enumerate(zip(xs, phases)):
            w = .265
            box = FancyBboxPatch((x, .48), w, .43, boxstyle="round,pad=.012,rounding_size=.02", facecolor="#eaf0ed", edgecolor=COLORS[j % len(COLORS)], linewidth=1.2)
            ax.add_patch(box); ax.text(x + .015, .84, wrap(phase["label_es"], 22), fontsize=10.7, va="top", linespacing=1.6)
            ids = phase.get("evidence", [])
            ref = ", ".join(i.rsplit("L", 1)[-1] for i in ids)
            ax.text(x + .015, .53, "L" + ref, fontsize=8.5, color=MUTED)
            if j < len(phases) - 1: ax.plot([x + w + .015, xs[j + 1] - .015], [.70, .70], color=MUTED, linestyle=":", linewidth=1.5)
        ax.text(0, .34, wrap(case["claim_es"], 86), fontsize=10.2, va="top", linespacing=1.6)
    title(fig, "Lo que cambia es la relación entre una imagen y una postura", "Seis lecturas de casos: estados, alcance, valoración y actos del habla; no se fuerzan tres acontecimientos")
    save(fig, "catalogue-case-arcs", "Cronogramas de seis canciones", "Los recuadros son paráfrasis originales y las referencias L remiten a líneas del corpus privado de cada canción. Las conexiones punteadas conservan orden de exposición, sin afirmar causalidad. La selección es intencional, no una muestra para estimar prevalencia. Una promesa o aceptación verbal puede ocurrir en el texto aunque el desenlace externo permanezca abierto.")


def pair_lookup(geometry, a, b):
    if a == b: return {"rsa_spearman": 1., "linear_cka_biased": 1., "knn_overlap": {"5": {"mean": 1.}, "10": {"mean": 1.}}}
    return next(p for p in geometry["cross_model_pairs"] if {p["model_a"], p["model_b"]} == {a, b})


def agreement_and_stability(geometry, stability):
    main = primary_models(geometry); names = [f"{m['short'] if 'e5' not in m['id'].lower() else 'E5'} ({m['dimensions']})" for m in main]
    fig = plt.figure(figsize=(17, 12)); gs = fig.add_gridspec(2, 3, left=.08, right=.96, top=.82, bottom=.21, hspace=.62, wspace=.38)
    for j, (field, heading) in enumerate([("rsa_spearman", "RSA · Spearman de disimilitudes"), ("linear_cka_biased", "CKA lineal · estimador sesgado"), ("neighbors", "Vecinos top 5 · coincidencia media")]):
        vals = [[pair_lookup(geometry, a["key"], b["key"])["knn_overlap"]["5"]["mean"] if field == "neighbors" else pair_lookup(geometry, a["key"], b["key"])[field] for b in main] for a in main]
        ax = fig.add_subplot(gs[0, j]); heat(ax, vals, names, names, fontsize=8.7, rotate=35); ax.set_title(heading, loc="left", fontsize=11, pad=12)
    for j, model in enumerate(main):
        found = next((m for m in stability["models"] if m["key"] == model["key"]), None)
        ax = fig.add_subplot(gs[1, j])
        if not found: ax.text(.1, .5, "Sin grilla de tópicos para esta configuración"); ax.axis("off"); continue
        seeds = sorted({v["seed"] for v in found["grid"]}); sizes = sorted({v["min_cluster_size"] for v in found["grid"]})
        vals = [[next(v["n_topics_excluding_outliers"] for v in found["grid"] if v["seed"] == seed and v["min_cluster_size"] == size) for size in sizes] for seed in seeds]
        heat(ax, vals, [str(s) for s in sizes], [str(s) for s in seeds], vmax=max(1, np.max(vals)), counts=[[str(x) for x in row] for row in vals], rotate=0, fontsize=10)
        ax.set_title(model_label(model) + "\nN.º de tópicos según parámetros", loc="left", fontsize=11, pad=12); ax.set_xlabel("Tamaño mínimo de grupo"); ax.set_ylabel("Semilla UMAP")
    title(fig, "Coincidir globalmente no implica compartir los mismos vecinos", "Arriba: geometrías originales, 88 canciones · abajo: sensibilidad de los grupos de BERTopic a una grilla fijada")
    save(fig, "catalogue-encoder-agreement", "Acuerdo geométrico y estabilidad de tópicos", "RSA compara el triángulo de las matrices de disimilitud; CKA compara matrices centradas y aquí usa un estimador sesgado; top 5 mide intersección de cinco vecinos por canción. Son acuerdos de estructura, no exactitud literaria. Los pares no son observaciones independientes. La grilla inferior demuestra que el número de tópicos cambia: no elegir una partición porque produzca la historia editorial deseada.")


def robustness(geometry, songs):
    full = [m for m in geometry["models"] if m["view"] == "full" and "text-embedding-3" in m["id"]]
    pairs = []; source_pairs = []
    for m in full:
        other = next((o for o in geometry["models"] if o["id"] == m["id"] and o["view"] == "unique_lines" and o["dimensions"] == m["dimensions"]), None)
        if other: pairs.append((m, pair_lookup(geometry, m["key"], other["key"])))
        alt = next((o for o in geometry["models"] if o["id"] == m["id"] and o["view"] in ("source_alternative", "alternative_source") and o["dimensions"] == m["dimensions"]), None)
        if alt: source_pairs.append((m, pair_lookup(geometry, m["key"], alt["key"])))
    source = json.loads((HERE / "source-review.json").read_text())
    fig, axes_grid = plt.subplots(2, 2, figsize=(17, 13)); axes = axes_grid.ravel(); fig.subplots_adjust(left=.14, right=.95, top=.81, bottom=.25, wspace=.40, hspace=.53)
    for col, these, heading in [(0, pairs, "Retirar líneas repetidas"), (1, source_pairs, "Cambiar de transcripción")]:
        ax = axes[col]; y = np.arange(len(these))
        for offset, field, color, label in [(-.13, "rsa_spearman", TEAL, "RSA"), (.13, "neighbors", RUST, "Coincidencia top 5")]:
            vals = [p["knn_overlap"]["5"]["mean"] if field == "neighbors" else p[field] for _, p in these]
            ax.scatter(vals, y + offset, color=color, label=label, s=55)
            for i, v in enumerate(vals): ax.text(v + .018, i + offset, f"{v:.2f}", fontsize=9, va="center", color=color)
        ax.set_yticks(y, [model_label(m) for m, _ in these], fontsize=9); ax.set_xlim(0, 1.1); ax.set_xlabel("Comparación con el texto principal"); ax.invert_yaxis(); ax.legend(frameon=False, loc="lower left", fontsize=8.5); ax.set_title(heading, loc="left", fontsize=12, pad=15); ax.grid(axis="x", alpha=.15)
    ax = axes[3]
    reviews = source["reviews"]
    xs = [r["principal_words_without_section_labels"] for r in reviews]; ys = [r["alternative_words_without_section_labels"] for r in reviews]
    ax.plot([0, max(xs + ys)], [0, max(xs + ys)], ":", color=MUTED, label="Igual número de palabras")
    palette = {"low": TEAL, "medium": "#b69536", "high_context": RUST, "high": RUST}
    for x, yv, r in zip(xs, ys, reviews):
        ax.scatter(x, yv, color=palette.get(r["claim_sensitivity"], "#795da2"), s=55, edgecolors=PAPER)
        if r["song_id"] in ("Q2007T05", "Q2002T05", "Q2002T13", "Q2000T05"): ax.annotate(r["song_id"], (x, yv), xytext=(4, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Palabras en fuente principal"); ax.set_ylabel("Palabras en fuente alternativa"); ax.set_title("Dos transcripciones pueden delimitar otro texto", loc="left", fontsize=12, pad=15)
    ax = axes[2]
    length_path = RESULTS / "length-sensitivity.json"
    if length_path.exists():
        from scipy.stats import spearmanr
        length = json.loads(length_path.read_text())
        for y, family in enumerate(("small", "large")):
            m = next(m for m in primary_models(geometry) if m["short"] == family)
            whole_rho = float(spearmanr([a["year"] for a in geometry["albums"]], [s["mean_pairwise_cosine_distance"] for s in m["albums"]["statistics"]]).statistic)
            ax.scatter(whole_rho, y - .30, s=65, marker="D", color=TEAL)
            ax.text(whole_rho + .025, y - .30, f"Completa: {whole_rho:.3f}", fontsize=9, va="center", color=TEAL)
            these = [r for r in length["results"] if r["short"] == family]
            for j, row in enumerate(these):
                yy = y - .08 + .20 * j; value = row["year_dispersion_spearman"]
                ax.scatter(value, yy, s=45, facecolors=PAPER, edgecolors=RUST)
                ax.text(value + .025, yy, f"Semilla {row['seed']}: {value:.3f}", fontsize=8.4, va="center", color=RUST)
        ax.set_yticks([0, 1], ["small · 1024 d", "large · 1024 d"]); ax.set_xlim(-1, .13); ax.set_ylim(1.5, -.55); ax.grid(axis="x", alpha=.17)
        ax.set_xlabel("Spearman: año vs. distancia media entre canciones\n8 álbumes · menos negativo = asociación más débil", fontsize=9.4)
        ax.set_title("Igualar 50 palabras debilita la asociación temporal", loc="left", fontsize=11.5, pad=15)
    else:
        ax.axis("off"); ax.text(.02, .7, "Control de longitud pendiente", fontsize=12)
    title(fig, "La geometría también depende de cuánto texto conservamos", "Sensibilidad de las mismas composiciones a repetición, transcripción y longitud; sin confundirlas con canciones nuevas")
    save(fig, "catalogue-source-repetition", "Sensibilidad a repetición, transcripción y longitud", "Arriba: mismo encoder/dimensión, cambian líneas repetidas o fuente (86 alternativas, dos principales conservadas). Abajo izquierda: diagnóstico posterior con ventanas contiguas de 50 palabras por canción, tres semillas; no iguala tokens ni conserva el arco completo. Abajo derecha: 12 casos seleccionados por >35 % más tokens; verde/ocre/naranja indican sensibilidad editorial baja/media/contextual. Dos alojamientos no equivalen a verificación independiente.")


def rag_figure():
    path = RESULTS / "rag-summary.json"
    if not path.exists(): return False
    summary = json.loads(path.read_text()); raw = read("rag.json"); rows = summary["policies"]
    assert len(raw["rows"]) == summary["answers"] == 84
    assert all([node["node"] for node in r["trace"]] == ["retrieve", "read", "validate"] for r in raw["rows"])
    labels = {"bm25": "BM25", "dense_small": "Denso · small", "dense_large": "Denso · large", "hybrid_rrf": "Híbrido · RRF", "ordered_all": "Texto en orden", "shuffled_same": "Mismo texto permutado", "ordered_with_context": "Texto + contexto externo"}
    fig = plt.figure(figsize=(17, 11)); graph = fig.add_axes([.055, .67, .89, .17]); graph.set_xlim(0, 1); graph.set_ylim(0, 1); graph.axis("off")
    nodes = [(0, "retrieve", "Recuperar", "Selecciona y expone evidencia\nLa política define qué texto llega"), (.35, "read", "Interpretar", "Dos lectores independientes\nSeparan postura y evento realizado"), (.70, "validate", "Validar direcciones", "Comprueba IDs de cita y exposición\nNo verifica por sí solo el apoyo")]
    for x, node_id, heading, detail in nodes:
        graph.add_patch(FancyBboxPatch((x, .15), .285, .72, boxstyle="round,pad=.01,rounding_size=.025", facecolor="#e8f1ed", edgecolor=TEAL, linewidth=1.3))
        graph.text(x + .018, .76, heading, fontsize=13, fontweight="bold", va="top")
        graph.text(x + .018, .54, detail, fontsize=9.6, color=MUTED, va="top", linespacing=1.8)
        graph.text(x + .018, .22, node_id, fontsize=8.8, color=TEAL)
    for x in (.285, .635): graph.add_patch(FancyArrowPatch((x + .013, .51), (x + .061, .51), arrowstyle="-|>", mutation_scale=14, color=MUTED, linewidth=1.3))
    ax = fig.add_axes([.215, .25, .32, .34]); ys = np.arange(len(rows)); values = [r["mean_anchor_exposure"] for r in rows]
    colors = [TEAL if i < 4 else RUST for i in ys]; ax.barh(ys, values, color=colors, alpha=.78, height=.62)
    for i, value in enumerate(values): ax.text(value + .025, i, f"{value:.1%}", fontsize=10, va="center", color=colors[i])
    ax.set_yticks(ys, [labels[r["policy"]] for r in rows], fontsize=10); ax.set_xlim(0, 1.18); ax.set_ylim(6.6, -.6); ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.tick_params(length=0); ax.grid(axis="x", alpha=.14); ax.set_xlabel("Fracción media de anclajes expuestos por tarea")
    table = fig.add_axes([.58, .25, .36, .34]); table.set_xlim(0, 1); table.set_ylim(6.6, -.6); table.axis("off")
    for x, heading in [(.07, "Todos los anclajes\ntareas"), (.42, "Direcciones válidas\nrespuestas"), (.81, "Caracteres de letra\nmedia")]: table.text(x, -1.0, heading, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=MUTED)
    for i, row in enumerate(rows):
        if i >= 4: table.axhspan(i - .42, i + .42, color="#f4e9df", alpha=.8)
        table.text(.07, i, f"{row['complete_anchor_tasks']}/{row['tasks']}", ha="center", va="center", fontsize=12)
        table.text(.42, i, f"{row['valid_address_answers']}/{row['answers']}", ha="center", va="center", fontsize=12)
        table.text(.81, i, f"{row['mean_lyric_chars']:.0f}", ha="center", va="center", fontsize=12, color=RUST if i >= 4 else INK)
    fig.text(.215, .18, "Los tres brazos de texto completo entregan más del doble de caracteres; su 100 % de exposición es por construcción.", fontsize=10, color=RUST)
    title(fig, "LangGraph permite saber qué leyó cada interpretación", "Workflow real ejecutado: 6 tareas × 7 políticas × 2 lectores = 84 respuestas · consultas de recuperación en inglés")
    save(fig, "catalogue-rag-workflow", "Workflow ejecutado y exposición de evidencia", "Anclajes seleccionados por revisión editorial, no etiquetas de exactitud. Mismos textos para ambos lectores en cada tarea/política: 12 respuestas no son 12 recuperaciones independientes. Los brazos de texto completo incluyen más material; ordenado y permutado sí conservan la misma evidencia. Citas con dirección válida no prueban apoyo semántico. El contexto externo permanece en su brazo propio.")
    return True


def explorer(geometry, topics, songs, data, parsed, notes):
    from plotly.offline import get_plotlyjs
    payload = {"song_ids": geometry["song_ids"], "songs": songs, "albums": geometry["albums"], "models": geometry["models"], "topics": topics["models"], "reader_tables": data, "themes": THEMES, "cases": notes["cases"], "readings": {sid: {p: {"summary": parsed[(sid, p)]["summary"], "themes": sorted(parsed[(sid, p)]["themes"]), "counterreading": parsed[(sid, p)]["counterreading"]} for p in PROVIDERS if (sid, p) in parsed} for sid in songs}}
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    html_text = r'''<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow"><title>QOTSA · atlas de letras</title><style>
:root{color-scheme:light;--paper:#fbfaf6;--ink:#24343a;--muted:#5c6e73;--teal:#157d79}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.7 system-ui,sans-serif}main{max-width:1400px;margin:40px auto;padding:0 26px}h1{font:700 42px/1.2 Georgia,serif;margin-bottom:12px}h2{font:700 29px/1.3 Georgia,serif;margin:44px 0 12px}p{max-width:1000px}a{color:var(--teal)}label{display:inline-flex;flex-direction:column;margin:6px 16px 10px 0;font-size:13px;font-weight:600;max-width:100%}select{width:100%;max-width:540px;padding:10px;font:15px system-ui;border:1px solid #bac7c4;background:white;border-radius:5px}.note{background:#eaf0ed;padding:16px;border-left:3px solid var(--teal);color:var(--muted);font-size:14px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:24px}.card{min-width:0;padding:20px;border:1px solid #d5ded9;border-radius:8px;background:#fff}#scatter{width:100%;height:650px}#themeplot{width:100%;height:520px}.small{font-size:13px;color:var(--muted)}button{padding:8px 12px;background:#fff;border:1px solid #b9c8c5;border-radius:5px;color:var(--teal);cursor:pointer}.phase{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.phase>div{padding:14px;border:1px dashed #9aada6;background:#eaf0ed}ul{padding-left:22px}li{margin:7px 0}.metrics{display:flex;gap:24px;flex-wrap:wrap}.metric{font-size:13px;color:var(--muted)}.metric b{font-size:25px;color:var(--teal);display:block}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid #e4e9e5;padding:9px;text-align:left}@media(max-width:850px){.grid{grid-template-columns:1fr}.phase{grid-template-columns:1fr}h1{font-size:34px}#scatter{height:520px}}
</style><main><h1>Queens of the Stone Age: lo que el mapa permite preguntar</h1><p>88 letras de ocho discos, publicadas entre 1998 y 2023. Selecciona una representación, una proyección y una canción. El mapa ayuda a encontrar relaciones; las proposiciones y sus voces deben leerse en su contexto.</p><div class="note">La fecha solo colorea o filtra puntos. Las dimensiones originales no son años ni etapas de madurez. PCA retiene una fracción pequeña de la varianza y UMAP altera vecindades. Las trayectorias no se interpolan para años sin disco.</div>
<label>Representación<select aria-label="Representación" id="encoder"></select></label><label>Vista<select aria-label="Vista" id="projection"><option value="pca">PCA en tres dimensiones</option><option value="umap">UMAP en dos dimensiones</option></select></label><label>Publicadas hasta<select aria-label="Publicadas hasta" id="year"><option value="all">Todo el corpus</option></select></label><label>Canción<select aria-label="Canción" id="song"></select></label><div id="metrics" class="metrics"></div><div id="scatter"></div>
<div class="grid"><section class="card"><h2 id="songTitle">Una canción y sus vecinos</h2><p id="songMeta" class="small"></p><table><thead><tr><th>Vecino original</th><th>Publicación</th><th>Coseno</th></tr></thead><tbody id="neighbors"></tbody></table><p class="small">Ranking en los vectores originales de esta configuración, sin medir distancias en la proyección.</p></section><section class="card"><h2>Dos lectores, dos recortes</h2><div id="readings"></div><p class="small">Etiquetas de una rúbrica predefinida, con referencias de fuente. No son descubrimientos de BERTopic ni votos que establezcan verdad.</p></section></div>
<h2>Cómo cambia la presencia de un asunto</h2><p>Haz clic en una celda para abrir las canciones con esa etiqueta. Los porcentajes tienen denominador de respuestas parseables por álbum y lector; una letra admite varios asuntos.</p><label>Lector<select aria-label="Lector" id="reader"><option value="openai">OpenAI · GPT-5.4 mini</option><option value="anthropic">Anthropic · Haiku 4.5</option></select></label><div id="themeplot"></div><div id="themeSongs" class="card">Selecciona una celda del mapa de temas.</div>
<h2>Del asunto a la postura: lecturas concretas</h2><label>Caso<select aria-label="Caso" id="case"></select></label><section id="caseview" class="card"></section><p class="small">Paráfrasis originales e IDs, sin letras completas. Casos elegidos para contrastar interpretaciones, no para estimar prevalencia. Cantante, autor y voz lírica son categorías distintas.</p>
</main><script>__PLOTLY__</script><script>const D=__DATA__;
const $=id=>document.getElementById(id);const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const fmt=(x,n=2)=>Number(x).toFixed(n);let selected=D.song_ids[0];const models=D.models;const label=m=>`${m.id} · ${m.dimensions}d · ${m.view}`;
models.forEach(m=>$('encoder').add(new Option(label(m),m.key)));const preferred=models.find(m=>m.id==='text-embedding-3-large'&&m.dimensions===1024&&m.view==='full');if(preferred)$('encoder').value=preferred.key;
D.albums.forEach(a=>$('year').add(new Option(a.year,a.year)));D.song_ids.forEach(id=>$('song').add(new Option(`${D.songs[id].year} · ${D.songs[id].title}`,id)));D.cases.forEach(c=>$('case').add(new Option(`${c.year} · ${c.title}`,c.case_id)));
function active(){return models.find(m=>m.key===$('encoder').value)}
function draw(){const m=active(),p=$('projection').value,limit=$('year').value;const mask=D.song_ids.map((id,i)=>({id,i})).filter(({id})=>limit==='all'||D.songs[id].year<=+limit),z=m[p].coords;const xyz=mask.map(({i})=>z[i]);const info=mask.map(({id})=>{let s=D.songs[id];return [id,s.title,s.year,D.albums.find(a=>a.album_id===s.album_id)?.album||s.album_id]});const marker={size:p==='pca'?5:10,color:mask.map(({id})=>D.songs[id].year),colorscale:'Viridis',cmin:1998,cmax:2023,colorbar:{title:{text:'Publicación'},tickvals:[1998,2005,2013,2017,2023]},line:{color:'#fbfaf6',width:.5},opacity:.85};const trace={type:p==='pca'?'scatter3d':'scatter',mode:'markers',x:xyz.map(q=>q[0]),y:xyz.map(q=>q[1]),customdata:info,marker,hovertemplate:'%{customdata[1]}<br>%{customdata[2]} · %{customdata[3]}<br>%{customdata[0]}<extra></extra>'};if(p==='pca')trace.z=xyz.map(q=>q[2]);const vr=m.pca.explained_variance_ratio;const layout={paper_bgcolor:'#fbfaf6',plot_bgcolor:'#fbfaf6',margin:{l:40,r:20,b:35,t:35},font:{family:'Arial,sans-serif',color:'#24343a'},scene:{xaxis:{title:{text:`PC1 · ${fmt(vr[0]*100,1)}%`}},yaxis:{title:{text:`PC2 · ${fmt(vr[1]*100,1)}%`}},zaxis:{title:{text:`PC3 · ${fmt(vr[2]*100,1)}%`}},bgcolor:'#fbfaf6'},xaxis:{title:{text:'UMAP 1 · unidad arbitraria'},showticklabels:false},yaxis:{title:{text:'UMAP 2'},showticklabels:false},uirevision:m.key+p};Plotly.react('scatter',[trace],layout,{responsive:true,displaylogo:false});const score=p==='pca'?`<b>${fmt(m.pca.first3_explained_variance*100,1)}%</b>varianza retenida por PC1–3`:`<b>${fmt(m.umap.trustworthiness_cosine_k5,3)}</b>trustworthiness k5`;const overlap=p==='umap'?`<div class="metric"><b>${fmt(m.umap.knn10_original_projection_overlap*100,1)}%</b>coincidencia de vecinos k10</div>`:'';$('metrics').innerHTML=`<div class="metric"><b>${mask.length}</b>canciones visibles</div><div class="metric">${score}</div>${overlap}`;showSong();}
function showSong(){const m=active(),i=D.song_ids.indexOf(selected),s=D.songs[selected];$('song').value=selected;$('songTitle').textContent=s.title;$('songMeta').innerHTML=`${s.year} · ${esc(selected)} · ${s.word_count} palabras · repetición de líneas: ${fmt(s.repetition_ratio*100,0)}% · <a href="${esc(s.source_url)}" target="_blank" rel="noreferrer">fuente del corpus</a>`;const sim=m.song_similarity_matrix[i];const near=D.song_ids.map((id,j)=>({id,j,v:sim[j]})).filter(x=>x.id!==selected).sort((a,b)=>b.v-a.v).slice(0,8);$('neighbors').innerHTML=near.map(o=>`<tr><td><button data-song="${o.id}">${esc(D.songs[o.id].title)}</button></td><td>${D.songs[o.id].year}</td><td>${fmt(o.v,3)}</td></tr>`).join('');$('neighbors').querySelectorAll('button').forEach(b=>b.onclick=()=>{selected=b.dataset.song;showSong()});$('readings').innerHTML=Object.entries(D.readings[selected]||{}).map(([p,r])=>`<h3>${p==='openai'?'OpenAI':'Anthropic'}</h3><p>${esc(r.summary)}</p><p class="small">${r.themes.map(t=>esc(D.themes[t])).join(' · ')}</p><p><em>Contralectura:</em> ${esc(r.counterreading)}</p>`).join('');}
function themes(){const p=$('reader').value,rows=D.reader_tables[p],keys=Object.keys(D.themes),z=rows.map(r=>keys.map(k=>r.themes[k]/r.theme_n));Plotly.react('themeplot',[{type:'heatmap',x:keys.map(k=>D.themes[k]),y:rows.map(r=>String(r.year)),z,zmin:0,zmax:1,colorscale:[[0,'#ffffd9'],[.3,'#c7e9b4'],[.6,'#41b6c4'],[1,'#081d58']],hovertemplate:'%{y}<br>%{x}: %{z:.0%}<extra></extra>',colorbar:{tickformat:'.0%'}}],{paper_bgcolor:'#fbfaf6',plot_bgcolor:'#fbfaf6',font:{family:'Arial,sans-serif'},margin:{t:20,b:150,l:80,r:30},xaxis:{tickangle:-35},yaxis:{type:'category',categoryorder:'array',categoryarray:rows.map(r=>String(r.year)),autorange:'reversed'}},{responsive:true,displaylogo:false});}
function caseview(){const c=D.cases.find(c=>c.case_id===$('case').value);$('caseview').innerHTML=`<h3>${esc(c.title)} · ${c.year}</h3><div class="phase">${c.phases.map(p=>`<div><strong>${esc(p.label_es)}</strong><p class="small">${p.evidence.map(esc).join(' · ')}</p></div>`).join('')}</div><p>${esc(c.claim_es)}</p><p><em>Contralectura:</em> ${esc(c.counterreading_es)}</p><p class="small"><strong>No demuestra:</strong> ${esc(c.not_supported_es)}</p>`;}
$('encoder').onchange=draw;$('projection').onchange=draw;$('year').onchange=draw;$('song').onchange=()=>{selected=$('song').value;showSong()};$('reader').onchange=themes;$('case').onchange=caseview;draw();themes();caseview();$('scatter').on('plotly_click',e=>{if(e.points?.[0]?.customdata){selected=e.points[0].customdata[0];showSong()}});$('themeplot').on('plotly_click',e=>{const q=e.points?.[0];if(!q)return;const p=$('reader').value,year=+q.y,key=Object.keys(D.themes).find(k=>D.themes[k]===q.x),ids=D.song_ids.filter(id=>D.songs[id].year===year&&(D.readings[id]?.[p]?.themes||[]).includes(key));$('themeSongs').innerHTML=`<h3>${esc(q.x)} · ${year}</h3><p>${ids.length} canciones etiquetadas por ${p==='openai'?'OpenAI':'Anthropic'}.</p>${ids.map(id=>`<button data-song="${id}">${esc(D.songs[id].title)}</button>`).join(' ')}`;$('themeSongs').querySelectorAll('button').forEach(b=>b.onclick=()=>{selected=b.dataset.song;showSong();$('songTitle').scrollIntoView({behavior:'smooth'})});});
</script></html>'''
    html_text = html_text.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", encoded)
    (HERE / "explorer.html").write_text(html_text)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--without-rag", action="store_true"); args = parser.parse_args()
    geometry, topics, stability = read("geometry.json"), read("topics.json"), read("topic-stability.json")
    for obj in (geometry, topics, stability): finite_tree(obj)
    raw_songs = read("songs.json"); songs = {s["song_id"]: s for s in raw_songs}
    assert set(geometry["song_ids"]) == set(songs) == set(topics["song_ids"])
    for m in geometry["models"]:
        assert np.asarray(m["pca"]["coords"]).shape == (88, 3)
        assert np.asarray(m["umap"]["coords"]).shape == (88, 2)
    notes = read("verified-case-notes.json")
    raw = read("readings-normalized.json") if (RESULTS / "readings-normalized.json").exists() else read("readings.json")
    data, parsed = reading_tables(raw, songs, geometry["albums"])
    atlas(geometry, songs); pca_and_distances(geometry); dispersion(geometry); topic_heatmaps(topics, geometry)
    reader_figures(data, geometry["albums"]); chronograms(notes); agreement_and_stability(geometry, stability); robustness(geometry, songs)
    if not args.without_rag: rag_figure()
    explorer(geometry, topics, songs, data, parsed, notes)
    (OUT / "captions.json").write_text(json.dumps(CAPTIONS, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(CAPTIONS)} figures in {OUT}; QA PNGs: {QA}; explorer: {HERE / 'explorer.html'}")


if __name__ == "__main__": main()
