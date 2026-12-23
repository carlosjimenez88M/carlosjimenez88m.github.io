#!/usr/bin/env python3
"""Figures for the Spanish essay on Maná, *Cuando los ángeles lloran* (1995).

Reads only saved numeric outputs (plus lemma counts and stanza start times / line
counts from the private cache). Never draws lyric text: lemmas, song titles,
times and numbers only. Writes desktop SVGs and narrower "-mobile" variants to
static/img/mana-angeles/. QA PNGs go to a scratch folder (MANA_FIG_QA env var).

Run: research/mana-angeles/.venv/bin/python research/mana-angeles/figures.py
"""
from __future__ import annotations

import json
import os
import re
import textwrap
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import beta, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / ".research-cache/mana-angeles"
OUTD = HERE / "outputs"
AG = HERE / "agents"
OUT = ROOT / "static/img/mana-angeles"
QA = Path(os.environ.get("MANA_FIG_QA", "/private/tmp/mana-figures-qa"))

# Blog palette (The Probability Engine)
PAPER, INK, MUTED = "#FBFAF6", "#1F2A2E", "#55636A"
ACCENT, CONTRAST, RULE = "#006E65", "#A4492A", "#E3E0D8"
# Extra categorical slots (validated with dataviz validate_palette.js, light, surface PAPER:
# lightness band, CVD adjacent >= 8, normal-vision >= 15 and contrast pass; ACCENT is
# under the chroma floor by brand choice, so identity is never colour-alone: direct labels).
CAT = [ACCENT, CONTRAST, "#3868A3", "#9C7A1C", "#874C85", "#5C8027", "#B85C74", "#6A5BA0"]
GREY = "#9AA3A6"   # "otras / empate" fold, not an identity hue
SLATE = "#3868A3"

ALB = {"ang": "Cuando los ángeles lloran (1995)", "nin": "¿Dónde jugarán los niños? (1992)",
       "fal": "Falta amor (1990)"}
ALB_SHORT = {"ang": "Ángeles (1995)", "nin": "Niños (1992)", "fal": "Falta amor (1990)"}
ALB_COL = {"ang": ACCENT, "nin": SLATE, "fal": CONTRAST}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Source Sans 3", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none", "figure.facecolor": PAPER, "axes.facecolor": PAPER,
    "savefig.facecolor": PAPER, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": RULE, "font.size": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.spines.bottom": False, "axes.grid": False, "grid.color": RULE, "grid.linewidth": .8,
    "legend.frameon": False, "xtick.major.size": 0, "ytick.major.size": 0,
    "svg.hashsalt": "mana-angeles",
})
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

nrm = lambda s: re.sub(r"[^a-z ]", "", "".join(c for c in unicodedata.normalize("NFKD", s.lower())
                                                if not unicodedata.combining(c)))
NOTES = []  # data caveats found while building, printed at the end


def num(x, d=2, sign=False):
    """Spanish decimal comma."""
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "−").replace(".", ",")


def mmss(t):
    t = int(round(t)); return f"{t // 60}:{t % 60:02d}"


def wrap(s, w):
    return "\n".join(textwrap.wrap(s, w, break_long_words=False))


def load(p):
    return json.loads(Path(p).read_text())


def head(fig, title, subtitle, mobile):
    """Title block laid out in inches from the top; returns the figure fraction where content may start."""
    W, H = fig.get_size_inches()
    if mobile:
        t, st = wrap(title, 30), wrap(subtitle, 50); tf, sf, x = 17, 10.8, .06
    else:
        t, st = title, wrap(subtitle, int(W * 12.2)); tf, sf, x = 20, 12.5, .045
    y = .22
    fig.text(x, 1 - y / H, t, fontsize=tf, fontweight="bold", va="top", linespacing=1.15)
    y += (t.count("\n") + 1) * tf * 1.2 / 72 + .1
    fig.text(x, 1 - y / H, st, fontsize=sf, color=MUTED, va="top", linespacing=1.35)
    y += (st.count("\n") + 1) * sf * 1.35 / 72 + .15
    return 1 - y / H


def foot(fig, text, mobile, y=None):
    """Footnote anchored at the bottom; returns the figure fraction of its top edge."""
    W, H = fig.get_size_inches()
    t = wrap(text, 60 if mobile else int(W * 12.4)); fs = 9.3 if mobile else 10
    fig.text(.06 if mobile else .045, .12 / H, t, fontsize=fs, color=MUTED, va="bottom", linespacing=1.4)
    return (.12 + (t.count("\n") + 1) * fs * 1.4 / 72 + .1) / H


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True); QA.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", facecolor=PAPER, metadata={"Date": None})
    fig.savefig(QA / f"{name}.png", facecolor=PAPER, dpi=110)
    plt.close(fig)
    print("wrote", OUT / f"{name}.svg")


def style_ax(ax, grid="x"):
    if grid:
        ax.grid(axis=grid, color=RULE, linewidth=.8); ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=10.5)


# ---------------------------------------------------------------- 1. widyr graph
PHI_MIN = 0.40


def fig_widyr(mobile=False):
    cor = pd.read_csv(OUTD / "widyr_cor_ang.csv")
    cor = cor[cor.item1 < cor.item2]
    e = cor[cor.correlation >= PHI_MIN]
    vocab = load(OUTD / "vocab_ang.json")["songs"]
    # dominant song = song with most unique stanzas containing the lemma (lemma counts only)
    t = pd.read_csv(CACHE / "tidy_lemmas.csv")
    t = t[t.tag == "ang"].drop_duplicates(["unit", "lemma"])
    cnt = t.groupby(["lemma", "title"]).size()
    G = nx.Graph()
    for a, b, w in e[["item1", "item2", "correlation"]].itertuples(index=False):
        G.add_edge(a, b, w=w)
    dom = {}
    for n in G.nodes:
        s = cnt[n].sort_values(ascending=False)
        assert set(s.index) == set(vocab[n]), n  # vocab_ang.json 'songs' agrees with lemma counts
        dom[n] = None if (len(s) > 1 and s.iloc[0] == s.iloc[1]) else s.index[0]
    tracks = {t["title"]: t["n"] for t in load(HERE / "albums.json")["Cuando los ángeles lloran"]["tracks"]}
    cn = Counter(v for v in dom.values() if v)
    order = sorted(cn, key=lambda s: (-cn[s], tracks[s]))  # by node count, ties by track number
    colored = order[:8]
    col = {s: CAT[i] for i, s in enumerate(colored)}
    ncol = lambda n: col.get(dom[n], GREY)
    # within/cross edge count
    within = sum(1 for a, b in G.edges if dom[a] and dom[a] == dom[b])
    # layout: each connected component laid out separately (Kamada-Kawai), scaled so that
    # neighbouring nodes keep a minimum distance, then packed in rows by bounding box
    comps = sorted(nx.connected_components(G), key=lambda c: (-len(c), sorted(c)))
    DMIN = .52 if mobile else .55
    blocks_ = []
    for c in comps:
        sub = G.subgraph(c)
        p = nx.kamada_kawai_layout(sub, weight=None) if len(c) > 2 else dict(zip(sorted(c), [np.array([0., 0]), np.array([1., 0])]))
        names = list(p); arr = np.array([p[k] for k in names]); arr -= arr.mean(0)
        dmin = min(np.linalg.norm(arr[i] - arr[j]) for i in range(len(arr)) for j in range(i + 1, len(arr)))
        arr *= DMIN / dmin if len(c) > 2 else DMIN * .9
        lo, hi = arr.min(0), arr.max(0)
        blocks_.append((names, arr - lo, hi - lo, c))
    width = 6.4 if mobile else 11.5
    MX, MY = (1.3, 1.3) if mobile else (1.65, 1.35)  # room for node labels and the song caption
    x = y = 0.0; rowh = 0; captions = []; pos = {}
    for names, arr, (w, h), c in blocks_:
        pairpad = .75 if len(c) == 2 else 0
        if x > 0 and x + w + 2 * pairpad > width:
            x = 0; y -= rowh + MY; rowh = 0
        x += pairpad
        for k, v in zip(names, arr):
            pos[k] = v + np.array([x, y - h])
        captions.append((c, x + w / 2, y - h - .42))
        x += w + MX + pairpad; rowh = max(rowh, h)
    P = np.array(list(pos.values()))
    if mobile:
        xr = np.ptp(P[:, 0]) + 1.4; yr = np.ptp(P[:, 1]) + 1.25; axw = 5.5 * .96; axh = axw * yr / xr
        top_in, bot_in = 1.55, 3.0
        W, H = 5.5, top_in + axh + bot_in
    else:
        W, H = 12, 9.0
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([.02, bot_in / H, .96, axh / H] if mobile else [.03, .11, .69, .74])
    ax.axis("off")
    ax.set_xlim(P[:, 0].min() - .7, P[:, 0].max() + .7); ax.set_ylim(P[:, 1].min() - .85, P[:, 1].max() + .4)
    ax.set_aspect("equal", adjustable="datalim")
    for a, b, d in G.edges(data=True):
        same = dom[a] and dom[a] == dom[b]
        ax.plot(*zip(pos[a], pos[b]), color=MUTED if same else CONTRAST, lw=.6 + 2.6 * (d["w"] - PHI_MIN) / (1 - PHI_MIN),
                alpha=.55 if same else .9, ls="-" if same else (0, (2, 1.5)), zorder=1, solid_capstyle="round")
    cent = {}
    for names, _, _, c in blocks_:
        m = np.mean([pos[k] for k in names], 0)
        for k in names: cent[k] = m
    for n in G.nodes:
        ax.scatter(*pos[n], s=60 if mobile else 100, color=ncol(n), edgecolor=PAPER, linewidth=1.6, zorder=3)
        d = pos[n] - cent[n]; nd = np.linalg.norm(d)
        d = d / nd if nd > 1e-6 else np.array([0, 1.])
        if len(nx.node_connected_component(G, n)) == 2:  # pairs: labels outward, horizontally
            d = np.array([np.sign(d[0]) or 1., 0])
        off = 7 if mobile else 8
        ha = "left" if d[0] > .35 else "right" if d[0] < -.35 else "center"
        va = "bottom" if d[1] > -.35 else "top"
        ax.annotate(n, pos[n], xytext=(off * d[0], off * d[1] + (1 if va == "bottom" else -1)), textcoords="offset points",
                    ha=ha, va=va, fontsize=8.4 if mobile else 10, color=INK, zorder=4)
    for c, lx, ly in captions:
        doms = Counter(dom[n] for n in c if dom[n])
        if not doms: continue
        song, k = doms.most_common(1)[0]
        if k * 2 <= len(c): continue
        ax.text(lx, ly, wrap(song, 16 if mobile else 18), ha="center", va="top", fontsize=7.8 if mobile else 9.5,
                color=MUTED, style="italic", linespacing=1.15)
    title = "Las palabras se agrupan por canción"
    sub = (f"Correlación φ entre lemas en estrofas únicas · {G.number_of_edges()} pares con φ ≥ {num(PHI_MIN)} · "
           f"color = canción donde el lema aparece más")
    head(fig, title, sub, mobile)
    handles = [Line2D([], [], marker="o", ls="none", color=col[s], markersize=8, label=s) for s in colored]
    handles.append(Line2D([], [], marker="o", ls="none", color=GREY, markersize=8, label="otras canciones o empate"))
    handles += [Line2D([], [], color=MUTED, lw=1.8, label="par dentro de una canción"),
                Line2D([], [], color=CONTRAST, lw=1.8, ls=(0, (2, 1.5)), label="par entre canciones distintas")]
    if mobile:
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.03, (bot_in - .05) / H), ncol=2, fontsize=8.6,
                   handletextpad=.3, columnspacing=.8, labelspacing=.45)
    else:
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.74, .84), fontsize=10.5, labelspacing=.7)
        fig.text(.745, .30, wrap(f"{within} de {G.number_of_edges()} pares unen lemas de la misma canción.", 24),
                 fontsize=13, color=INK, fontweight="bold", va="top", linespacing=1.3)
    note = (f"Lemas presentes en ≥ 3 estrofas únicas (66 lemas, 116 estrofas). Grosor ∝ φ. Disposición Kamada-Kawai por componente; "
            f"la distancia entre componentes no significa nada. Grises: lemas sin canción dominante ({sum(1 for n in G if dom[n] is None)}) "
            f"o de canciones con 1–2 nodos ({', '.join(order[8:])}). Fuente: widyr::pairwise_cor.")
    if mobile:
        note = f"{within} de {G.number_of_edges()} pares unen lemas de la misma canción. " + note
    foot(fig, note, mobile)
    save(fig, "widyr-grafo" + ("-mobile" if mobile else ""))
    return {"edges": G.number_of_edges(), "nodes": G.number_of_nodes(), "within": within,
            "songs_colored": colored, "folded": order[8:]}


# ---------------------------------------------------------------- 2. within vs across
def fig_within_across(mobile=False):
    ns = load(OUTD / "network_summary.json"); st = load(AG / "stats/out/network_stratified.json")
    ss = load(AG / "skeptic/out/widyr_single_song.json")
    stages = ["Fisher\n+ BH", "casi-\nrepeticiones\nfusionadas", "nulo\nestratificado"]
    data = {}
    for a in ["ang", "nin", "fal"]:
        u, c = st[f"{a}_unique"], st[f"{a}_collapsed"]
        if (ns[a]["sig"], ns[a]["sig_cross_song"]) != (u["fisher_sig"], u["fisher_sig_cross"]):
            NOTES.append(f"network_summary vs network_stratified disagree for {a}")
        data[a] = [(u["fisher_sig"] - u["fisher_sig_cross"], u["fisher_sig_cross"]),
                   (c["fisher_sig"] - c["fisher_sig_cross"], c["fisher_sig_cross"]),
                   (u["strat_sig"] - u["strat_sig_cross"], u["strat_sig_cross"])]
        assert c["strat_sig"] == 0
    W, H = (5.5, 9.4) if mobile else (12, 7.4)
    fig = plt.figure(figsize=(W, H))
    top = head(fig, "Las aristas significativas viven dentro de una canción",
               "Pares de lemas con q < 0,05 en tres estados del análisis · tres discos de Maná", mobile)
    bot = foot(fig, "Unidad: estrofa única (estribillos repetidos fuera). «Casi-repeticiones fusionadas»: estrofas casi idénticas "
                    "se cuentan una vez. «Nulo estratificado»: los lemas se permutan solo dentro de cada canción; con él no queda "
                    "ninguna arista en ningún disco (ni con BH ni con BY). Niños y Falta amor son controles: no se analizó su audio. "
                    "Top-k: proporción de los k pares de mayor φ cuyos dos lemas comparten estrofa en una sola canción.", mobile)
    handles = [Patch(color=ACCENT, label="dentro de una canción"), Patch(color=CONTRAST, label="entre canciones")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.045 if not mobile else .05, top + .01), ncol=2, fontsize=10.5)
    top -= .35 / H
    ymax = max(sum(v) for d in data.values() for v in d) * 1.2
    if mobile:
        ph = (top - bot - .25 / H) / 3
        axes = [fig.add_axes([.38, bot + .2 / H + (2 - i) * ph + .62 / H, .54, ph - 1.0 / H]) for i in range(3)]
    else:
        axes = [fig.add_axes([.075 + i * .31, bot + 1.25 / H, .26, top - bot - 1.65 / H]) for i in range(3)]
    for ax, a in zip(axes, ["ang", "nin", "fal"]):
        for i, (w, x) in enumerate(data[a]):
            lab = f"{w + x}" + (f" ({x} entre)" if x else "")
            if mobile:
                ax.barh(i, w, color=ACCENT, height=.62, edgecolor=PAPER, linewidth=2)
                ax.barh(i, x, left=w, color=CONTRAST, height=.62, edgecolor=PAPER, linewidth=2)
                ax.text(w + x + .5, i, lab, va="center", fontsize=10, color=INK)
            else:
                ax.bar(i, w, color=ACCENT, width=.6, edgecolor=PAPER, linewidth=2)
                ax.bar(i, x, bottom=w, color=CONTRAST, width=.6, edgecolor=PAPER, linewidth=2)
                ax.text(i, w + x + .5, lab, ha="center", va="bottom", fontsize=10.5, color=INK)
        tk = ss[a]
        tklab = f"top-k dentro de una canción: {round(100 * tk['30'])} · {round(100 * tk['100'])} · {round(100 * tk['300'])} % (k = 30 · 100 · 300)"
        if mobile:
            ax.set_ylim(2.5, -.5); ax.set_xlim(0, ymax); ax.set_yticks(range(3), ["Fisher + BH", "casi-rep. fusionadas", "nulo estratificado"], fontsize=9.5, color=INK)
            ax.set_xticks([]); style_ax(ax, None)
            ax.text(-.62, 1.06, ALB[a], transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=INK, va="bottom")
            ax.text(-.62, -.08, wrap(tklab, 62), transform=ax.transAxes, fontsize=8.8, color=MUTED, va="top")
        else:
            ax.set_xlim(-.55, 2.55); ax.set_ylim(0, ymax); ax.set_xticks(range(3), stages, fontsize=10, color=INK)
            ax.set_title(ALB[a], loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=10)
            style_ax(ax, "y"); ax.tick_params(axis="y", labelsize=10)
            ax.text(0, -.2, wrap(tklab, 44), transform=ax.transAxes, fontsize=9.5, color=MUTED, va="top")
            if a != "ang": ax.set_yticklabels([])
    if not mobile:
        axes[0].set_ylabel("pares con q < 0,05", fontsize=10.5)
    save(fig, "aristas-dentro-fuera" + ("-mobile" if mobile else ""))
    return {a: data[a] for a in data}


# ---------------------------------------------------------------- 3. QQ stratified
def fig_qq(mobile=False):
    W, H = (5.5, 8.2) if mobile else (11, 7.6)
    fig = plt.figure(figsize=(W, H))
    top = head(fig, "Entre canciones, los p se ven uniformes",
               "Pares de lemas presentes en ≥ 2 canciones · p del nulo que permuta lemas dentro de cada canción", mobile)
    bot = foot(fig, "Si no hubiera asociación entre canciones, los puntos seguirían la diagonal. El más extremo es pasar–qué, "
                    "una fórmula interrogativa; tras corregir por comparaciones múltiples (BH) su q es 0,25. Mínimo p en los "
                    "controles: 0,006 (Niños) y 0,009 (Falta amor). La banda es la del 95 % para n = 301 (Ángeles).", mobile)
    if mobile:
        ax = fig.add_axes([.15, bot + 1.55 / H, .78, top - bot - 1.75 / H])
    else:
        ax = fig.add_axes([.08, bot + .75 / H, .55, top - bot - .95 / H])
    mx = 0; out = {}
    for a in ["ang", "nin", "fal"]:
        d = pd.read_csv(AG / f"stats/out/edges_strat_{a}_unique.csv")
        d = d[d.co_songs_present >= 2].sort_values("p_strat")
        n = len(d); exp = -np.log10((np.arange(1, n + 1) - .5) / n); obs = -np.log10(d.p_strat.values)
        if a == "ang":
            k = np.arange(1, n + 1)
            lo, hi = -np.log10(beta.ppf(.975, k, n - k + 1)), -np.log10(beta.ppf(.025, k, n - k + 1))
            ax.fill_between(exp, lo, hi, color=RULE, lw=0, zorder=0, label="banda del 95 % bajo p uniforme")
        ax.scatter(exp, obs, s=22, color=ALB_COL[a], edgecolor=PAPER, linewidth=.6, zorder=3, label=f"{ALB_SHORT[a]} · {n} pares")
        mx = max(mx, exp.max(), obs.max())
        out[a] = {"n": n, "min_p": float(d.p_strat.min())}
        if a == "ang":
            r = d.iloc[0]; out["top"] = (r.item1, r.item2, float(r.p_strat), float(r.q_strat))
            ax.annotate(f"{r.item1}–{r.item2}\np = {num(r.p_strat, 4)} · q = {num(r.q_strat)}", (exp[0], obs[0]),
                        xytext=(-12, -4), textcoords="offset points", ha="right", va="top", fontsize=10, color=INK)
    lim = mx * 1.06
    ax.plot([0, lim], [0, lim], color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("−log₁₀ p esperado (uniforme)"); ax.set_ylabel("−log₁₀ p observado")
    fmt = matplotlib.ticker.FuncFormatter(lambda x, _: num(x, 1) if x else "0")
    ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
    style_ax(ax, "both")
    if mobile:
        ax.legend(loc="upper left", fontsize=9.5, bbox_to_anchor=(-.12, -.13))
    else:
        ax.legend(loc="upper left", bbox_to_anchor=(1.04, 1), fontsize=10.5, labelspacing=.8)
    save(fig, "qq-estratificado" + ("-mobile" if mobile else ""))
    return out


# ---------------------------------------------------------------- 4. SSM
SSM_SONGS = [("Hundido en Un Rincón", "Hundido en un rincón", "hundido_en_un_rincon", "mix"),
             ("Selva Negra", "Selva Negra", "selva_negra", "chroma")]
CMAP = LinearSegmentedColormap.from_list("paper_teal", [PAPER, "#CFE0DA", "#6FA79E", ACCENT, "#0B3B37"])
DIAG = 8  # beats of diagonal smoothing (path enhancement), stated on the figure


def audio_ssm(name, kind, dt=0.5):
    z = np.load(OUTD / f"audio/{name}.npz")
    bt = z["beat_times"].astype(float)
    if kind == "mix":
        S = z["ssm"].astype(float)
    else:
        C = z["chroma"].astype(float); Cn = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9); S = Cn.T @ Cn
    m = min(len(bt), S.shape[0]); bt, S = bt[:m], S[:m, :m]
    acc = np.zeros_like(S); cnt = np.zeros_like(S)
    for k in range(DIAG):  # average along the main-diagonal direction
        acc[:m - k, :m - k] += S[k:, k:]; cnt[:m - k, :m - k] += 1
    S = acc / cnt
    grid = np.arange(0, bt[-1], dt)
    idx = np.clip(np.searchsorted(bt, grid, side="right") - 1, 0, m - 1)
    return S[np.ix_(idx, idx)], bt[-1]


def fig_ssm(mobile=False):
    W = 5.5 if mobile else 12
    s_a, s_t = (2.1, 2.1) if mobile else (4.6, 4.6)
    row_h = s_a + (1.45 if mobile else 1.2)
    H0 = 1.6 if mobile else 1.3
    H = H0 + 2 * row_h + (2.0 if mobile else 1.1)
    fig = plt.figure(figsize=(W, H))
    top = head(fig, "Dos canciones, dos relojes de repetición",
               "Matrices de autosimilitud: audio por beat (izquierda) y texto por estrofa (derecha) · más oscuro = más parecido",
               mobile)
    bot = foot(fig, "Marcas óxido: inicio de cada estrofa según la letra sincronizada (LRCLIB, ±1–2 s). Audio AAC, probablemente del remaster 2019, "
                    f"suavizado a lo largo de la diagonal ({DIAG} beats). Color recortado a los percentiles 20–99 de cada matriz, sin la "
                    "diagonal. Hundido: SSM mixta (MFCC + chroma); Selva Negra: SSM solo de chroma, la variante donde aparece su "
                    "relación negativa con el texto (ver la malla). Ejes del texto: hora de inicio de cada estrofa.", mobile)
    out = {}
    xa = .55 if mobile else .85
    xt = xa + s_a + (.55 if mobile else 1.5)
    for r, (fname, title, al, kind) in enumerate(SSM_SONGS):
        S, tend = audio_ssm(fname, kind)
        z = np.load(OUTD / f"align_{al}.npz"); T = z["text"].astype(float); starts = z["starts"]
        off = S[~np.eye(len(S), dtype=bool)]
        vmin, vmax = np.percentile(off, [20, 99])
        ytop_in = (1 - top) * H + r * row_h + (.7 if mobile else .5)
        y0 = 1 - (ytop_in + s_a) / H
        axA = fig.add_axes([xa / W, y0, s_a / W, s_a / H])
        axT = fig.add_axes([xt / W, y0, s_t / W, s_t / H])
        feat = "SSM mixta (MFCC + chroma)" if kind == "mix" else "SSM solo de chroma"
        fig.text(xa / W - (.45 if mobile else .6) / W, 1 - (ytop_in - (.2 if mobile else .1)) / H,
                 f"{title}\naudio: {feat}" if mobile else f"{title} · audio: {feat}", fontsize=11 if mobile else 13,
                 fontweight="bold", va="bottom", linespacing=1.25)
        axA.imshow(S, cmap=CMAP, vmin=vmin, vmax=vmax, extent=[0, tend, tend, 0], interpolation="nearest", rasterized=True)
        tk = tend * .03
        for s_ in starts:
            axA.plot([s_, s_], [-tk, 0], color=CONTRAST, lw=1.2, clip_on=False)
            axA.plot([-tk, 0], [s_, s_], color=CONTRAST, lw=1.2, clip_on=False)
        ticks = np.arange(0, tend, 120 if mobile else 60)
        axA.set_xticks(ticks, [mmss(t) for t in ticks]); axA.set_yticks(ticks, [mmss(t) for t in ticks])
        axA.tick_params(labelsize=8.5 if mobile else 10, pad=8 if not mobile else 6)
        Tm = T.copy(); np.fill_diagonal(Tm, np.nan)
        tv = np.nanpercentile(Tm, [20, 99])
        n = len(starts)
        axT.imshow(Tm, cmap=CMAP, vmin=tv[0], vmax=tv[1], interpolation="nearest", rasterized=True)
        step = 6 if mobile else 3
        idx = np.arange(0, n, step)
        axT.set_xticks(idx, [mmss(starts[i]) for i in idx], fontsize=8.5 if mobile else 10)
        axT.set_yticks(idx, [mmss(starts[i]) for i in idx], fontsize=8.5 if mobile else 10)
        axT.set_xticks(np.arange(n), minor=True); axT.set_yticks(np.arange(n), minor=True)
        axT.tick_params(which="minor", length=3, color=CONTRAST, width=1.2)
        axT.text(0, 1.02, f"texto · {n} estrofas", transform=axT.transAxes, fontsize=9.5 if mobile else 11, color=MUTED, va="bottom")
        for a_ in (axA, axT):
            for sp in a_.spines.values(): sp.set_visible(False)
        out[title] = {"audio": feat, "stanzas": int(n), "dur_s": round(float(tend), 1)}
    save(fig, "ssm-hundido-selva" + ("-mobile" if mobile else ""))
    return out


# ---------------------------------------------------------------- 5. Mantel grid
CELLS = [f"{f}|{s}|{p}" for f in ("mix", "chroma") for s in ("base", "capped") for p in ("ALL", "NOREP")]
CELL_LAB = {"mix": "mixta", "chroma": "chroma", "base": "tramo base", "capped": "tramo recortado",
            "ALL": "todos los pares", "NOREP": "sin repetidos"}
SONG_ORDER = ["Hundido en Un Rincón", "Como Un Perro Enloquecido", "Selva Negra", "Déjame Entrar", "El Reloj Cucú"]
SONG_ES = {"Hundido en Un Rincón": "Hundido en un rincón", "Como Un Perro Enloquecido": "Como un perro enloquecido",
           "Selva Negra": "Selva Negra", "Déjame Entrar": "Déjame entrar", "El Reloj Cucú": "El reloj cucú"}


def mantel_nulls():
    """Re-run agents/skeptic/mantel_grid.py's time-shift null to recover the null interval
    (mantel_grid.json stores only rho and p). Same rules; checked against the JSON."""
    rows = load(CACHE / "stanzas.json"); summ = load(OUTD / "audio/summary.json")
    grid = load(AG / "skeptic/out/mantel_grid.json")

    def blocks(S, spans):
        n = len(spans); A = np.full((n, n), np.nan)
        for i in range(n):
            for j in range(i + 1, n):
                if len(spans[i]) and len(spans[j]): A[i, j] = S[np.ix_(spans[i], spans[j])].mean()
        return A

    def rho(T, A, M):
        t, a = T[M], A[M]; ok = ~np.isnan(a); return spearmanr(t[ok], a[ok]).statistic

    res = {}
    for name in summ:
        st = sorted([{k: r[k] for k in ("stanza", "start", "n_lines", "repeat_of")} for r in rows
                     if r["album"].startswith("Cuando") and nrm(r["title"]) == nrm(name)], key=lambda r: r["stanza"])
        T = np.load(OUTD / f'align_{nrm(name).replace(" ", "_")}.npz')["text"]
        au = np.load(OUTD / f"audio/{name}.npz"); bt = au["beat_times"].astype(float); S = au["ssm"].astype(float)
        C = au["chroma"].astype(float); Cn = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9); Sc = Cn.T @ Cn
        m = min(len(bt), S.shape[0], Sc.shape[0]); bt, S, Sc = bt[:m], S[:m, :m], Sc[:m, :m]
        dur = summ[name]["duration_s"]; starts = np.array([r["start"] for r in st])
        ends = np.r_[starts[1:], min(dur, starts[-1] + 30)]
        nl = np.array([r["n_lines"] for r in st]); spl = (ends - starts) / nl
        L = float(np.median(spl[spl < np.percentile(spl, 60)])); cap = np.minimum(ends, starts + nl * L * 1.15)
        sp = lambda e: [np.flatnonzero((bt >= a) & (bt < b)) for a, b in zip(starts, e)]
        n = len(st); orig = np.array([r["stanza"] if r["repeat_of"] is None else r["repeat_of"] for r in st])
        U = np.zeros((n, n), bool); U[np.triu_indices(n, 1)] = True
        masks = {"ALL": U, "NOREP": U & (orig[:, None] != orig[None, :])}
        shifts = [s for s in range(0, m, 2) if min(s, m - s) >= 16]
        res[name] = {}
        for fn, SS in (("mix", S), ("chroma", Sc)):
            for spn, e in (("base", ends), ("capped", cap)):
                spans = sp(e); A = blocks(SS, spans)
                nulls = [blocks(np.roll(np.roll(SS, -s, 0), -s, 1), spans) for s in shifts]
                for pn, M in masks.items():
                    r0 = rho(T, A, M); nt = np.array([rho(T, An, M) for An in nulls])
                    key = f"{fn}|{spn}|{pn}"; g = grid[name][key]
                    p_up = ((nt >= r0).sum() + 1) / (len(nt) + 1); p_low = ((nt <= r0).sum() + 1) / (len(nt) + 1)
                    if abs(r0 - g["rho"]) > .0015 or abs(p_up - g["p_up"]) > .002:
                        NOTES.append(f"mantel recompute mismatch {name} {key}: {r0:.3f}/{g['rho']} p {p_up:.4f}/{g['p_up']}")
                    res[name][key] = {"rho": g["rho"], "p_up": g["p_up"], "p_low": g["p_low"],
                                      "null_lo": float(np.percentile(nt, 2.5)), "null_hi": float(np.percentile(nt, 97.5)),
                                      "null_med": float(np.median(nt))}
    return res


def fig_mantel(res, mobile=False):
    W, H = (5.5, 14.2) if mobile else (12, 8.4)
    fig = plt.figure(figsize=(W, H))
    top = head(fig, "Ocho maneras de medir lo mismo, cinco canciones",
               "ρ texto–audio observado frente al intervalo central del 95 % del nulo de desplazamiento temporal", mobile)
    handles = [Line2D([], [], marker="o", ls="none", color=ACCENT, markersize=7, label="ρ > 0, p < 0,05"),
               Line2D([], [], marker="o", ls="none", color=CONTRAST, markersize=7, label="ρ < 0, p < 0,05"),
               Line2D([], [], marker="o", ls="none", markerfacecolor=PAPER, markeredgecolor=MUTED, markeredgewidth=1.6,
                      markersize=7, label="p ≥ 0,05 (hueco)"),
               Line2D([], [], color=RULE, lw=6, label="nulo: 2,5–97,5 %")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.045 if not mobile else .04, top + .005),
               ncol=2 if mobile else 4, fontsize=9.5 if mobile else 10.5, columnspacing=1.2)
    top -= (.62 if mobile else .4) / H
    bot = foot(fig, "Audio: SSM mixta (MFCC + chroma) o solo chroma. Tramo base: de una estrofa a la siguiente; recortado: "
                    "duración estimada por número de versos (excluye colas instrumentales). «Sin rep.» quita los pares de "
                    "estribillos idénticos. p unilateral en la dirección observada; nulo: desplazamiento circular del audio "
                    "(≥ 16 beats). Son 80 pruebas correlacionadas: por azar se esperarían ~4 con p < 0,05.", mobile)
    ylab = [f"{'mixta' if f == 'mix' else 'chroma'} · {'base' if sp == 'base' else 'recortado'} · {'todos' if pp == 'ALL' else 'sin rep.'}"
            for f, sp, pp in (c.split("|") for c in CELLS)]
    if mobile:
        ph = (top - bot - .3 / H) / 5
        axes = [fig.add_axes([.42, bot + .45 / H + (4 - i) * ph, .53, ph - .66 / H]) for i in range(5)]
    else:
        axes = [fig.add_axes([.19 + i * .162, bot + .75 / H, .135, top - bot - 1.55 / H]) for i in range(5)]
    nsig = {}
    for k, (ax, song) in enumerate(zip(axes, SONG_ORDER)):
        nsig[song] = 0
        for i, c in enumerate(CELLS):
            d = res[song][c]; sig = min(d["p_up"], d["p_low"]) < .05
            nsig[song] += sig
            ax.plot([d["null_lo"], d["null_hi"]], [i, i], color=RULE, lw=6, solid_capstyle="round", zorder=1)
            ax.plot([d["null_med"]], [i], marker="|", color=MUTED, ms=7, zorder=2)
            colr = ACCENT if d["rho"] >= 0 else CONTRAST
            ax.scatter(d["rho"], i, s=46, zorder=3, color=colr if sig else PAPER, edgecolor=colr if sig else MUTED, linewidth=1.6)
        ax.axvline(0, color=MUTED, lw=.8, ls=(0, (2, 2)), zorder=0)
        ax.axhline(3.5, color=RULE, lw=1)
        ax.set_ylim(7.6, -.6); ax.set_xlim(-.8, .8); ax.set_xticks([-.4, 0, .4], ["−0,4", "0", "0,4"])
        style_ax(ax, "x"); ax.tick_params(axis="x", labelsize=9.5)
        if mobile:
            ax.text(-.75, 1.04, f"{SONG_ES[song]} · {nsig[song]}/8 con p < 0,05", transform=ax.transAxes, fontsize=11,
                    fontweight="bold", color=INK, va="bottom")
            ax.set_yticks(range(8), ylab, fontsize=8.6, color=INK)
        else:
            ax.set_title(f"{wrap(SONG_ES[song], 15)}\n{nsig[song]}/8 con p < 0,05", fontsize=11, color=INK,
                         fontweight="bold", linespacing=1.25, loc="left")
            ax.set_yticks(range(8), ylab if k == 0 else [""] * 8, fontsize=10, color=INK)
    if not mobile:
        fig.text(.5 + .08, bot + .3 / H, "ρ de Spearman entre similitud de texto y de audio, por pares de estrofas", ha="center",
                 fontsize=10.5, color=MUTED)
    else:
        axes[-1].set_xlabel("ρ de Spearman texto–audio", fontsize=10)
    save(fig, "malla-mantel" + ("-mobile" if mobile else ""))
    return nsig


# ---------------------------------------------------------------- 6. local tempo
def fig_tempo(mobile=False):
    tc = load(AG / "skeptic/out/tempo_check.json"); pr = load(AG / "dsp/out/probe2.json")["per_song"]
    W, H = (5.5, 8.6) if mobile else (12, 6.6)
    fig = plt.figure(figsize=(W, H))
    P = tc["Como Un Perro Enloquecido"]
    top = head(fig, "Una canción sin rejilla fija", "Tempo local en ventanas de 30 s, relativo a la mediana de cada canción", mobile)
    bot = foot(fig, "Curvas: periodo de los beats (librosa) ajustado por MCO en ventanas de 30 s con solape. Perro: pendiente Theil-Sen "
                    f"{num(P['theilsen_slope'])} BPM/min (IC 95 % {num(P['theilsen_ci95'][0])}–{num(P['theilsen_ci95'][1])}, optimista "
                    "por el solape). Barras: otra vía (autocorrelación local, agente DSP). La fluctuación no depende del master; "
                    "«grabada sin click» es una inferencia, no un dato de los créditos.", mobile)
    if mobile:
        ax = fig.add_axes([.15, bot + 3.05 / H, .79, top - bot - 3.5 / H]); ax2 = fig.add_axes([.42, bot + .5 / H, .52, 1.45 / H])
    else:
        ax = fig.add_axes([.07, bot + .7 / H, .53, top - bot - 1.0 / H]); ax2 = fig.add_axes([.80, bot + .7 / H, .17, top - bot - 1.3 / H])
    order = ["Déjame Entrar", "El Reloj Cucú", "Hundido en Un Rincón", "Selva Negra", "Como Un Perro Enloquecido"]
    out = {}
    for s in order:
        d = tc[s]; c = np.array(d["curve_min_bpm"]); rel = c[:, 1] - d["median_bpm"]
        perro = s.startswith("Como")
        ax.plot(c[:, 0], rel, color=CONTRAST if perro else MUTED, lw=2.2 if perro else 1.1, alpha=1 if perro else .75,
                zorder=3 if perro else 2, marker="o" if perro else None, ms=3.5)
        out[s] = {"median": d["median_bpm"], "sd": d["sd_bpm"], "slope_ts": d["theilsen_slope"], "ci": d["theilsen_ci95"],
                  "dsp_sd": pr[s]["acf_local_bpm"]["sd"], "dsp_p5_p95": pr[s]["acf_local_bpm"]["p5_p50_p95"]}
    pc = np.array(tc["Como Un Perro Enloquecido"]["curve_min_bpm"])
    ax.annotate(f"Como un perro enloquecido\nmediana {num(tc['Como Un Perro Enloquecido']['median_bpm'], 1)} BPM · DE {num(out['Como Un Perro Enloquecido']['sd'])}",
                (pc[-4, 0], pc[-4, 1] - tc["Como Un Perro Enloquecido"]["median_bpm"]), xytext=(-150 if not mobile else -120, 22),
                textcoords="offset points", fontsize=10.5 if not mobile else 9.5, color=INK, ha="left",
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": .8})
    sds = [out[s]["sd"] for s in order[:4]]
    ax.annotate(f"las otras cuatro (gris):\nDE {num(min(sds), 3)}–{num(max(sds), 3)} BPM", (5.0, .03), xytext=(5.75, -1.1),
                fontsize=10.5 if not mobile else 9.5, color=INK, ha="right", va="center",
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": .8})
    ax.axhline(0, color=MUTED, lw=.8, ls=(0, (2, 2)))
    ax.set_ylim(-2.2, 2.4); ax.set_xlabel("minuto de la canción"); ax.set_ylabel("BPM − mediana" if mobile else "BPM local − mediana de la canción")
    ax.set_yticks([-2, -1, 0, 1, 2], ["−2", "−1", "0", "+1", "+2"])
    style_ax(ax, "y")
    # independent route: DSP autocorrelation local tempo, p5–p95 relative to its own median
    lab = {"Déjame Entrar": "Déjame entrar", "El Reloj Cucú": "El reloj cucú", "Hundido en Un Rincón": "Hundido en un rincón",
           "Selva Negra": "Selva Negra", "Como Un Perro Enloquecido": "Perro"}
    for i, s in enumerate(order):
        p5, p50, p95 = out[s]["dsp_p5_p95"]; perro = s.startswith("Como")
        ax2.plot([p5 - p50, p95 - p50], [i, i], color=CONTRAST if perro else MUTED, lw=5, solid_capstyle="round")
        ax2.plot([0], [i], marker="|", color=INK, ms=9)
    ax2.set_yticks(range(5), [lab[s] for s in order], fontsize=9.5, color=INK); ax2.set_ylim(-.7, 4.7)
    ax2.set_xlim(-2.2, 2.4); ax2.set_xticks([-2, 0, 2], ["−2", "0", "+2"]); style_ax(ax2, "x")
    ax2.set_title("otra vía: autocorrelación (DSP)\nrango p5–p95, BPM − mediana", fontsize=10, color=INK, loc="left",
                  x=-.62 if mobile else -.75, ha="left")
    save(fig, "tempo-local" + ("-mobile" if mobile else ""))
    return out


# ---------------------------------------------------------------- 7. embedding axes
AXES = [("naturaleza", "naturaleza"), ("deseo", "deseo"), ("perdida", "pérdida"), ("sociedad", "sociedad")]


def fig_axes(mobile=False):
    d = pd.read_csv(AG / "literary/out/emb_song_scores_unique.csv")
    er = load(AG / "literary/out/emb_results.json")["unique"]
    rng = np.random.default_rng(1995)
    albums = ["ang", "nin", "fal"]
    ps = [er[f"rel_{k}"][a]["p_perm_2s"] for k, _ in AXES for a in ("nin", "fal")]
    ntest = len(ps); thr = .05 / ntest
    W, H = (5.5, 10.0) if mobile else (12, 7.0)
    fig = plt.figure(figsize=(W, H))
    top = head(fig, "Cuatro ejes de embedding, tres discos",
               "Afinidad relativa de cada canción con cada eje (puntos) · media del disco e IC 95 % bootstrap (barra negra)", mobile)
    fig.text(.06 if mobile else .045, top + (.0 if mobile else .02), wrap(f"Ninguna diferencia con Ángeles pasa Bonferroni: mínimo p = {num(min(ps), 3)} "
             f"frente a 0,05/{ntest} = {num(thr, 4)}", 48 if mobile else 200), fontsize=11 if mobile else 12, color=CONTRAST,
             fontweight="bold", va="top", linespacing=1.3)
    top -= (.62 if mobile else .45) / H
    bot = foot(fig, "Afinidad relativa: coseno de cada estrofa única con el ancla del eje menos la media de los cuatro cosenos, "
                    "promediada por canción (embeddings OpenAI; anclas fijadas antes de puntuar). p: permutación bilateral de la "
                    "diferencia de medias con Ángeles; 8 contrastes de nivel (4 ejes × 2 discos control). El eje naturaleza no "
                    "separa lo literal de la metáfora.", mobile)
    allv = d[[f"rel_{k}" for k, _ in AXES]].values
    lim = (np.floor(allv.min() * 50) / 50 - .005, np.ceil(allv.max() * 50) / 50 + .005)
    if mobile:
        ph = (top - bot) / 2; pw = .40
        axes = [fig.add_axes([.27 + (i % 2) * .38 + (0 if i % 2 == 0 else .0), bot + (1 - i // 2) * ph + .75 / H, .33, ph - 1.2 / H])
                for i in range(4)]
    else:
        axes = [fig.add_axes([.15 + i * .21, bot + .95 / H, .185, top - bot - 1.35 / H]) for i in range(4)]
    for j, (ax, (key, lab)) in enumerate(zip(axes, AXES)):
        col = f"rel_{key}"
        for i, a in enumerate(albums):
            v = d[d.tag == a][col].values
            boot = rng.choice(v, (10000, len(v))).mean(1); lo, hi = np.percentile(boot, [2.5, 97.5])
            jit = rng.uniform(-.16, .16, len(v))
            ax.scatter(v, i + jit, s=16, color=ALB_COL[a], alpha=.6, edgecolor="none", zorder=2)
            ax.plot([lo, hi], [i, i], color=INK, lw=2, zorder=3, solid_capstyle="round")
            ax.scatter(v.mean(), i, s=44, color=ALB_COL[a], edgecolor=INK, linewidth=1.2, zorder=4)
            if abs(v.mean() - er[col]["means"][a]) > 6e-4:
                NOTES.append(f"emb mean mismatch {col} {a}: {v.mean():.4f} vs {er[col]['means'][a]}")
        ax.axvline(0, color=MUTED, lw=.8, ls=(0, (2, 2)), zorder=0)
        ax.set_ylim(2.6, -.6); ax.set_xlim(*lim); style_ax(ax, "x")
        ax.set_title(lab, fontsize=12, color=INK, fontweight="bold", loc="left")
        ax.text(0, -.13 if not mobile else -.2, f"vs Ángeles: p = {num(er[col]['nin']['p_perm_2s'])} (Niños)\n"
                f"p = {num(er[col]['fal']['p_perm_2s'])} (Falta amor)", transform=ax.transAxes, fontsize=8.5 if mobile else 9.5,
                color=MUTED, va="top", linespacing=1.35)
        ax.tick_params(axis="x", labelsize=8.5 if mobile else 9.5)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: num(x, 2) if abs(x) > 1e-9 else "0"))
        ax.set_xticks([-.05, 0, .05])
        if (mobile and j % 2 == 0) or (not mobile and j == 0):
            ax.set_yticks(range(3), [ALB_SHORT[a] for a in albums], fontsize=10 if not mobile else 9.5, color=INK)
        else:
            ax.set_yticks(range(3), [""] * 3)
    save(fig, "ejes-embedding" + ("-mobile" if mobile else ""))
    return {"min_p": min(ps), "n_tests": ntest, "means": {k: er[f"rel_{k}"]["means"] for k, _ in AXES}}


# ---------------------------------------------------------------- 8. novelty vs position
def fig_novelty(mobile=False):
    tv = load(AG / "literary/out/turns_vs_novelty.json"); tb = load(AG / "skeptic/out/turns_baselines.json")
    songs = {k: v for k, v in tv.items() if k != "_summary"}
    xs, ys, px, py, fx, fy = [], [], [], [], [], []
    for v in songs.values():
        c = sorted(v["novelty"], key=int)
        for i, s in enumerate(c):
            x = i / (len(c) - 1); xs.append(x); ys.append(v["novelty"][s])
            if s == str(v["predicted"]): px.append(x); py.append(v["novelty"][s])
            if i == 0: fx.append(x); fy.append(v["novelty"][s])
    r = spearmanr(xs, ys)
    W, H = (5.5, 9.6) if mobile else (12, 7.0)
    fig = plt.figure(figsize=(W, H))
    top = head(fig, "La novedad cae a medida que avanza la canción",
               f"12 canciones · {len(xs)} estrofas candidatas · ρ de Spearman = {num(r[0])} (p = {num(r[1], 4)})", mobile)
    bot = foot(fig, "Novedad: 1 − coseno entre la estrofa y la media de las estrofas únicas anteriores de la misma canción "
              "(embeddings OpenAI). Candidatas: estrofas únicas desde la segunda, con ≥ 3 palabras de contenido. Como la novedad "
              f"baja con la posición, elegir siempre la primera candidata ({num(tb['always_candidate_1'])}) supera a la lectura "
              f"({num(tb['observed'])}). Contra un nulo que conserva posiciones relativas, la lectura da p = "
              f"{num(tb['p_position_shuffle'], 3)}.", mobile)
    if mobile:
        ax = fig.add_axes([.15, bot + 2.55 / H, .79, top - bot - 2.85 / H])
    else:
        ax = fig.add_axes([.07, bot + .75 / H, .58, top - bot - .95 / H])
    ax.scatter(xs, ys, s=24, color=GREY, alpha=.7, edgecolor="none", zorder=2, label="estrofa candidata")
    ax.scatter(fx, fy, s=70, facecolor="none", edgecolor=CONTRAST, linewidth=1.6, zorder=3, label="primera candidata (predictor ingenuo)")
    ax.scatter(px, py, s=60, color=ACCENT, edgecolor=PAPER, linewidth=1, zorder=4, marker="D", label="giro predicho por la lectura")
    # binned medians
    bins = np.linspace(0, 1, 6); xa, ya = np.array(xs), np.array(ys)
    mids = [(bins[i] + bins[i + 1]) / 2 for i in range(5)]
    med = [np.median(ya[(xa >= bins[i]) & ((xa < bins[i + 1]) | (i == 4))]) for i in range(5)]
    ax.plot(mids, med, color=INK, lw=2, zorder=5, label="mediana por quintil de posición")
    ax.set_xlabel("posición relativa (0 = primera candidata, 1 = última)" if mobile else "posición relativa entre las candidatas (0 = primera, 1 = última)")
    ax.set_ylabel("novedad (1 − coseno con las estrofas previas)" if not mobile else "novedad del embedding")
    ax.set_xticks([0, .25, .5, .75, 1], ["0", "0,25", "0,5", "0,75", "1"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: num(x, 1)))
    style_ax(ax, "y")
    if mobile:
        ax.legend(loc="upper left", bbox_to_anchor=(-.14, -.13), fontsize=9.3, ncol=1, labelspacing=.35)
    else:
        ax.legend(loc="upper left", bbox_to_anchor=(1.03, 1.0), fontsize=10.5, labelspacing=.8)
        y0 = .45
    rows = [("lectura (giros predichos)", tb["observed"]), ("siempre la primera candidata", tb["always_candidate_1"]),
            ("siempre la segunda candidata", tb["always_candidate_2"]), ("azar", .5)]
    txt = "Percentil medio de novedad del candidato elegido (0 = el más novedoso):\n" + \
          "\n".join(f"{name}: {num(val)}" for name, val in rows)
    if mobile:
        fig.text(.06, bot + 1.25 / H, wrap(txt.split("\n")[0], 52) + "\n" + "\n".join(txt.split("\n")[1:]), fontsize=9.5,
                 color=INK, va="top", linespacing=1.4)
    else:
        fig.text(.685, bot + 2.4 / H, wrap(txt.split("\n")[0], 40) + "\n" + "\n".join(txt.split("\n")[1:]), fontsize=10.5, color=INK,
                 va="top", linespacing=1.5)
    save(fig, "novedad-posicion" + ("-mobile" if mobile else ""))
    if abs(tv["_summary"]["mean_percentile_obs (0=top)"] - tb["observed"]) > .005:
        NOTES.append(f"turns: literary summary mean percentile {tv['_summary']['mean_percentile_obs (0=top)']} vs skeptic recomputed "
                     f"{tb['observed']:.3f} (different percentile definition)")
    return {"rho": r[0], "p": r[1], "n": len(xs)}


# ---------------------------------------------------------------- QA
def check_svgs():
    import xml.etree.ElementTree as ET
    bad = []
    for f in sorted(OUT.glob("*.svg")):
        ET.parse(f)
        s = f.read_text().lower()
        for pat in ("#ffffff", "fill: white", "fill:white", 'fill="white"', "#fff;", '"#fff"'):
            if pat in s: bad.append((f.name, pat))
    return bad


if __name__ == "__main__":
    import sys
    only = set(sys.argv[1:])  # optional subset: widyr dentro qq ssm tempo ejes novedad mantel
    want = lambda k: not only or k in only
    summary = {}
    figs = [("widyr", fig_widyr), ("dentro", fig_within_across), ("qq", fig_qq), ("ssm", fig_ssm),
            ("tempo", fig_tempo), ("ejes", fig_axes), ("novedad", fig_novelty)]
    for mobile in (False, True):
        for k, f in figs:
            if want(k): summary[k] = f(mobile)
    if want("mantel"):
        res = mantel_nulls()
        for mobile in (False, True):
            summary["mantel"] = fig_mantel(res, mobile)
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    print("NOTES:", *sorted(set(NOTES)), sep="\n  ")
    print("SVG issues:", check_svgs())
