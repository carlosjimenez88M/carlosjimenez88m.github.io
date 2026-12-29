"""Render publication figures from privacy-safe derived study artifacts."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DEST = ROOT / "static/img/motif-arcs"
DEST.mkdir(parents=True, exist_ok=True)

INK = "#17212B"
MUTED = "#617184"
GRID = "#E4EAF0"
PAPER = "#FBFCFE"
ALBUM = {
    "beatles1964": "#D19042",
    "beatles1969": "#2D8A85",
    "metallica1986": "#6859A5",
    "maluma2019": "#D3667D",
}
ARC = {
    "repetition": "#D4A63F",
    "qualification": "#328E8A",
    "contrast": "#6B70C8",
    "turn": "#D76543",
    "unresolved": "#A94D63",
    "not_an_argument": "#8593A5",
}
POLICY = {"bm25": "#5B738E", "dense": "#287C86", "ordered_rag": "#D47B46"}


def read(p):
    return json.loads(p.read_text())


def save(fig, name, *, tight=True):
    (DEST / name).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(DEST / name, format="svg", bbox_inches="tight" if tight else None,
                facecolor="white", metadata={"Creator": "Motif arcs study"})
    # Browsers may not have Matplotlib's bundled DejaVu face installed.
    # Keep selectable SVG text with an explicit portable sans-serif fallback.
    svg = DEST / name
    svg.write_text(svg.read_text().replace("font-family: 'DejaVu Sans'", "font-family: 'DejaVu Sans', Arial, sans-serif"))
    preview = Path("/private/tmp/motif-arcs-preview")
    preview.mkdir(parents=True, exist_ok=True)
    (preview / name.replace(".svg", ".png")).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview / name.replace(".svg", ".png"), format="png", dpi=110,
                bbox_inches="tight" if tight else None, facecolor="white")
    plt.close(fig)


def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 13,
        "axes.labelsize": 9, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
        "axes.linewidth": 0.8, "axes.facecolor": "white", "figure.facecolor": "white",
        "savefig.facecolor": "white", "svg.fonttype": "none",
    })


def track_arcs():
    rows = read(RESULTS / "track-plot-data.json")
    albums = read(HERE / "albums.json")
    fig, axes = plt.subplots(4, 1, figsize=(17, 12.2), constrained_layout=False)
    fig.suptitle("A song-level annotation is not an album plot", x=.07, y=.99, ha="left",
                 fontsize=20, weight="bold", color=INK)
    fig.text(.07, .958,
             "Each marker is one provider’s proposed internal arc label for a track; disagreement stays visible.",
             ha="left", color=MUTED, fontsize=10)
    for ax, album in zip(axes, albums):
        tracks = sorted([r for r in rows if r["album_id"] == album["id"]], key=lambda r: r["position"])
        n = len(tracks)
        ax.set_xlim(.5, n + .5); ax.set_ylim(-.55, 1.55)
        ax.set_yticks([1, 0], ["OpenAI", "Anthropic"])
        labels = [f"{r['position']:02d}  {r['title'] if len(r['title']) <= 22 else r['title'][:19] + '…'}"
                  for r in tracks]
        ax.set_xticks([r["position"] for r in tracks], labels,
                      rotation=48, ha="right", fontsize=6.5)
        ax.tick_params(axis="x", pad=4, length=0)
        ax.tick_params(axis="y", length=0, labelsize=8)
        ax.grid(axis="x", color=GRID, linewidth=.65)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_title(f"{album['artist']} · {album['title']} · {album['year']}", loc="left",
                     pad=9, fontsize=11, weight="bold")
        for r in tracks:
            x = r["position"]
            if r["is_instrumental"]:
                ax.axvspan(x - .42, x + .42, color="#F1F3F5", zorder=0, hatch="///", alpha=.8)
                ax.text(x, .50, "instrumental", rotation=90, ha="center", va="center",
                        fontsize=6.5, color=MUTED)
                continue
            for provider, y, marker in (("openai", 1, "o"), ("anthropic", 0, "s")):
                ann = r.get(provider)
                arc = ann.get("arc") if ann else None
                color = ARC.get(arc, "#CED5DD")
                ax.scatter([x], [y], s=62, marker=marker, color=color,
                           edgecolors="white", linewidths=1.0, zorder=3)
                if not arc:
                    ax.scatter([x], [y], s=68, marker="x", color="#667789", linewidths=1.4, zorder=4)
    legend_handles = [plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=c,
                                 markeredgecolor="white", markersize=8, label=label.replace("_", " "))
                      for label, c in ARC.items()]
    legend_handles += [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#718096", markersize=6, label="OpenAI"),
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor="#718096", markersize=6, label="Anthropic"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=8, frameon=False,
               bbox_to_anchor=(.52, .005), fontsize=8)
    fig.subplots_adjust(left=.11, right=.99, top=.93, bottom=.23, hspace=1.05)
    save(fig, "song-internal-arcs.svg")


def embedding_map():
    data = read(RESULTS / "embedding-coordinates.json")
    albums = read(HERE / "albums.json")
    rows = data["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.2))
    fig.suptitle("Two embedding sizes, one corpus", x=.07, y=.99, ha="left",
                 fontsize=20, weight="bold", color=INK)
    fig.text(.07, .945,
             "UMAP projects 363 unique lyric blocks from 1,024 dimensions; repeated blocks occupy the same point.",
             ha="left", color=MUTED, fontsize=10)
    for ax, model in zip(axes, ("small", "large")):
        for album in albums:
            rr = [r for r in rows if r["album_id"] == album["id"]]
            ax.scatter([r[model + "_x"] for r in rr], [r[model + "_y"] for r in rr],
                       s=19, color=ALBUM[album["id"]], alpha=.58, linewidths=0,
                       label=f"{album['artist']} · {album['year']}")
            x = np.mean([r[model + "_x"] for r in rr]); y = np.mean([r[model + "_y"] for r in rr])
            ax.scatter([x], [y], s=120, marker="*", color=ALBUM[album["id"]],
                       edgecolor="white", linewidth=.8, zorder=5)
        ax.set_title("text-embedding-3-" + model, fontsize=12, weight="bold", loc="left")
        ax.set_xlabel("UMAP coordinate 1 · no direct semantic unit")
        ax.set_ylabel("UMAP coordinate 2 · no direct semantic unit")
        ax.grid(color=GRID, linewidth=.6)
        ax.set_facecolor(PAPER)
        ax.legend(frameon=False, fontsize=8, loc="best")
        ax.text(.015, .015, "★ album centroid", transform=ax.transAxes, fontsize=8, color=MUTED)
    fig.text(.07, .025,
             "Each panel is fitted separately. Relative position, cluster area, and distance between panels are not comparable.",
             color=MUTED, fontsize=9)
    fig.subplots_adjust(left=.07, right=.99, top=.88, bottom=.13, wspace=.18)
    save(fig, "embedding-umap.svg")


def pca_variance():
    data = read(RESULTS / "analysis.json")["embeddings"]
    labels = ["PC 1", "PCs 1–2", "PCs 1–3", "PCs 1–10"]
    keys = ["pc1", "first_2_cumulative", "first_3_cumulative", "first_10_cumulative"]
    xs = np.arange(len(labels)); width = .34
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    fig.suptitle("A 2-D view compresses most of the variation away", x=.08, y=.98,
                 ha="left", fontsize=18, weight="bold")
    fig.text(.08, .91, "Explained variance after PCA of the normalized 1,024-dimensional vectors.",
             color=MUTED, fontsize=10)
    for off, model, color in ((-.18, "small", "#2D8A85"), (.18, "large", "#6859A5")):
        vals = [100 * data[model][k] for k in keys]
        bars = ax.bar(xs + off, vals, width=.34, color=color, label="text-embedding-3-" + model,
                      edgecolor="white", linewidth=.8)
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8, color=INK)
    ax.set_xticks(xs, labels)
    ax.set_ylabel("Cumulative variance explained")
    ax.set_ylim(0, 42)
    ax.grid(axis="y", color=GRID, linewidth=.7); ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.text(.08, .035, "UMAP is useful for inspecting neighborhoods, not for preserving global variance.",
             fontsize=9, color=MUTED)
    fig.subplots_adjust(left=.08, right=.98, top=.84, bottom=.16)
    save(fig, "pca-variance.svg")


def anchor_neighbors():
    data = read(RESULTS / "analysis.json")["embeddings"]["anchor_neighbors"]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.4), sharex=True)
    fig.suptitle("A Hard Day’s Night meets Abbey Road in one shared neighbor", x=.07, y=.99,
                 ha="left", fontsize=18, weight="bold")
    fig.text(.07, .94,
             "Normalized mean of four anchor vectors → highest-scoring block per Abbey Road track (not a track-average cosine).",
             color=MUTED, fontsize=9.5)
    for ax, model, color in ((axes[0], "small", "#2D8A85"), (axes[1], "large", "#6859A5")):
        items = list(reversed(data[model]["beatles1969"]))
        labels = [f"{x['position']:02d}  {x['title']}" for x in items]
        vals = [x["similarity"] for x in items]
        colors = ["#D19042" if x["title"] == "Something" else color for x in items]
        bars = ax.barh(np.arange(len(items)), vals, color=colors, height=.62)
        ax.set_yticks(np.arange(len(items)), labels, fontsize=8)
        ax.set_xlim(0,.72); ax.set_xlabel("Cosine similarity to anchor blocks")
        ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
        ax.set_title("text-embedding-3-"+model, loc="left", fontsize=11, weight="bold")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], padding=3, fontsize=8)
    fig.text(.07,.035,
             "Something ranks first under both embeddings. Similarity suggests a comparison; it does not establish a shared voice or narrative continuation.",
             color=MUTED, fontsize=8.6)
    fig.subplots_adjust(left=.10,right=.99,top=.82,bottom=.16,wspace=.28)
    save(fig,"and-i-love-her-neighbors.svg")


def provider_audit():
    a = read(RESULTS / "analysis.json")
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), gridspec_kw={"width_ratios": [1, 1.2]})
    fig.suptitle("Agreement depends on what we ask the model to preserve", x=.07, y=.99,
                 ha="left", fontsize=19, weight="bold")
    fig.text(.07, .90, "Exact agreement between two providers is a stability check, not a truth score.",
             color=MUTED, fontsize=10)
    ax = axes[0]
    fields = [("arc", "Song-internal arc"), ("voice", "Voice label"), ("stance", "Stance label")]
    vals = [100 * a["provider_agreement"][k]["rate"] for k, _ in fields]
    bars = ax.barh([name for _, name in fields], vals, color=["#328E8A", "#6B70C8", "#D76543"], height=.55)
    ax.bar_label(bars, labels=[f"{a['provider_agreement'][k]['agree']}/{a['provider_agreement'][k]['n_songs']}  ·  {100*a['provider_agreement'][k]['rate']:.0f}%"
                               for k, _ in fields], padding=5, fontsize=9)
    ax.set_xlim(0, 120); ax.set_xlabel("Exact label agreement")
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title("Per-song annotations", loc="left", fontsize=11, weight="bold")
    ax = axes[1]
    providers = ["openai", "anthropic"]
    nums = [a["rag"]["provider_results"][p]["parseable"] for p in providers]
    xx = np.arange(2)
    bars = ax.bar(xx, nums, width=.48, color=["#2D8A85", "#D19042"], edgecolor="white")
    ax.bar_label(bars, labels=[f"{n}/24" for n in nums], padding=4, fontsize=10)
    ax.set_xticks(xx, ["OpenAI\nGPT-5.4 mini", "Anthropic\nClaude Haiku 4.5"])
    ax.set_ylim(0, 28); ax.set_ylabel("Parseable cross-album answers")
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title("Cross-track RAG answers", loc="left", fontsize=11, weight="bold")
    ax.text(.5, 21.6, "Among 11 paired valid outputs:\n3/11 relation labels agree",
            ha="center", va="center", fontsize=9, color=INK,
            bbox={"boxstyle": "round,pad=.5", "fc": "#F3F6F9", "ec": "none"})
    fig.text(.07, .035,
             "Anthropic produced 11/24 parseable answers; all 13 parse failures stopped at the 250-token cap. OpenAI: 24/24.",
             color=MUTED, fontsize=9)
    fig.subplots_adjust(left=.12, right=.98, top=.80, bottom=.19, wspace=.48)
    save(fig, "provider-agreement.svg")


def retrieval_map():
    albums = read(HERE / "albums.json")
    rows = read(RESULTS / "rag.json")
    blocks = {x["block_id"]: x for x in read(RESULTS / "blocks.json")}
    # Retrieval contexts are common to both answer providers; collapse that duplicate.
    contexts = {}
    for r in rows:
        contexts.setdefault((r["album_id"], r["question_id"], r["policy"]), r)
    fig, axes = plt.subplots(4, 1, figsize=(16, 10.7))
    fig.suptitle("A retrieval trace shows what the answer could see", x=.07, y=.99,
                 ha="left", fontsize=19, weight="bold")
    fig.text(.07, .955,
             "Each dot marks a song with at least one exposed six-line block; position follows the original album order.",
             color=MUTED, fontsize=9.5)
    qname = {"motif_change": "motif change", "single_voice_counterevidence": "counterevidence"}
    policies = ["bm25", "dense", "ordered_rag"]
    ylabels = [f"{qname[q]} · {p}" for q in qname for p in policies]
    for ax, album in zip(axes, albums):
        tracks = [x for x in read(RESULTS / "songs.json") if x["album_id"] == album["id"]]
        n = len(tracks)
        ax.set_xlim(.5, n+.5); ax.set_ylim(-.65, 5.65)
        ax.set_yticks(range(6), ylabels, fontsize=7)
        ax.set_xticks(range(1, n+1), [str(i) for i in range(1,n+1)], fontsize=7)
        ax.grid(axis="x", color=GRID, linewidth=.65); ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0)
        ax.set_title(f"{album['artist']} · {album['title']} · {album['year']}", loc="left",
                     fontsize=10, weight="bold", pad=5)
        y = 5
        for q in qname:
            for p in policies:
                r = contexts[(album["id"], q, p)]
                pos = sorted({blocks[x]["position"] for x in r.get("exposure_ids", []) if x in blocks})
                ax.scatter(pos, [y] * len(pos), s=26, marker="o", color=POLICY[p],
                           edgecolor="white", linewidth=.5, zorder=3)
                y -= 1
        if album["id"] == "beatles1964":
            ax.axvline(5, color="#8E5F20", lw=1.6, alpha=.8, zorder=1)
    handles = [plt.Line2D([0],[0],marker="o",color="none",markerfacecolor=POLICY[p],
                          markeredgecolor="white",markersize=7,label=p.replace("_"," ")) for p in policies]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=3,
               bbox_to_anchor=(.55, .005), fontsize=8)
    fig.text(.07, .028,
             "Vertical line marks And I Love Her (#5). Ordered RAG checks album endpoints; endpoint coverage is not proof of motif relevance.",
             color=MUTED, fontsize=8.5)
    fig.subplots_adjust(left=.19, right=.99, top=.91, bottom=.12, hspace=.6)
    save(fig, "retrieval-exposure-map.svg")


def candidate_arcs():
    albums = read(HERE / "albums.json")
    edges = read(RESULTS / "rag-edge-data.json")
    fig, axes = plt.subplots(4, 1, figsize=(15.5, 9.8))
    fig.suptitle("RAG proposes cross-track links; the links remain hypotheses", x=.07, y=.99,
                 ha="left", fontsize=19, weight="bold")
    fig.text(.07, .955,
             "Edges connect the earliest and latest cited track positions within a generated claim; they do not measure confidence.",
             color=MUTED, fontsize=9.5)
    relation_colors = {"repetition":"#D4A63F", "qualification":"#328E8A", "contrast":"#6B70C8",
                       "turn":"#D76543", "unresolved":"#A94D63", "insufficient":"#8593A5",
                       "contradiction":"#252F3B"}
    for ax, album in zip(axes, albums):
        tracks = [x for x in read(RESULTS / "songs.json") if x["album_id"] == album["id"]]
        n = len(tracks)
        subset = [e for e in edges if e["album_id"] == album["id"] and e["start"] != e["end"]]
        ax.set_xlim(.5,n+.5); ax.set_ylim(-.55, max(3.2,n*.35))
        ax.set_xticks(range(1,n+1),[str(i) for i in range(1,n+1)],fontsize=7)
        ax.set_yticks([]); ax.grid(axis="x", color=GRID, linewidth=.6); ax.set_axisbelow(True)
        for side in ("top","right","left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_title(f"{album['artist']} · {album['title']} · {album['year']} · {len(subset)} candidate claims",
                     loc="left",fontsize=10,weight="bold",pad=5)
        grouped = Counter((e["start"],e["end"],e["provider"],e["relation"]) for e in subset)
        for (start,end,provider,relation), count in grouped.items():
            height = 0.42 + (end-start)*0.17
            color = relation_colors.get(relation,"#8593A5")
            path = MplPath([(start, .02), ((start+end)/2, height), (end, .02)],
                           [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3])
            arrow = FancyArrowPatch(path=path, arrowstyle="-|>",
                                    mutation_scale=7, linewidth=.75+count*.4,
                                    linestyle="solid" if provider=="openai" else "dashed",
                                    color=color, alpha=.72)
            ax.add_patch(arrow)
        ax.plot([1,n],[0,0],color="#AAB6C2",lw=.8,zorder=1)
        ax.scatter(range(1,n+1),[0]*n,s=15,color="#34465A",zorder=2)
        if album["id"] == "beatles1964":
            ax.axvline(5, color="#8E5F20", lw=1.2, alpha=.8)
    rel_handles = [plt.Line2D([0],[0],color=c,lw=2,label=k) for k,c in relation_colors.items() if k!="contradiction"]
    rel_handles += [plt.Line2D([0],[0],color="#536273",lw=1.4,ls="-",label="OpenAI"),
                    plt.Line2D([0],[0],color="#536273",lw=1.4,ls="--",label="Anthropic")]
    fig.legend(handles=rel_handles,ncol=8,frameon=False,loc="lower center",bbox_to_anchor=(.55,.005),fontsize=7.5)
    fig.text(.07,.028,"Repeated edges reflect multiple generated conditions. The two tested questions and model answers provide no gold arc labels.",
             color=MUTED,fontsize=8.5)
    fig.subplots_adjust(left=.08,right=.99,top=.91,bottom=.12,hspace=.62)
    save(fig,"candidate-rag-arcs.svg")


def langgraph_flow():
    fig, ax = plt.subplots(figsize=(14, 5.4))
    ax.set_xlim(0,14); ax.set_ylim(0,5.4); ax.axis("off")
    fig.suptitle("The LangGraph process under test", x=.07, y=.98, ha="left", fontsize=19, weight="bold")
    fig.text(.07,.90,"A bounded retrieval workflow with one conditional expansion, not an open-ended agent.",color=MUTED,fontsize=10)
    boxes = [
        (0.3,2.55,2.2,1.3,"Ordered lyric blocks","Private, source-addressed\nby song and block", "#EEF3F8"),
        (3.05,2.55,2.1,1.3,"Retrieve","BM25, dense, or\nordered hybrid", "#EAF4F3"),
        (5.7,2.55,2.1,1.3,"Check endpoints","Did first and last\ntrack positions survive?", "#FFF4E8"),
        (8.35,2.55,2.15,1.3,"Expand once","Add missing endpoint\nand nearby blocks", "#FFF0E8"),
        (11.05,2.55,2.45,1.3,"Generate answer","Cite exposed blocks;\nretain uncertainty", "#F1EFFA"),
    ]
    for x,y,w,h,title,desc,fc in boxes:
        patch=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.08,rounding_size=.12",fc=fc,ec="#CBD5DF",lw=1.1)
        ax.add_patch(patch)
        ax.text(x+w/2,y+h*.66,title,ha="center",va="center",fontsize=10,weight="bold",color=INK)
        ax.text(x+w/2,y+h*.30,desc,ha="center",va="center",fontsize=8,color=MUTED)
    for i in range(len(boxes)-1):
        x1=boxes[i][0]+boxes[i][2];x2=boxes[i+1][0]
        ax.add_patch(FancyArrowPatch((x1+.06,3.2),(x2-.06,3.2),arrowstyle="-|>",mutation_scale=12,color="#66788A",lw=1.2))
    ax.text(7.85,4.08,"if either album endpoint is missing",ha="center",fontsize=8,color="#A35D32")
    ax.text(6.75,1.65,"Answer evaluation remains outside the graph: schema, source address, attribution, order, and claim support.",
            ha="center",fontsize=9,color=INK,bbox={"boxstyle":"round,pad=.45","fc":"#F4F7FA","ec":"none"})
    ax.add_patch(FancyArrowPatch((12.3,2.45),(9.2,1.95),connectionstyle="arc3,rad=-.24",arrowstyle="-|>",
                                 mutation_scale=10,color="#8695A5",lw=1.0,linestyle="dashed"))
    ax.text(.3,.45,"Embedding vectors support ranking; they do not decide whether a cited relationship is narratively defensible.",
            fontsize=9,color=MUTED)
    fig.subplots_adjust(left=.02,right=.98,top=.85,bottom=.04)
    save(fig,"langgraph-rag-workflow.svg")


def embedding_rag_diagram():
    fig, ax = plt.subplots(figsize=(14.5,6.0))
    ax.set_xlim(0,15);ax.set_ylim(0,6);ax.axis("off")
    fig.suptitle("From semantic proximity to a defensible reading",x=.07,y=.98,ha="left",fontsize=19,weight="bold")
    fig.text(.07,.90,"Embeddings find candidate passages; order and attributed evidence determine what can be claimed.",color=MUTED,fontsize=10)
    nodes=[
        (.35,3.15,2.0,1.35,"1 · Lyric blocks","Ordered, repeated\npassages stay addressable","#EEF3F8"),
        (2.85,3.15,2.0,1.35,"2 · Embeddings","Cosine similarity ranks\npossible evidence","#E7F2F0"),
        (5.35,3.15,2.0,1.35,"3 · Retrieval","Lexical or dense;\nthen bounded expansion","#FFF4E8"),
        (7.85,3.15,2.0,1.35,"4 · Chronology","Restore album order;\nkeep voice boundaries","#F2EFFA"),
        (10.35,3.15,2.0,1.35,"5 · Arc hypothesis","Repetition, contrast,\nturn, or unresolved","#FAEEEF"),
        (12.65,3.15,2.0,1.35,"6 · Audit","Check cited text,\nrole, and sequence","#EEF4EA"),
    ]
    for x,y,w,h,title,desc,fc in nodes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.08,rounding_size=.10",fc=fc,ec="#CBD5DF",lw=1))
        ax.text(x+w/2,y+h*.67,title,ha="center",va="center",fontsize=9.5,weight="bold",color=INK)
        ax.text(x+w/2,y+h*.30,desc,ha="center",va="center",fontsize=7.5,color=MUTED)
    for i in range(len(nodes)-1):
        x=nodes[i][0]+nodes[i][2]; nx=nodes[i+1][0]
        ax.add_patch(FancyArrowPatch((x+.04,3.82),(nx-.04,3.82),arrowstyle="-|>",mutation_scale=10,color="#66788A",lw=1.0))
    ax.add_patch(FancyArrowPatch((3.8,3.05),(3.8,1.70),connectionstyle="arc3,rad=.1",arrowstyle="-|>",
                                 mutation_scale=10,color="#73889B",lw=1.0,linestyle="dashed"))
    ax.text(3.8,1.42,"UMAP / PCA: inspect geometry",ha="center",fontsize=9,weight="bold",color=INK)
    ax.text(3.8,1.06,"A projection is not an argument map.",ha="center",fontsize=8,color=MUTED)
    ax.add_patch(FancyArrowPatch((11.25,3.05),(11.25,1.70),connectionstyle="arc3,rad=-.1",arrowstyle="-|>",
                                 mutation_scale=10,color="#73889B",lw=1.0,linestyle="dashed"))
    ax.text(11.25,1.42,"Candidate links",ha="center",fontsize=9,weight="bold",color=INK)
    ax.text(11.25,1.06,"A model proposal needs source-level review.",ha="center",fontsize=8,color=MUTED)
    ax.text(.35,.27,"The experiment measures retrieval exposure and response stability; it does not turn semantic similarity into literary truth.",
            fontsize=8.8,color=MUTED)
    fig.subplots_adjust(left=.02,right=.98,top=.84,bottom=.04)
    save(fig,"embeddings-to-rag.svg")


def main():
    set_style()
    track_arcs(); embedding_map(); pca_variance(); anchor_neighbors(); provider_audit()
    retrieval_map(); candidate_arcs(); langgraph_flow(); embedding_rag_diagram()
    print("Rendered:", ", ".join(p.name for p in sorted(DEST.glob("*.svg"))))


if __name__ == "__main__":
    main()
