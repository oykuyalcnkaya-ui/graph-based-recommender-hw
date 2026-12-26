"""Figures of the report, drawn from the files in runs/."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
INK, GREY, ACCENT, LIGHT = "#222222", "#8a8f98", "#1f5fa8", "#e8eef6"
_fonts = {f.name for f in font_manager.fontManager.ttflist}
_serif = next(f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if f in _fonts)
plt.rcParams.update({"font.family": _serif, "font.size": 9, "axes.edgecolor": GREY,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK})
W = 3.4


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=300)
    plt.close(fig)


def pipeline():
    fig = plt.figure(figsize=(W, 2.95))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 100), ylim=(0, 87))
    ax.axis("off")

    def box(x, y, w, h, title, text, fill="white", edge=GREY):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fill, ec=edge, lw=0.9))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", weight="bold", fontsize=8.6)
        ax.text(x + w / 2, y + h - 7.2, text, ha="center", va="top", fontsize=7.8, linespacing=1.15)

    arrow = lambda a, b: ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, shrinkA=0, shrinkB=0))
    box(1, 66, 47, 20, "Artwork tower", "ID and text vectors of its linked\ncards, averaged per card type", LIGHT, ACCENT)
    box(52, 66, 47, 20, "Card tower", "ID vector, text, card type,\nnumber of linked artworks", LIGHT, ACCENT)
    box(16, 45, 68, 14, "Stage 1: dot product", "200 of 1,526 cards", LIGHT, ACCENT)
    box(6, 19, 88, 19, "Stage 2: boosted trees", "two-tower score, project model, text, graph closeness,\nlink and depth, card type, popularity", LIGHT, ACCENT)
    box(26, 1, 48, 11.5, "Ten cards", "")
    ax.text(50, 4, "ordered by predicted clicks", ha="center", fontsize=7.8)
    for x in (24.5, 75.5):
        arrow((x, 66), (x, 59.3))
    arrow((50, 45), (50, 38.3))
    arrow((50, 19), (50, 12.8))
    save(fig, "fig1_pipeline")


def results():
    t = pd.read_csv(RUNS / "results.csv").set_index("method")
    names = {"Main": "Main model", "Project model, 23 December": "Project model", "RP3beta": "RP3β", "EASE": "EASEᴿ", "ItemKNN": "ItemKNN",
             "MF, graded targets": "Matrix factorization", "RecentPopular": "RecentPopular", "MostPopular": "MostPopular", "LightGCN": "LightGCN"}
    fig, ax = plt.subplots(figsize=(W, 2.35), layout="constrained")
    for i, (k, label) in enumerate(names.items()):
        r, c = t.loc[k], ACCENT if k == "Main" else GREY
        ax.plot([r.ci_low, r.ci_high], [-i, -i], color=c, lw=2)
        ax.plot(r.ndcg, -i, "o", color=c, ms=5)
        ax.text(r.ci_high + 0.012, -i, f"{r.ndcg:.3f}", va="center", fontsize=8, color=INK)
    ax.set(yticks=[-i for i in range(len(names))], yticklabels=list(names.values()), xlabel="NDCG@10 with 95% interval", xlim=(0.5, 0.96))
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e3e5e8", lw=0.6)
    ax.set_axisbelow(True)
    save(fig, "fig2_results")


def graph():
    d, g = pd.read_csv(RUNS / "depth.csv"), pd.read_csv(RUNS / "graph_groups.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 1.9), layout="constrained", width_ratios=[1, 1.25])
    a.plot(d.layers, d.iloc[:, 1:].mean(axis=1), "-o", color=ACCENT, ms=4, lw=1.4)
    a.set(xlabel="LightGCN layers", ylabel="NDCG@10", xticks=d.layers, ylim=(0.53, 0.57), title="Depth")
    x = range(len(g))
    for col, label, c, dy in (("Main", "Main", ACCENT, 0), ("RP3beta", "RP3β", INK, 0.012), ("ItemKNN", "ItemKNN", GREY, -0.004), ("LightGCN", "LightGCN", "#b5651d", -0.014)):
        b.plot(x, g[col], "-o", color=c, ms=3.5, lw=1.3)
        b.text(2.12, g[col].iloc[-1] + dy, label, color=c, va="center", fontsize=8)
    b.set(xticks=list(x), xticklabels=[s.replace(" cards", "") for s in g.group], xlabel="linked cards", xlim=(-0.15, 3.3), ylim=(0.45, 0.92), title="Artwork size")
    for ax in (a, b):
        ax.title.set_size(9)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="#e3e5e8", lw=0.6)
    save(fig, "fig3_graph")


if __name__ == "__main__":
    pipeline()
    results()
    graph()
