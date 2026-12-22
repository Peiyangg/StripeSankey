"""
Supplementary Figures S8, S10 and S13 -- the HRD consensus clusters described
by their taxa, followed through the sweep, and set against the season.

    S8   hrd_lefse_markers          LEfSe markers of each consensus cluster,
                                    top 6 by LDA score
    S10  hrd_small_multiples        one StripeSankey per cluster, that cluster
                                    traced through k = 3..13, in a 2 x 4 grid
    S13  hrd_metasankey_stage       the StripeSankey over every k, cut by stage

The clusters are this example's ``consensus.json`` (C1..C8, the old C0..C7
sample for sample) and their colours ``coherent_cluster_palette``, as in every
other figure of the paper -- including S8, whose earlier version used plotly's
default colours.

S8 reads the table ``lefse_clusters.R`` writes; run that first::

    Rscript scripts/lefse_clusters.R

S10 and S13 are widgets, photographed with headless Chrome
(``figure_helpers.photograph``). Each S10 panel is the figure after a click on
that cluster's leaf in the legend tree -- what a reader does to trace it. S13
labels the stages by their sampling times as well (``T1–T2 · ES``); the
widget gives categories its colours in sorted order, and these labels keep the
earlier figure's: early blue, transitional orange, late red.

    python scripts/make_supplementary_s8_s10_s13.py [output folder]

The output folder defaults to ``example/microbiome/figures``.
"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

import stripesankey as ss
from figure_helpers import BASE, FIGURES, HERE, META, consensus_labels, photograph

LEFSE = HERE / "lefse" / "lefse_clusters_one-against-all.csv"
TOP_N = 6                          # S8: markers per cluster
K_S10 = [3, 4, 5, 7, 8, 9, 10, 11, 13]
WIDGET_HEIGHT = 6                  # S10, S13: figsize height, x100 px; width is 1200 px
GUTTER = 40                        # S10: px between panels in the grid
# S13: the stage as the paper names it, with the sampling times it spans
STAGE = {0: "T1–T2 · ES", 1: "T3 · TS", 2: "T4–T5 · LS"}

SURFACE = "#ffffff"
INK, INK_MUTED = "#1a1a1a", "#6b6b6b"
GRID = "#e4e4e4"


# ---- S8 -------------------------------------------------------------------

def lefse_markers(palette: dict, out: Path):
    if not LEFSE.exists():
        raise SystemExit(f"no {LEFSE.name}: run  Rscript scripts/lefse_clusters.R  first")
    res = pd.read_csv(LEFSE)
    res["c"] = res.cluster.str.removeprefix("C").astype(int)
    unknown = set(res.c) - set(palette)
    if unknown:
        raise SystemExit(f"{LEFSE.name} has clusters {sorted(unknown)} that "
                         "consensus.json does not: rerun lefse_clusters.R")
    top = (res.sort_values(["c", "lda_score"], ascending=[True, False])
              .groupby("c", group_keys=False).head(TOP_N))
    print("S8 -- markers per cluster (shown / found):")
    print(pd.DataFrame({"shown": top.groupby("c").size(),
                        "found": res.groupby("c").size()}).to_string(), "\n")

    # C1 at the top, each cluster's strongest marker first; a gap between blocks
    y, ys, blocks = 0.0, [], []
    for c, block in top.groupby("c", sort=True):
        start = y
        for _ in range(len(block)):
            ys.append(-y)
            y += 1
        blocks.append((c, -(start + y - 1) / 2))
        y += 0.7
    top = top.assign(y=ys)

    mpl.rcParams.update({"font.family": "serif", "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(7.6, 0.19 * len(top) + 1.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.barh(top.y, top.lda_score, height=0.72, color=[palette[c] for c in top.c],
            linewidth=0, zorder=2)
    xmax = float(top.lda_score.max())
    for xt in range(int(xmax) + 1):
        ax.axvline(xt, color=GRID, lw=0.8, zorder=0)
    # the cluster names the bars, not only its colour
    for c, yc in blocks:
        ax.text(xmax + 0.25, yc, f"C{c}", ha="left", va="center",
                fontsize=10, color=INK)

    ax.set_yticks(top.y)
    ax.set_yticklabels(top.feature, fontsize=7.5, color=INK)
    ax.set_ylim(min(ys) - 0.8, 0.8)
    ax.set_xlim(0, xmax + 0.8)
    ax.set_xticks(range(int(xmax) + 1))
    ax.tick_params(length=0)
    ax.tick_params(axis="x", labelsize=8.5, colors=INK_MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("LDA score (log10)", fontsize=9.5, color=INK_MUTED)
    # at the figure's left edge: the axes start only after the taxon names
    fig.suptitle(f"LEfSe markers of the consensus clusters — top {TOP_N} per cluster",
                 x=0.02, ha="left", fontsize=11.5, color=INK)

    fig.tight_layout(rect=(0, 0, 1, 0.985))
    path = out / "hrd_lefse_markers.svg"
    fig.savefig(path, format="svg", facecolor=SURFACE)
    fig.savefig(path.with_suffix(".png"), format="png", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path}  (+ .png)\n")


# ---- S10 ------------------------------------------------------------------

def small_multiples(palette: dict, out: Path):
    panels = out / "hrd_small_multiples"
    panels.mkdir(exist_ok=True)
    pngs = []
    for c in sorted(palette):
        widget = ss.stripesankey(BASE, k_list=K_S10, figsize=(3, WIDGET_HEIGHT))
        pngs.append(photograph(widget, panels / f"hrd_highlight_C{c}.html",
                               click_cluster=c))

    # C1 C2 / C3 C4 / ... -- two panels a row, as before
    tiles = [Image.open(p).convert("RGB") for p in pngs]
    w, h = tiles[0].size
    cols, rows = 2, -(-len(tiles) // 2)
    grid = Image.new("RGB", (cols * w + (cols - 1) * GUTTER,
                             rows * h + (rows - 1) * GUTTER), SURFACE)
    for i, t in enumerate(tiles):
        grid.paste(t, ((i % cols) * (w + GUTTER), (i // cols) * (h + GUTTER)))
    path = out / "hrd_small_multiples.png"
    grid.save(path, optimize=True)
    print(f"wrote {path}  ({grid.width} x {grid.height} px)\n")


# ---- S13 ------------------------------------------------------------------

def metasankey_stage(out: Path):
    md = pd.read_csv(META, index_col=0)
    md["stage"] = md.Stage.map(STAGE)
    if md.stage.isna().any():
        raise SystemExit(f"Stage values without a label: {sorted(set(md.Stage) - set(STAGE))}")
    print("S13 -- samples per stage:", md.stage.value_counts().sort_index().to_dict())
    ks = ss.load_consensus(BASE)["k_pooled"]
    widget = ss.metasankey(BASE, metadata_df=md, hover_field=["stage"], k_list=ks,
                           figsize=(3, WIDGET_HEIGHT))
    photograph(widget, out / "hrd_metasankey_stage.html")


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    _labels, palette = consensus_labels()
    lefse_markers(palette, out)
    small_multiples(palette, out)
    metasankey_stage(out)


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else FIGURES)
