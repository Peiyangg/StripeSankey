"""
Supplementary Figures S11 and S12 -- the HRD consensus clusters read against
sampling time and against the clinical diagnosis.

    S11  hrd_composition_by_time   consensus-cluster composition of each
                                   sampling time point (stacked columns)
    S12  hrd_diagnosis_pies        symptomatic share of each consensus
                                   cluster (small-multiple pies)

Ported from LDA4Microbiome_Workflow's ``make_hrd_composition_by_time.py`` and
``make_hrd_diagnosis_pies.py``. The figures are drawn the same way; what changed
is where the clusters come from. They are read from this example's
``consensus.json``, written by ``ss.sweep``, so they count from 1 like every
other StripeSankey figure: old C0..C7 are C1..C8 here, sample for sample.

Colour is ``coherent_cluster_palette`` over the same chance-corrected Q the
clusters were cut from, so a cluster has the same colour as in the StripeSankey,
its legend tree and the affinity heatmap (C1 the reddest, C8 the bluest).

S11 -- the *coverage* direction of Table 2: one column per sampling time, cut
into the clusters its samples belong to, columns summing to 100%. It answers
"what is T4 made of", not "where did C3's samples come from". The palette is a
hue ramp along the dendrogram, so the amber trio C2/C3/C4 are barely separable
as flat fills: every segment with room carries its own label, the segments are
split by a real 2px gap, and C2 and C4 are hatched.

S12 -- ``symptomatic`` is ``Diagnosis == 'infected'`` (72 of 289), Table 2's
``% infected``. The other slice is "not symptomatic", not "healthy": its 217
samples are 88 healthy + 93 intermediate + 36 pre-symptomatic, and collapsing
those into "healthy" makes C8 read as disease-free when 5 of its 7 samples are
pre-symptomatic ones from greenhouse 5. The run prints that breakdown.

    python scripts/make_supplementary_s11_s12.py [output folder]

The output folder defaults to ``example/microbiome/figures``. Each figure is
written as .svg and .png.
"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_helpers import FIGURES, META, consensus_labels

SURFACE = "#ffffff"
REST = "#e6e6e3"                  # S12's "not symptomatic" slice: neutral, recessive
INK, INK_MUTED = "#1a1a1a", "#6b6b6b"
GRID = "#e4e4e4"
BAR_W = 0.62                      # S11: leave the band's remainder as air
GAP_PX = 2.0                      # S11: the surface gap between stacked segments
# The amber trio C2/C3/C4 sit within dE 3 of each other: texture, not a new hue,
# so the figure keeps the lineage palette the other figures use.
HATCHES = {2: "///", 4: "..."}
NCOLS = 4                         # S12: pies per row
SYMPTOMATIC = "infected"          # the binary clinical call; Table 2's denominator


def darken(hex_colour: str, f: float = 0.55) -> str:
    """A darker step of the same hue -- the hatch keeps the cluster's identity."""
    r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % (int(r * f), int(g * f), int(b * f))


def ink_on(hex_colour: str) -> str:
    """Readable label ink for a fill -- the one place text may sit on colour."""
    r, g, b = (int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return "#ffffff" if 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] < 0.42 else "#1a1a1a"


def save(fig, path: Path):
    fig.savefig(path, format="svg", facecolor=SURFACE)
    fig.savefig(path.with_suffix(".png"), format="png", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path}  (+ .png)")


# ---- S11 ------------------------------------------------------------------

def composition_by_time(pct: pd.DataFrame, n: pd.Series, palette: dict, path: Path):
    """pct: cluster x time, columns summing to 100."""
    times = list(pct.columns)
    order = sorted(palette, reverse=True)          # C8 at the bottom -> C1 on top

    mpl.rcParams.update({"font.family": "serif", "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(7.9, 4.9), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ax.set_ylim(0, 100)
    ax.set_xlim(-0.6, len(times) - 0.4)
    fig.canvas.draw()
    # A real 2px gap in data units, not a stroke around the mark.
    gap = GAP_PX / ax.get_window_extent().height * 100

    for yt in (0, 25, 50, 75, 100):                # recessive, hairline, solid
        ax.axhline(yt, color=GRID, lw=0.8, zorder=0)

    for xi, t in enumerate(times):
        bottom = 0.0
        for c in order:
            h = float(pct.loc[c, t])
            if h <= 0:
                continue
            drawn = max(h - gap, 0.30)             # never collapse a real segment
            ax.bar(xi, drawn, bottom=bottom + (h - drawn) / 2, width=BAR_W,
                   color=palette[c], zorder=2, linewidth=0, hatch=HATCHES.get(c),
                   edgecolor=darken(palette[c]) if c in HATCHES else "none")
            # Label only where the text actually fits, with padding on both sides.
            if drawn >= 5.2:
                ax.text(xi, bottom + h / 2, f"C{c}", ha="center", va="center",
                        fontsize=8.5, color=ink_on(palette[c]), zorder=3)
            bottom += h
        ax.text(xi, 101.6, f"n = {int(n[t])}", ha="center", va="bottom",
                fontsize=8.5, color=INK_MUTED)

    ax.set_xticks(range(len(times)))
    ax.set_xticklabels([f"T{t}" for t in times], fontsize=10, color=INK)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100%"], fontsize=9, color=INK_MUTED)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_ylabel("share of samples at that time point", fontsize=9.5, color=INK_MUTED)
    ax.set_title("Consensus-cluster composition of each sampling time point",
                 fontsize=11.5, color=INK, pad=26, loc="left", x=-0.055)

    handles = [mpl.patches.Patch(facecolor=palette[c], label=f"C{c}", linewidth=0,
                                 hatch=HATCHES.get(c),
                                 edgecolor=darken(palette[c]) if c in HATCHES else "none")
               for c in sorted(palette)]
    leg = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                    frameon=False, fontsize=9, handlelength=1.1, handleheight=1.1,
                    labelspacing=0.55, title="consensus cluster")
    leg.get_title().set_fontsize(9)
    leg.get_title().set_color(INK_MUTED)
    for txt in leg.get_texts():
        txt.set_color(INK)

    fig.subplots_adjust(left=0.095, right=0.815, top=0.84, bottom=0.105)
    save(fig, path)


# ---- S12 ------------------------------------------------------------------

def diagnosis_pies(tab: pd.DataFrame, palette: dict, rate: float, path: Path):
    clusters = list(tab.index)
    nrows = -(-len(clusters) // NCOLS)
    mpl.rcParams.update({"font.family": "serif", "svg.fonttype": "none"})
    fig, axes = plt.subplots(nrows, NCOLS, figsize=(7.9, 2.35 * nrows + 1.45), dpi=200)
    fig.patch.set_facecolor(SURFACE)

    for ax, c in zip(axes.ravel(), clusters):
        sym, n = int(tab.loc[c, "symptomatic"]), int(tab.loc[c, "n"])
        pct = 100 * sym / n
        ax.set_facecolor(SURFACE)
        if sym:
            # A surface-coloured edge is the 2px gap between wedges, not a border.
            ax.pie([sym, n - sym], startangle=90, counterclock=False,
                   colors=[palette[c], REST],
                   wedgeprops=dict(linewidth=2, edgecolor=SURFACE))
        else:
            ax.pie([1], colors=[REST], wedgeprops=dict(linewidth=0))
        ax.set_title(f"C{c}", fontsize=11, color=INK, pad=6)
        ax.text(0, -1.42, f"{pct:.0f}%", ha="center", va="top",
                fontsize=13, color=INK)
        ax.text(0, -1.92, f"{sym} of {n}", ha="center", va="top",
                fontsize=8.5, color=INK_MUTED)
        ax.set_aspect("equal")

    for ax in axes.ravel()[len(clusters):]:
        ax.set_visible(False)

    handles = [mpl.patches.Patch(facecolor="#9a9a9a", label="symptomatic", lw=0),
               mpl.patches.Patch(facecolor=REST, label="not symptomatic", lw=0)]
    leg = fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
                     fontsize=9.5, bbox_to_anchor=(0.5, 0.012))
    for t in leg.get_texts():
        t.set_color(INK)

    fig.suptitle("Symptomatic share of each consensus cluster", x=0.055, y=0.975,
                 ha="left", fontsize=12, color=INK)
    fig.text(0.055, 0.918,
             f"binary clinical label; wedge colour is the cluster. "
             f"Cohort rate {rate:.1f}% ({int(tab['symptomatic'].sum())} of "
             f"{int(tab['n'].sum())})",
             ha="left", fontsize=9, color=INK_MUTED)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.845, bottom=0.155,
                        wspace=0.30, hspace=0.62)
    save(fig, path)


def main(out: Path) -> None:
    labels, palette = consensus_labels()
    md = pd.read_csv(META, index_col=0).join(labels, how="inner")
    if len(md) != len(labels):
        raise SystemExit(f"{len(labels) - len(md)} clustered samples are not in "
                         f"{META.name}")
    out.mkdir(parents=True, exist_ok=True)

    # S11 -- column %, the coverage block of Table 2
    counts = pd.crosstab(md.cluster, md.SampleTime)
    counts = counts.reindex(index=sorted(palette), columns=sorted(counts.columns),
                            fill_value=0)
    n = counts.sum(axis=0)
    pct = counts.div(n, axis=1) * 100
    assert np.allclose(pct.sum(axis=0), 100), "columns must sum to 100"
    print("S11 -- column % per sampling time:")
    print(pct.round(1).to_string())
    print(f"n per time point: {n.to_dict()}  (total {int(n.sum())})\n")
    composition_by_time(pct, n, palette, out / "hrd_composition_by_time.svg")

    # S12 -- symptomatic share per cluster, Table 2's % infected
    tab = pd.DataFrame({
        "n": md.groupby("cluster").size(),
        "symptomatic": md.Diagnosis.eq(SYMPTOMATIC).groupby(md.cluster).sum(),
    }).reindex(sorted(palette))
    tab["pct"] = (100 * tab.symptomatic / tab.n).round(1)
    rate = 100 * tab.symptomatic.sum() / tab.n.sum()
    print("\nS12 -- symptomatic share per cluster:")
    print(tab.to_string())
    print(f"cohort symptomatic rate: {rate:.1f}%  "
          f"({int(tab.symptomatic.sum())} of {int(tab.n.sum())})")
    print("per cluster, what the 'not symptomatic' slice is made of:")
    print(pd.crosstab(md.cluster, md.Diagnosis).to_string(), "\n")
    diagnosis_pies(tab, palette, rate, out / "hrd_diagnosis_pies.svg")


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else FIGURES)
