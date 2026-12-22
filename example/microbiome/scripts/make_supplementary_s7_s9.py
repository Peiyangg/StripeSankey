"""
Supplementary Figures S7 and S9 -- the HRD NMF sweep (k = 2..20).

    S7  hrd_consensus_matrix      the signed consensus matrix, ordered by
                                  consensus cluster, with sampling time, stage
                                  and the two diagnosis labels above it
    S9  hrd_stripesankey_k2-20    the StripeSankey over every k, striped by
                                  consensus cluster

Both read this example's ``consensus.json``, written by ``ss.sweep``, so the
clusters count from 1 (old C0..C7 are C1..C8, sample for sample) and S9's nodes
are numbered LC1..LCk like W's columns. Colours are ``coherent_cluster_palette``
over the same matrix, as in S11, S12 and the main figure.

S7 follows the paper's names, not the code's. The matrix is the signed
consensus matrix ``C`` of the Methods (the library's colour bar still calls it
``Q``), and the strips use the terms of the HRD data section: sampling time
T1..T5; stage ES (T1, T2), TS (T3), LS (T4, T5); the clinical diagnosis, in
which pre-symptomatic and intermediate samples count as healthy; and the
four-level label of Huo et al. (2025). The colours are those of the earlier
version of the figure.

S9 is an interactive widget, so it is saved as a standalone HTML page and
photographed with headless Chrome (``figure_helpers.photograph``; set
``CHROME`` to its path if it is not in the usual place). The page loads d3 from
its CDN, so this needs a network connection.

    python scripts/make_supplementary_s7_s9.py [output folder]

The output folder defaults to ``example/microbiome/figures``.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import stripesankey as ss
from figure_helpers import BASE, FIGURES, META, photograph

CBAR_LIBRARY = "consensus affinity $Q$   (0 = chance)"
CBAR_PAPER = "signed consensus matrix $C$   (0 = chance)"

STAGE = {0: "ES", 1: "TS", 2: "LS"}
DIAGNOSIS = ["healthy", "intermediate", "pre-symptomatic", "infected"]
CLINICAL = {"pre-symptomatic": "healthy", "intermediate": "healthy"}
DIAGNOSIS_COLORS = {
    "healthy": "#4DAF4A",
    "infected": "#E41A1C",
    "intermediate": "#6A3D9A",
    "pre-symptomatic": "#FF7F00",
}
STAGE_COLORS = {"ES": "#440154", "TS": "#21918c", "LS": "#fde725"}  # viridis 0, .5, 1


def ordered(values, levels) -> pd.Categorical:
    return pd.Categorical(values, categories=levels, ordered=True)


def relabel_colour_bar(fig):
    for ax in fig.axes:
        if ax.yaxis.label.get_text() == CBAR_LIBRARY:
            ax.yaxis.label.set_text(CBAR_PAPER)
            return
    raise RuntimeError("affinity_heatmap's colour-bar label has changed; "
                       "update CBAR_LIBRARY")


# ---- S7 -------------------------------------------------------------------

def consensus_matrix(consensus: dict, out: Path):
    ks = consensus["k_pooled"]
    Q = ss.consensus_affinity(ss.load_W(BASE, ks))       # DataFrame, sample x sample
    labels = pd.Series(consensus["sample_to_cluster"]).astype(int).reindex(Q.index)
    if labels.isna().any():
        raise SystemExit("consensus.json does not cover every sample of W")

    md = pd.read_csv(META, index_col=0).reindex(Q.index)
    times = sorted(md.SampleTime.unique())
    above = pd.DataFrame({
        "sampling time": ordered([f"T{t}" for t in md.SampleTime],
                                 [f"T{t}" for t in times]),
        "stage": ordered(md.Stage.map(STAGE), list(STAGE.values())),
        "clinical diagnosis": ordered(md.Diagnosis.replace(CLINICAL),
                                      ["healthy", "infected"]),
        "diagnosis (Huo et al.)": ordered(md.Diagnosis, DIAGNOSIS),
    }, index=Q.index)
    if above.isna().any().any():
        raise SystemExit("a metadata value has no label:\n"
                         f"{above[above.isna().any(axis=1)]}")
    print(pd.crosstab(labels.rename("cluster"), above["stage"]), "\n")

    fig, _order, _labels = ss.affinity_heatmap(
        Q, labels=labels.to_numpy(), above=above,
        annotations=list(above.columns), ordinal=["sampling time"],
        colors={"stage": STAGE_COLORS,
                "clinical diagnosis": DIAGNOSIS_COLORS,
                "diagnosis (Huo et al.)": DIAGNOSIS_COLORS},
        figsize=(8.0, 8.2),                # room for five legends side by side
        title=f"Tomato HRD · signed consensus matrix, NMF "
              f"$k$ = {ks[0]}–{ks[-1]}")
    relabel_colour_bar(fig)

    path = out / "hrd_consensus_matrix.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


# ---- S9 -------------------------------------------------------------------

def stripesankey_all_k(consensus: dict, out: Path):
    widget = ss.stripesankey(BASE, k_list=consensus["k_pooled"])
    photograph(widget, out / "hrd_stripesankey_k2-20.html")


def main(out: Path) -> None:
    consensus = ss.load_consensus(BASE)
    print(f"consensus across k={consensus['k_pooled'][0]}..{consensus['k_pooled'][-1]}: "
          f"{consensus['sizes']}\n")
    out.mkdir(parents=True, exist_ok=True)
    consensus_matrix(consensus, out)
    stripesankey_all_k(consensus, out)


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else FIGURES)
