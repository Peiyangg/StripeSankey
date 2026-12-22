"""
Supplementary Figure S1 -- the signed consensus matrix of the 1000 Genomes
Phase 3 sweep (ADMIXTURE via pong, k = 2..8), ordered by consensus cluster,
with the continental region above it.

The clusters are this example's ``consensus.json``, written by ``ss.sweep``, so
they count from 1 like every other StripeSankey figure: C1 African, C2 East
Asian, C3 European with Admixed American, C4 South Asian -- the ids the main
text and Fig. 3 use. The strip colours are ``coherent_cluster_palette`` over the
same matrix, so they are the StripeSankey's.

The matrix is the one the Methods call the signed consensus matrix ``C``
(``ss.consensus_affinity``); the colour bar is relabelled to that name, since
the library's own label still calls it ``Q``.

    python scripts/make_supplementary_s1.py [output folder]

The output folder defaults to ``example/population/figures``.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import stripesankey as ss

HERE = Path(__file__).resolve().parent.parent          # example/population
BASE = HERE / "stripesankey_output"
META = HERE / "data" / "metadata.csv"

# The library labels its colour bar with the code's name for the matrix; the
# paper's is C.
CBAR_LIBRARY = "consensus affinity $Q$   (0 = chance)"
CBAR_PAPER = "signed consensus matrix $C$   (0 = chance)"


def relabel_colour_bar(fig):
    for ax in fig.axes:
        if ax.yaxis.label.get_text() == CBAR_LIBRARY:
            ax.yaxis.label.set_text(CBAR_PAPER)
            return
    raise RuntimeError("affinity_heatmap's colour-bar label has changed; "
                       "update CBAR_LIBRARY")


def main(out: Path) -> None:
    consensus = ss.load_consensus(BASE)
    ks = consensus["k_pooled"]
    W = ss.load_W(BASE, ks)
    Q = ss.consensus_affinity(W)                         # DataFrame, sample x sample
    labels = pd.Series(consensus["sample_to_cluster"]).astype(int).reindex(Q.index)
    if labels.isna().any():
        raise SystemExit("consensus.json does not cover every sample of W")
    region = pd.read_csv(META, index_col=0)[["region"]].reindex(Q.index)
    print(pd.crosstab(labels.rename("cluster"), region["region"]))

    fig, _order, _labels = ss.affinity_heatmap(
        Q, labels=labels.to_numpy(), above=region, annotations=["region"],
        title=f"1000 Genomes Phase 3 — signed consensus matrix across "
              f"$k$ = {ks[0]}–{ks[-1]}")
    relabel_colour_bar(fig)

    out.mkdir(parents=True, exist_ok=True)
    path = out / "population_consensus_matrix.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else HERE / "figures")
