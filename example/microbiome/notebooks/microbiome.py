# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "anywidget==0.11.0",
#     "leidenalg==0.12.0",
#     "marimo",
#     "matplotlib==3.11.2",
#     "numpy==2.5.4",
#     "pandas==3.0.6",
#     "python-igraph==1.0.0",
#     "scikit-learn==1.9.1",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Hairy root disease in tomato greenhouses

    Root-associated bacterial communities from the rockwool substrate of 12
    hydroponic tomato greenhouses in Flanders, Belgium: 289 samples and 6,866
    ASVs, taken at five time points (T1–T5) across the 2018 season
    (Vargas et al. 2021; Huo et al. 2025). NMF was fitted at K = 2…20 with
    lda4microbiome and imported here, so nothing is refitted. This is the sweep
    behind the paper's hairy root disease figure.

    1. **consensus vs diagnosis**
    2. **stripesankey**: clusters across K
    3. **metasankey**: the same view, coloured by `Diagnosis`, then by each
       greenhouse's outcome
    4. **affinity heatmap**: what the clusters are built from
    """)


@app.cell
def _():
    import sys
    from pathlib import Path

    HERE = Path(__file__).resolve().parent
    MICRO = HERE.parent                    # example/microbiome
    sys.path.insert(0, str(MICRO.parent.parent / "src"))      # the local stripesankey

    import marimo as mo
    import pandas as pd

    import stripesankey as ss

    BASE = MICRO / "stripesankey_output"
    metadata = pd.read_csv(MICRO / "data" / "metadata.csv", index_col=0)
    taxonomy = pd.read_csv(MICRO / "data" / "taxonomy.csv", index_col=0)

    # Every sample takes its greenhouse's outcome. Each greenhouse has one
    # Diagnosis, except that the infected ones also hold the pre-symptomatic
    # samples -- so this is `Diagnosis` with pre-symptomatic folded into
    # "infected greenhouse".
    GREENHOUSE_DIAGNOSIS = {
        "infected greenhouse": [1, 4, 5, 7],
        "healthy greenhouse": [8, 9, 10, 11],
        "intermediate greenhouse": [2, 3, 6, 12],
    }
    metadata["greenhouse_diagnosis"] = metadata["Greenhouse"].map(
        {_g: _label for _label, _gs in GREENHOUSE_DIAGNOSIS.items() for _g in _gs})
    assert metadata["greenhouse_diagnosis"].notna().all(), "a greenhouse has no status"

    # The columns drawn -- the paper figure's. The consensus pools every K of
    # the sweep (2..20) whichever are drawn.
    K_SHOW = [3, 4, 5, 7, 8, 9, 11, 13]
    run_info = ss.load_run_info(BASE)
    print(f"sweep: K={run_info['k_list'][0]}..{run_info['k_list'][-1]}, "
          f"fitted by {run_info['fitted_by']}")
    return BASE, K_SHOW, metadata, mo, pd, run_info, ss, taxonomy


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Does the consensus match the diagnosis?

    The consensus never sees `Diagnosis`.
    """)


@app.cell
def _(BASE, metadata, pd, ss):
    from sklearn.metrics import adjusted_rand_score

    consensus = ss.load_consensus(BASE)
    print(f"consensus across K={consensus['k_pooled'][0]}..{consensus['k_pooled'][-1]}: "
          f"{consensus['sizes']}")
    clusters = pd.Series(consensus["sample_to_cluster"], name="consensus cluster").astype(int)
    print(f"ARI(consensus, Diagnosis) = "
          f"{adjusted_rand_score(clusters, metadata['Diagnosis'].reindex(clusters.index)):.3f}")
    pd.crosstab(clusters, metadata["Diagnosis"].reindex(clusters.index))
    return (clusters,)


@app.cell
def _(BASE, run_info, ss, taxonomy):
    # Genus captions, from H (LC x ASV): each LC's weight summed per genus,
    # top 10. Keys count from 1, as the captions do: 3 is the node `LC3`.
    _genus = taxonomy["Genus"]
    annotations = {}
    for _k in run_info["k_list"]:
        _H = ss.load_H(BASE, _k)
        _G = _H.T.groupby(_genus.reindex(_H.columns).to_numpy()).sum().T   # LC x genus
        annotations[_k] = {_i: [(str(_g), round(float(_w), 4))
                                for _g, _w in _row.nlargest(10).items()]
                           for _i, (_lc, _row) in enumerate(_G.iterrows(), start=1)}
    print("K=5:", {f"LC{_i}": _rows[0][0] for _i, _rows in annotations[5].items()})
    return (annotations,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 — stripesankey

    One column per K, coloured by consensus cluster. Click a band, a ribbon or
    a cluster chip to select samples; the cell below updates. Click a `K =`
    label to restack that column by `Diagnosis`.
    """)


@app.cell
def _(BASE, K_SHOW, metadata, mo, ss):
    HOVER = ["Diagnosis", "Stage", "Greenhouse"]   # the first drives the K= restack
    stripe = mo.ui.anywidget(ss.stripesankey(
        BASE, metadata_df=metadata, hover_field=HOVER, k_list=K_SHOW,
        figsize=(3, 4)))
    stripe
    return HOVER, stripe


@app.cell
def _(clusters, metadata, pd, stripe):
    _sel = (stripe.value or {}).get("selected_samples") or []
    if _sel:
        _sub = metadata.reindex(metadata.index.intersection(_sel)).join(clusters)
        print(f"{len(_sub)} samples selected")
        _shown = pd.concat([_sub[_c].value_counts().rename("n").to_frame().assign(field=_c)
                            for _c in ("Diagnosis", "Greenhouse", "consensus cluster")])
    else:
        print("nothing selected yet — click a ribbon or a node band above")
        _shown = None
    _shown


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 — metasankey by `Diagnosis`

    Same layout and node positions as above, so a bar here is the same bar
    there.
    """)


@app.cell
def _(BASE, HOVER, K_SHOW, metadata, mo, ss):
    # The FIRST hover_field is what nodes and flows are coloured by.
    meta_stripe = mo.ui.anywidget(ss.metasankey(
        BASE, metadata_df=metadata, hover_field=HOVER, k_list=K_SHOW,
        figsize=(3, 4)))
    meta_stripe


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 — metasankey by the greenhouse's outcome

    Each sample labelled by its greenhouse's outcome (defined where `metadata`
    is loaded). The table checks it against `Diagnosis`: the only samples that
    move are the pre-symptomatic ones, all in infected greenhouses. Click the
    genus under a node for that LC's top 10 genera.
    """)


@app.cell
def _(metadata, pd):
    pd.crosstab([metadata["greenhouse_diagnosis"], metadata["Greenhouse"]],
                metadata["Diagnosis"])


@app.cell
def _(BASE, K_SHOW, annotations, metadata, mo, ss):
    gh_stripe = mo.ui.anywidget(ss.metasankey(
        BASE, metadata_df=metadata,
        hover_field=["greenhouse_diagnosis", "Stage", "Greenhouse"], k_list=K_SHOW,
        lc_annotations=annotations, annotation_label="Genus",
        figsize=(3, 4)))
    gh_stripe


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 — Affinity heatmap

    How often two samples share components across K (positive = more than
    chance). The blocks are the consensus clusters, with `Diagnosis` and
    `Stage` above.
    """)


@app.cell
def _(BASE, clusters, metadata, run_info, ss):
    Q = ss.consensus_affinity(ss.load_W(BASE, run_info["k_list"]))
    _above = metadata[["Diagnosis", "Stage"]].reindex(clusters.index)
    heatmap, _order, _labels = ss.affinity_heatmap(
        Q, index=clusters.index, labels=clusters.to_numpy(),
        above=_above, annotations=["Diagnosis", "Stage"], ordinal="Stage",
        figsize=(5.5, 5.6),
        title=f"HRD, NMF — consensus affinity across K={run_info['k_list'][0]}…{run_info['k_list'][-1]}")
    heatmap


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Regenerating the data

    The NMF sweep was fitted with lda4microbiome; this imports it from that
    run's folder and computes the consensus:

    ```bash
    python ../scripts/build_from_lda4microbiome.py <path to nmf_k2-20>
    ```
    """)


if __name__ == "__main__":
    app.run()
