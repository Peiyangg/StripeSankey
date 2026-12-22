# Microbiome

This example fits a sweep to a 16S rRNA amplicon table: bacterial communities
on tomato roots in hydroponic greenhouses affected by hairy root disease
(HRD), 289 samples and 6,866 ASVs from 12 greenhouses, sampled at five time
points across the 2018 season (Vargas et al. 2021; Huo et al. 2025).

The tables and the NMF sweep behind the paper's figure (*k* = 2…20, fitted
with lda4microbiome and imported) are in the repository under
[`example/microbiome`](https://gitlab.kuleuven.be/aida-lab/public/StripeSankey/-/tree/main/example/microbiome),
with a notebook that draws it (see [Run it yourself](#run-it-yourself)). The
steps below fit a sweep with StripeSankey itself, from the same tables.

## The tables

```python
import pandas as pd
import stripesankey as ss

DATA = "example/microbiome/data"
counts = pd.read_csv(f"{DATA}/asv_table.csv", index_col=0)    # sample x ASV, raw counts
taxonomy = pd.read_csv(f"{DATA}/taxonomy.csv", index_col=0)   # ASV x taxonomic level
metadata = pd.read_csv(f"{DATA}/metadata.csv", index_col=0)   # sample x variable
```

`metadata` has, among others, the columns `Diagnosis`, `Stage` and `Treatment`.

## Prepare: collapse the ASVs to genus

```python
base = "hrd_sweep"
ss.prepare(base, counts, taxonomy, metadata, level="Genus")
```

`level` is any column of `taxonomy`. Collapsing to genus sums the counts of all
ASVs in one genus, which gives fewer, denser features to fit.

## Sweep

With the built-in NMF:

```python
ss.sweep(base, k_range=range(2, 11), implementation="nmf", random_state=42)
ss.convergence_report(base)
```

Or with scikit-learn's LDA, passed as your own model (see
[How to customize the model](../user_guide/custom_models.md)):

```python
from sklearn.decomposition import LatentDirichletAllocation

def my_lda(k, seed):
    return LatentDirichletAllocation(n_components=k, learning_method="batch",
                                     max_iter=500, evaluate_every=1,
                                     random_state=seed)

ss.sweep("hrd_sweep_lda", k_range=range(2, 11), implementation=my_lda, random_state=42)
```

Each implementation needs its own base folder, and `prepare` must be run on
that folder first.

## Compare the consensus with the diagnosis

```python
consensus = ss.load_consensus(base)
clusters = pd.Series(consensus["sample_to_cluster"], name="consensus cluster")
pd.crosstab(clusters, metadata["Diagnosis"])
```

## Plot

```python
HOVER = ["Diagnosis", "Stage", "Treatment"]

ss.stripesankey(base, metadata_df=metadata, hover_field=HOVER)
ss.metasankey(base, metadata_df=metadata, hover_field=HOVER)

Q = ss.consensus_affinity(ss.load_W(base))
heatmap, order, labels = ss.affinity_heatmap(Q, above=metadata, annotations=["Diagnosis"])
```

## Which taxa make up a component?

`H` holds each component's profile over the genera. The top genera of every
component at *k* = 5:

```python
H = ss.load_H(base, k=5)            # LC x genus
H.apply(lambda row: row.nlargest(10).index.tolist(), axis=1)
```

## Run it yourself

The example notebook draws the paper's sweep: the consensus against the
diagnosis, the stripesankey and metasankey at the paper's *k* columns, genus
captions from `H`, and the affinity heatmap. It is a [marimo](https://marimo.io)
notebook, also saved as a Jupyter notebook:

```bash
marimo edit example/microbiome/notebooks/microbiome.py
# or
jupyter lab example/microbiome/notebooks/microbiome.ipynb
```
