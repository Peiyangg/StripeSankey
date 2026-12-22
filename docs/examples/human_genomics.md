# Human genomic data: 1000 Genomes

This example draws an ADMIXTURE sweep of the 1000 Genomes Project Phase 3:
2,426 individuals from 26 populations in 5 continental regions (AFR, AMR, EAS,
EUR, SAS), at *K* = 2…8. Because the regions are known, they give a check on
the result.

The ancestry proportions are the precomputed results that ship with
[pong](https://github.com/ramachandran-lab/pong) (Behr et al. 2016,
*Bioinformatics* 32:2817): 8 ADMIXTURE runs at each *K*, 56 in all. All of
them are included. StripeSankey groups each *K*'s runs into modes with pong's
method and draws the major mode's representative run for that *K*. Nothing is
fitted by StripeSankey.

Everything below is in the repository under
[`example/population`](https://gitlab.kuleuven.be/aida-lab/public/StripeSankey/-/tree/main/example/population).

## 1. Turn the ADMIXTURE results into a sweep

Each run becomes one `W_{K}_r{n}.csv` (individuals × components, rows summing
to 1). `sweep` then fits nothing: it groups each *K*'s 8 runs into modes with
pong's method, copies the major mode's representative run to `W_{K}.csv`, and
computes the consensus across *K*. The script
[`scripts/build_from_pong.py`](https://gitlab.kuleuven.be/aida-lab/public/StripeSankey/-/blob/main/example/population/scripts/build_from_pong.py)
does this from pong's example folder. Its core is:

```python
import pandas as pd
import stripesankey as ss

BASE = "example/population/stripesankey_output"
runs = ss.load_pong_filemap("example_data_1kG-p3/pong_filemap")  # {K: {"k2r1": Q}}
ids = pd.read_csv("example/population/data/metadata.csv", index_col=0).index

for K, by_run in runs.items():
    for rid, Q in by_run.items():                    # "k2r1" .. "k8r8"
        W = pd.DataFrame(Q.to_numpy(), index=ids,    # individuals x components
                         columns=[f"LC{i}" for i in range(1, K + 1)])
        W.index.name = "sample"
        W = W.div(W.sum(axis=1), axis=0)             # rows sum to 1
        W.round(6).to_csv(f"{BASE}/results/W/W_{K}_r{rid.split('r')[1]}.csv")

ss.sweep(BASE, mode_method="pong")
```

The repository already contains the result, so you can start from step 2.

## 2. Does the consensus match the regions?

```python
import pandas as pd
from sklearn.metrics import adjusted_rand_score

metadata = pd.read_csv("example/population/data/metadata.csv", index_col=0)
consensus = ss.load_consensus(BASE)
clusters = pd.Series(consensus["sample_to_cluster"], name="consensus")

table = metadata.join(clusters)
adjusted_rand_score(table["consensus"], table["region"])   # 0.84
pd.crosstab(table["consensus"], table["region"])
```

| consensus cluster | AFR | AMR | EAS | EUR | SAS |
|---|---:|---:|---:|---:|---:|
| 1 | 629 | 2 | 0 | 0 | 0 |
| 2 | 0 | 1 | 492 | 0 | 0 |
| 3 | 3 | 329 | 0 | 496 | 0 |
| 4 | 0 | 0 | 0 | 0 | 474 |

The consensus never sees `region`, yet it recovers AFR, EAS and SAS as
separate clusters. EUR and AMR end up together in cluster 3, since many AMR
individuals share European ancestry.

## 3. stripesankey

```python
fig = ss.stripesankey(BASE, metadata_df=metadata,
                      hover_field=["region", "population"], figsize=(3, 5.2))
fig
```

![stripesankey of the 1000 Genomes ADMIXTURE sweep, K = 2 to 8, coloured by consensus cluster](../../example/population/viz/stripesankey_population.png)

```{raw} html
<p><a href="../_static/stripesankey_K2-8.html" target="_blank" rel="noopener">Open the interactive figure ↗</a>
Click a band or a ribbon to trace those individuals across <em>K</em>.</p>
```

## 4. metasankey by region

The same layout, with nodes and ribbons coloured by the first `hover_field`:

```python
fig = ss.metasankey(BASE, metadata_df=metadata,
                    hover_field=["region", "population"], figsize=(3, 5.2))
fig
```

![metasankey of the same sweep, coloured by continental region](../../example/population/viz/metasankey_population.png)

```{raw} html
<p><a href="../_static/metasankey_K2-8.html" target="_blank" rel="noopener">Open the interactive figure ↗</a></p>
```

Put the two figures side by side: the bars sit at the same heights in both,
so you can read off which region each consensus cluster corresponds to.

## 5. Affinity heatmap

```python
Q = ss.consensus_affinity(ss.load_W(BASE))
heatmap, order, labels = ss.affinity_heatmap(
    Q, above=table[["region"]], annotations=["region"], figsize=(3, 4),
    title="1000 Genomes Phase 3 — consensus affinity across K=2…8",
)
```

```{image} ../../example/population/viz/affinity_K2-8.png
:alt: Consensus affinity Q for the 1000 Genomes example, ordered by consensus cluster, with cluster and region strips
:width: 560px
:align: center
```

## 6. Modes

The 8 runs at one *K* don't always agree. `sweep` grouped them into modes with
pong's method and printed how many modes each *K* has. `mode_report` reads
that back:

```python
ss.mode_report(BASE)
```

| *K* | runs | modes | sizes | `W_{K}.csv` |
|---:|---:|---:|---|---|
| 2 | 8 | 1 | 8 | r1 |
| 3 | 8 | 1 | 8 | r1 |
| 4 | 8 | 2 | 7+1 | r1 |
| 5 | 8 | 1 | 8 | r1 |
| 6 | 8 | 3 | 5+2+1 | r2 |
| 7 | 8 | 3 | 4+2+2 | r2 |
| 8 | 8 | 2 | 7+1 | r1 |

These are the modes pong itself reports for this data. To draw the modes at
one *K*, pass `modes_at`:

```python
ss.stripesankey(BASE, modes_at=6, metadata_df=metadata,
                hover_field=["region", "population"], figsize=(3, 5.2))
```

There is one column per mode, drawn as its representative run and captioned
with how many of the 8 runs it has. Colours are the consensus clusters. A
ribbon that leaves its band between two columns is a set of individuals that
the two modes place differently. The notebook draws every *K* that has more
than one mode.

## Run it yourself

The example is a [marimo](https://marimo.io) notebook, also saved as a Jupyter
notebook:

```bash
marimo edit example/population/notebooks/population.py
# or
jupyter lab example/population/notebooks/population.ipynb
```
