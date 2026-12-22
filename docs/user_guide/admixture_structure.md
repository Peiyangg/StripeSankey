# How to apply StripeSankey to ADMIXTURE/STRUCTURE results

An ancestry matrix from ADMIXTURE or STRUCTURE (individuals × *K*, each row
summing to 1) is a `W` matrix under another name. StripeSankey doesn't need to
fit anything: save one matrix per *K* in the base folder and let `sweep`
compute the consensus over them.

## The steps

1. **Run the tool at every *K*** you want to compare, e.g. *K* = 2…8.
2. **Keep one result per *K*, or all of them.** With one run per *K*, save it
   as below. With several replicates per *K*, save them all and let StripeSankey
   find their modes (see [Replicate runs and modes](#replicate-runs-and-modes)).
3. **Save each matrix** as `base/results/W/W_{K}.csv`:
   - the individual id in the first column (the index), then one column per
     component;
   - each row summing to 1;
   - the same individuals in the same order at every *K*.
4. **Run `sweep` without `k_range`.** It finds the matrices on disk, checks
   that they line up, and writes `consensus.json` and `run_info.json`. Nothing
   is fitted and `prepare` is not needed.
5. **Plot**, with a metadata table indexed by the same individual ids.

## ADMIXTURE

ADMIXTURE writes one `<prefix>.<K>.Q` file per run: whitespace-separated, no
header, one row per individual in the order of the `.fam` file.

```python
from pathlib import Path

import pandas as pd
import stripesankey as ss

base = Path("admixture_sweep")
(base / "results" / "W").mkdir(parents=True, exist_ok=True)

# Individual ids from the .fam file: family id, then individual id.
fam = pd.read_csv("mydata.fam", sep=r"\s+", header=None)
ids = fam[1].astype(str)

for K in range(2, 9):
    W = pd.read_csv(f"mydata.{K}.Q", sep=r"\s+", header=None)
    W.index = ids
    W.index.name = "sample"
    W.columns = [f"LC{i}" for i in range(1, K + 1)]
    W = W.div(W.sum(axis=1), axis=0)          # rows sum to 1
    W.to_csv(base / "results" / "W" / f"W_{K}.csv")

ss.sweep(base)
```

If individual ids repeat across families, build the index from both columns,
e.g. `fam[0].astype(str) + "_" + fam[1].astype(str)`.

fastSTRUCTURE writes its ancestry proportions as `<prefix>.<K>.meanQ` in the
same layout, so the same loop works with the file name changed.

## STRUCTURE

STRUCTURE writes the ancestry proportions inside each run's `_f` results file,
in the section *Inferred ancestry of individuals*. Tools that post-process
STRUCTURE runs, such as CLUMPAK and the R package
[pophelper](https://www.royfrancis.com/pophelper/), read these files and
align the replicates. Once you have one individuals × *K* table per *K*, the
steps are the same as for ADMIXTURE: save it as `W_{K}.csv` and run
`ss.sweep(base)`.

## From R

```r
# Q: a matrix or data frame, individuals x K, rownames = individual ids
dir.create("admixture_sweep/results/W", recursive = TRUE)
write.csv(Q, sprintf("admixture_sweep/results/W/W_%d.csv", ncol(Q)))
```

Then, in Python, `ss.sweep("admixture_sweep")`.

## Plot

```python
metadata = pd.read_csv("metadata.csv", index_col=0)   # indexed by individual id

ss.stripesankey(base, metadata_df=metadata, hover_field=["region", "population"])
ss.metasankey(base, metadata_df=metadata, hover_field=["region", "population"])
```

`run_info.json` records the implementation as `"external"`, since the fits
weren't made here. There is no convergence to check, so every *K* is drawn.

## Replicate runs and modes

ADMIXTURE and STRUCTURE are usually run several times at each *K*, and the
runs don't always agree. Runs that agree form a **mode**; the mode with the
most runs is the *major mode*. StripeSankey detects modes with the method of
either [pong](https://github.com/ramachandran-lab/pong) (Behr et al. 2016) or
[Clumppling](https://github.com/PopGenClustering/Clumppling) (Liu et al.
2024). Both are reimplementations, checked against the original programs on
pong's 1000 Genomes example. pong's method is the default; pass
`mode_method="clumppling"` to `sweep` for Clumppling's.

**Save every run** in the same folder as the *K* tables, as
`base/results/W/W_{K}_{run}.csv`, where `run` is any label (`r1`, `r2`, …):

```python
for K in range(2, 9):
    for r in range(1, 9):                       # 8 replicates per K
        W = pd.read_csv(f"run{r}/mydata.{K}.Q", sep=r"\s+", header=None)
        W.index = ids
        W.index.name = "sample"
        W.columns = [f"LC{i}" for i in range(1, K + 1)]
        W.to_csv(base / "results" / "W" / f"W_{K}_r{r}.csv")
```

**Run `sweep`.** When `results/W/` holds replicate runs, `sweep` finds the
modes at every *K* that has them, copies the major mode's representative run
to `W_{K}.csv` (the one run per *K* that the sweep over *K* draws), and prints
which *K* has how many modes:

```python
ss.sweep(base)
```

```text
[sweep] replicate runs at k=[2, 3, 4, 5, 6, 7, 8] -> modes by pong (jaccard similarity > 0.97); W_<k>.csv = the major mode's representative:
       runs  modes  sizes W_<k>.csv
    k
    2     8      1      8        r1
    3     8      1      8        r1
    4     8      2    7+1        r1
    5     8      1      8        r1
    6     8      3  5+2+1        r2
    7     8      3  4+2+2        r2
    8     8      2    7+1        r1
[sweep] modes in results/modes.json; ss.mode_report(base) for the table, ss.stripesankey(base, modes_at=6) to draw them
```

A folder with no replicate runs is swept as before, one table per *K*. If a
`W_{K}.csv` sits beside replicates and is none of them, `sweep` stops rather
than overwrite it; rename it `W_{K}_<label>.csv` to count it as one more run.

**The report.** `ss.mode_report(base)` returns the same table, with which runs
are in which mode, read back from `results/modes.json`:

```python
ss.mode_report(base)
```

```text
   n_runs  n_modes  sizes  major_tied representative                                  members
k
...
6       8        3  5+2+1       False             r2  M1: r2 r3 r4 r6 r8 | M2: r1 r5 | M3: r7
7       8        3  4+2+2       False             r2  M1: r2 r4 r6 r8 | M2: r1 r7 | M3: r3 r5
```

`major_tied` is `True` when the two largest modes have the same number of runs.
The major mode, and so `W_{K}.csv`, was then decided by run order, not by the
runs; `sweep` says so when it happens.

**Draw the modes at one *K*.** Pass `modes_at` to either figure. The columns
are then the modes at that *K* instead of the *K* values. Each mode is drawn as
its representative run, and its caption says whether it is the major mode and
how many runs it has. Colours and the legend are the sweep's consensus
clusters, so a mode column reads the same way as a *K* column:

```python
ss.stripesankey(base, modes_at=6,
                metadata_df=metadata, hover_field=["region", "population"])
ss.metasankey(base, modes_at=6,
              metadata_df=metadata, hover_field=["region", "population"])
```

A ribbon that leaves its band between two mode columns is a set of individuals
that the two modes place differently. The figures draw the modes `sweep`
recorded; they never detect modes themselves, so the figure always matches the
report and `W_{K}.csv`.

**Method and settings.** Both are arguments of `sweep`. Changing them refits
nothing and takes seconds. Each method's own settings go in `mode_params`;
anything you leave out keeps the original program's default.

| `mode_method` | `mode_params` | default |
|---|---|---|
| `"pong"` (default) | `sim_threshold`: two runs share a mode if their similarity is above this | 0.97 |
| | `dist_metric`: `"jaccard"`, `"G"`, `"sum_squared"` or `"percent"` | `"jaccard"` |
| `"clumppling"` | `res`: Louvain resolution | 1.0 |
| | `test_comm`: test for community structure before Louvain | `True` |
| | `min_threshold`, `max_threshold` | 1e-6, 1e-2 |

pong's method works from two runs per *K*. Clumppling's test for community
structure needs about 12. On ensembles built from the 1000 Genomes runs it
never found two clearly separate modes with 8 runs or fewer, and always did
from 12. With fewer runs its defaults put every run in one mode. Clumppling's
own example for that dataset (8 runs per *K*) turns the test off and raises
the resolution:

```python
ss.sweep(base, mode_method="clumppling",
         mode_params={"test_comm": False, "res": 1.05})
```

**Tables.** `ss.mode_analysis(ss.load_runs(base, 6), mode_method="pong")`
returns the modes with the method's own statistics (pong's "Avg sim within",
Clumppling's cost and performance), so they can be compared with the original
program's output.

The [human genomic data example](../examples/human_genomics.md) follows the
one-run-per-*K* steps with pong's precomputed ADMIXTURE results for the 1000
Genomes Project.
