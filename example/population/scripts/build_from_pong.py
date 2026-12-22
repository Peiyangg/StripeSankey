"""
Turn pong's own worked example into the layout the API reads.

pong (Behr et al. 2016, Bioinformatics 32:2817) ships 8 independent ADMIXTURE
runs at each of K=2..8 on 2,426 unrelated 1000 Genomes Phase 3 individuals.
All 56 are stored here, as ``results/W/W_{K}_r{n}.csv``, and ``sweep`` does
with them what pong's CLI does: it groups each K's runs into **modes** with
pong's method -- Munkres-matched similarity between the replicates, cliques at
> 0.97 -- and copies the major mode's representative to ``W_{K}.csv``, the one
run per K that the sweep over K draws. Which K has how many modes is in
``results/modes.json``; the notebook draws them.

Why this example exists: pong solves, for ADMIXTURE output on genotypes, the
same three problems this package solves for a k-sweep -- label switching,
multimodality, and alignment across K. So its published result is a control
with a known answer, and an ancestry Q matrix is a `W` by another name:
individuals x components, rows summing to 1.

    python scripts/build_from_pong.py <path to 1kg_p3>

``<path to 1kg_p3>`` holds pong's example as ``pong_raw/example_data_1kG-p3/``
(its ``pong_filemap`` and .Q files, as pong's repository ships them) and the
individuals' labels as ``data/metadata.csv``.
"""
import re
import sys
from pathlib import Path

import pandas as pd

import stripesankey as ss

HERE = Path(__file__).resolve().parent.parent          # example/population
# The readers expect `<base>/results/...`, because a sweep's base directory
# also holds `intermediate/`. An imported dataset has nothing to preprocess, so
# the extra level is pure structure here -- kept anyway so the same reader works
# on a pong import and on a sweep without a special case.
BASE = HERE / "stripesankey_output"
OUT = BASE / "results"
DATA = HERE / "data"


def main(src: Path):
    (OUT / "W").mkdir(parents=True, exist_ok=True)
    DATA.mkdir(exist_ok=True)

    pong_dir = src / "pong_raw" / "example_data_1kG-p3"
    runs = ss.load_pong_filemap(pong_dir / "pong_filemap")   # {K: {"k2r1": Q}}

    # .Q files carry no ids: row i is the i-th individual of pong's
    # ind2pop.txt. The metadata lists the same individuals in the same order --
    # checked here, population by population, before its ids are used.
    meta = pd.read_csv(src / "data" / "metadata.csv", index_col=0)
    meta.index.name = "sample"
    ind2pop = (pong_dir / "ind2pop.txt").read_text().split()
    if list(meta["population"]) != ind2pop:
        raise SystemExit(f"{src}/data/metadata.csv is not in the row order of "
                         f"{pong_dir}/ind2pop.txt")

    for k, by_run in sorted(runs.items()):
        for rid, Q in by_run.items():
            # `W` is individuals x components, named `LC1` .. `LCk` (from 1).
            W = pd.DataFrame(Q.to_numpy(), index=meta.index,
                             columns=[f"LC{i}" for i in range(1, k + 1)])
            W = W.div(W.sum(axis=1), axis=0)           # rows sum to 1
            # 6 decimals is what ADMIXTURE reports; full float repr triples the
            # file for no information.
            run = re.fullmatch(rf"k{k}(r\d+)", rid).group(1)   # "k2r1" -> "r1"
            W.round(6).to_csv(OUT / "W" / f"W_{k}_{run}.csv")
        print(f"  W_{k}_r*.csv  {len(by_run)} runs x {len(meta)} individuals "
              f"x {k} components")

    # ---- modes, then the consensus across K -------------------------------
    # Every K has replicates, so `sweep` fits nothing: it finds each K's modes
    # with pong's method, copies the major mode's representative to W_{K}.csv,
    # checks the tables line up, then writes modes.json, consensus.json and
    # run_info.json next to them. The fits were not made here, so there is no
    # convergence for it to judge.
    ss.sweep(BASE, mode_method="pong")

    # ---- the individuals' labels, as metadata ----------------------------
    # Three columns, and `region` is the superpopulation: AFR / AMR / EAS /
    # EUR / SAS, the 5-way grouping of the 26 `population` codes.
    meta.to_csv(DATA / "metadata.csv")
    print(f"  metadata.csv  {len(meta)} individuals | "
          f"{meta['population'].nunique()} populations in "
          f"{meta['region'].nunique()} regions")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]).expanduser())
