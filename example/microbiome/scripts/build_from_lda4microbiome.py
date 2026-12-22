"""
Turn the HRD NMF sweep fitted with lda4microbiome into the layout the API reads.

The paper's hairy root disease figure is an NMF sweep at k = 2..20 over the
289 samples and 6,866 ASVs in ``data/``, fitted with lda4microbiome's
``training(implementation='nmf')`` (Huo et al. 2025). This script imports that
run as it is -- nothing is refitted -- and ``sweep`` computes the consensus
across k over it, as for any sweep fitted elsewhere.

lda4microbiome's layout -> StripeSankey's:

    results/MC_Sample/MC_Sample_probabilities{k}.csv    MC x sample   ->  results/W/W_{k}.csv  sample x LC
    results/MC_Feature/MC_Feature_Probabilities_{k}.csv MC x feature  ->  results/H/H_{k}.csv  LC x ASV

Row ``K{k}_MC{i}`` becomes ``LC{i+1}``, same order: components count from 1.
lda4microbiome names each ASV by its genus (``Cytophaga_0``); H gets the ASV's
own id back, through its ``intermediate/intermediate_taxa.csv``, so H's columns
are ``data/asv_table.csv``'s and ``data/taxonomy.csv`` gives their genus.

    python scripts/build_from_lda4microbiome.py <path to nmf_k2-20>
"""
import json
import sys
from pathlib import Path

import pandas as pd

import stripesankey as ss

HERE = Path(__file__).resolve().parent.parent          # example/microbiome
BASE = HERE / "stripesankey_output"
OUT = BASE / "results"
DATA = HERE / "data"


def main(src: Path):
    res = src / "results"
    ks = sorted(int(p.stem.removeprefix("MC_Sample_probabilities"))
                for p in (res / "MC_Sample").glob("MC_Sample_probabilities*.csv"))
    if not ks:
        raise SystemExit(f"no MC_Sample_probabilities*.csv under {res}/MC_Sample")

    # lda4microbiome's per-ASV feature names -> the ASV ids of data/
    taxa = pd.read_csv(src / "intermediate" / "intermediate_taxa.csv", index_col=0)
    to_asv = pd.Series(taxa.index, index=taxa["genus_ID"])
    asvs = pd.read_csv(DATA / "asv_table.csv", index_col=0, nrows=0).columns
    samples = pd.read_csv(DATA / "metadata.csv", index_col=0).index

    for sub in ("W", "H"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    for k in ks:
        mcs = [f"K{k}_MC{i}" for i in range(k)]
        lcs = [f"LC{i}" for i in range(1, k + 1)]
        raw = pd.read_csv(res / "MC_Sample" / f"MC_Sample_probabilities{k}.csv",
                          index_col=0)
        if list(raw.index) != mcs:
            raise SystemExit(f"k={k}: expected rows {mcs}, found {list(raw.index)}")
        W = raw.T
        W.columns = lcs
        W.index.name = "sample"
        if set(W.index) != set(samples):
            raise SystemExit(f"k={k}: the samples are not data/metadata.csv's")
        W = W.div(W.sum(axis=1), axis=0)                 # rows sum to 1
        W.round(6).to_csv(OUT / "W" / f"W_{k}.csv")

        H = pd.read_csv(res / "MC_Feature" / f"MC_Feature_Probabilities_{k}.csv",
                        index_col=0).loc[mcs]
        H.index = lcs
        H.columns = to_asv.reindex(H.columns).to_numpy()
        if H.columns.isna().any() or set(H.columns) != set(asvs):
            raise SystemExit(f"k={k}: H's features are not data/asv_table.csv's ASVs")
        H.to_csv(OUT / "H" / f"H_{k}.csv", float_format="%.6g")
    print(f"  imported k={ks[0]}..{ks[-1]}: {W.shape[0]} samples, "
          f"{H.shape[1]} ASVs")

    # Written before `sweep`, which keeps it: with nothing to fit, it merges
    # into an existing run_info.json instead of replacing it.
    with open(OUT / "run_info.json", "w") as f:
        json.dump({"implementation": "external",
                   "fitted_by": "lda4microbiome training(implementation='nmf')",
                   "k_list": ks}, f, indent=2)

    # ---- consensus across k ----------------------------------------------
    # Every W is on disk and there are no replicate runs, so `sweep` fits
    # nothing: it checks the tables line up and writes consensus.json.
    ss.sweep(BASE)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]).expanduser())
