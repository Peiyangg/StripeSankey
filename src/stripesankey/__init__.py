"""
StripeSankey -- the volume-accurate k-sweep figure, and the consensus behind it.

The unit of input is one sweep of soft assignments, kept in a base folder as
``results/W/W_{k}.csv`` -- one ``sample x LC`` table per k. ``W`` is the
sample-side matrix of ``X ~ W . H``, as the paper and sklearn both name it::

    prepare(base, ...)        check the tables, write the feature table
    sweep(base, k_range)      fit one model per k, then the consensus across k
    sweep(base)               only the consensus, over W tables already there
    stripesankey(base, ...)   draw it

Replicate runs at one k (``results/W/W_{k}_{run}.csv``) are grouped into modes
by ``sweep`` itself, with pong's published method -- or Clumppling's, with
``mode_method="clumppling"``::

    sweep(base)                      each k's modes; its major mode -> W_{k}
    mode_report(base)                which k has how many modes
    stripesankey(base, modes_at=6)   the modes at k=6, as columns

Two views, one layout::

    stripesankey   each census column coloured by consensus cluster
    metasankey     the same columns cut by a metadata field instead

"Same layout" is literal: both go through one census/cut/ribbon path, so a bar
at a given height in one render is the same bar in the other.
"""

__version__ = "0.4.2"

# --- the pipeline: prepare -> sweep -> read it back -> draw ---------------
from .prep import validate_tables, prepare, load_manifest, load_features
from .fit import sweep, verify_pass_loop
from .cache import (load_W, load_runs, load_H, load_run_info, load_consensus,
                    load_topic_diff, load_ll, convergence_report, unsettled_k,
                    mode_report)

from .api import stripesankey, metasankey, build_sankey_data, cluster_lineage
from .stripesankey import StripeSankeyInline, hardstripe, save_widget_html
from .affinity_heatmap import affinity_heatmap
from .cluster_dendrogram import ClusterDendrogram, dendrogram_layout
from .clustering import consensus_clusters, consensus_hard_labels
from .mr_consensus import (
    consensus_affinity,
    cluster_from_affinity,
    coarse_affinity,
    coarse_linkage,
    coarse_sizes,
    lineage_palette,
    coherent_cluster_palette,
)
# Replicate runs at one k: modes by pong's or Clumppling's published method
# (`mode_method`), and the mode-axis figure.
from .modes import (
    MODE_METHODS,
    mode_analysis,
    modestripe,
    consensus_from_runs,
    load_pong_filemap,
    ModeAnalysis,
)
from .pong import pong_modes
from .clumppling import clumppling_modes

__all__ = [
    # the pipeline
    "prepare",
    "validate_tables",
    "sweep",
    "verify_pass_loop",
    "load_W",
    "load_runs",
    "load_H",
    "load_run_info",
    "load_consensus",
    "load_topic_diff",
    "load_ll",
    "load_manifest",
    "load_features",
    "convergence_report",
    "unsettled_k",
    "mode_report",
    # the figures
    "stripesankey",
    "metasankey",
    "build_sankey_data",
    "StripeSankeyInline",
    "hardstripe",
    "save_widget_html",
    "affinity_heatmap",
    "ClusterDendrogram",
    "dendrogram_layout",
    "consensus_clusters",
    "consensus_hard_labels",
    "consensus_affinity",
    "cluster_from_affinity",
    "coarse_affinity",
    "coarse_linkage",
    "coarse_sizes",
    "lineage_palette",
    "coherent_cluster_palette",
    "MODE_METHODS",
    "mode_analysis",
    "modestripe",
    "consensus_from_runs",
    "load_pong_filemap",
    "ModeAnalysis",
    "pong_modes",
    "clumppling_modes",
]
