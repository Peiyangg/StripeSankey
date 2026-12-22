"""
Modes: one column per mode instead of one column per k.

The k-sweep keeps one run per k. This module is for the other axis: several
replicate runs at one k -- ADMIXTURE or STRUCTURE replicates, say -- which do
not all land in the same place. Some converge to one arrangement of ancestry
components, some to another. pong calls those groups of similar runs
**modes**: the one with the most runs is the *major mode*, the rest are minor
modes.

Two published methods, ported, not invented
-------------------------------------------
Mode detection is not this package's contribution, so ``mode_method`` selects
one of two published methods, each ported literally and checked against the
original program on pong's own 1000 Genomes example:

``"pong"``
    Behr et al. (2016), :mod:`~stripesankey.pong`. Match the clusters of two
    runs one-to-one (Munkres), average the matched cluster similarities, join
    two runs when that average is above 0.97, and take the maximal cliques as
    the modes.
``"clumppling"``
    Liu et al. (2024), :mod:`~stripesankey.clumppling`. Align each pair of runs
    and score it by ``||P - alpha(Q)||_F**2 / (2N)``, test the resulting graph
    for community structure (Tracy-Widom), and partition it with Louvain.

Each method's own settings go through ``mode_params`` -- pong's
``sim_threshold`` and ``dist_metric``; Clumppling's ``res``, ``test_comm``,
``min_threshold`` and ``max_threshold`` -- and each method's own output (the
similarity or cost matrix, per-mode statistics, representatives) is kept on
:attr:`ModeAnalysis.detail`, so every number can be compared with what the
original tool prints.

What StripeSankey adds
----------------------
pong and Clumppling answer "how many modes, and which runs are in each". The
rest of this module answers the question a reader asks next -- *which samples*
are the modes arguing about:

* :meth:`ModeAnalysis.stripe` draws one StripeSankey column **per mode**
  (``by="mode"``), each collapsed to its representative run, or **per run**
  (``by="run"``), grouped by mode. Ribbons are sample flows between adjacent
  columns, so every ribbon that leaves its band at a mode boundary is a sample
  the two modes place differently. The same crossing-minimising layout that
  handles label switching across k handles it across runs.
* Columns are ordered by :meth:`ModeAnalysis.mode_order`, which by default
  seriates on the method's own similarity, so the modes that agree most sit
  side by side. Mode *ids* stay in the method's order -- ``M1`` is the major
  mode.
* :meth:`ModeAnalysis.instability` scores each sample by how much the modes
  disagree about it, so the samples responsible for a split can be named
  rather than counted.
* :meth:`ModeAnalysis.mode_agreement` gives the ARI between the consensus
  partitions each mode implies -- "the modes differ, but on 3% of the
  partition" is a different result from "they differ on half of it".

From a base folder, :func:`~stripesankey.sweep` finds the modes at every k
that has replicate runs (pong by default) and records them in
``results/modes.json``; :func:`~stripesankey.stripesankey` and
:func:`~stripesankey.metasankey` draw them with ``modes_at=k``, coloured by
the sweep's own consensus clusters.
"""
import itertools
import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import squareform

from .mr_consensus import (
    _row_normalise,
    cluster_from_affinity,
    coarse_affinity,
    coarse_linkage,
    coarse_sizes,
    coherent_cluster_palette,
    consensus_affinity,
    oklch_to_hex,
    renumber_by_tree_position,
)

__all__ = [
    "MODE_METHODS",
    "load_pong_filemap",
    "mode_similarity",
    "mode_analysis",
    "consensus_from_runs",
    "metadata_palette",
    "modestripe",
    "ModeAnalysis",
]

#: The values ``mode_method`` accepts.
MODE_METHODS = ("pong", "clumppling")

# Each method's own settings, as `mode_params` keys. The names are the ported
# functions' own arguments; the comments give the original program's flag.
_MODE_PARAMS = {
    "pong": {
        "sim_threshold": 0.97,      # pong -s
        "dist_metric": "jaccard",   # pong --dist_metric
    },
    "clumppling": {
        "res": 1.0,                 # clumppling --cd_res
        "test_comm": True,          # clumppling --test_comm
        "min_threshold": 1e-6,      # clumppling --comm_min
        "max_threshold": 1e-2,      # clumppling --comm_max
        "random_state": None,       # clumppling --random_seed; None -> the
                                    # analysis' own random_state
    },
}


def _mode_params(mode_method, mode_params):
    """Check ``mode_method`` and ``mode_params``; return the full settings."""
    if mode_method not in MODE_METHODS:
        raise ValueError(f"mode_method={mode_method!r}: expected one of "
                         f"{list(MODE_METHODS)}")
    given = dict(mode_params or {})
    unknown = set(given) - set(_MODE_PARAMS[mode_method])
    if unknown:
        raise TypeError(f"mode_params {sorted(unknown)} are not {mode_method}'s; "
                        f"it takes {sorted(_MODE_PARAMS[mode_method])}")
    return {**_MODE_PARAMS[mode_method], **given}


# --------------------------------------------------------------------------
# input handling
# --------------------------------------------------------------------------
def _as_matrix(H):
    """A run's usage table -> (N, K) ndarray + its sample index, if it has one."""
    if isinstance(H, pd.DataFrame):
        return H.to_numpy(dtype=np.float64), list(H.index.map(str))
    return np.asarray(H, dtype=np.float64), None


def _align_runs(runs, samples=None):
    """
    ``{run_id: (N, K) usage}`` -> ``(ids, P_list, samples)``, all on one index.

    Every run is row-normalised to a distribution. DataFrames are reindexed onto
    a common sample order (their own, or ``samples``); bare arrays are taken to
    be in that order already and are only checked for length.
    """
    ids = list(runs)
    if not ids:
        raise ValueError("no runs given")

    if samples is None:
        for rid in ids:
            if isinstance(runs[rid], pd.DataFrame):
                samples = list(runs[rid].index.map(str))
                break
    P_list = []
    for rid in ids:
        H = runs[rid]
        if isinstance(H, pd.DataFrame):
            idx = H.index.map(str)
            if samples is None:
                samples = list(idx)
            missing = set(samples) - set(idx)
            if missing:
                raise ValueError(f"run {rid!r} is missing {len(missing)} sample(s), "
                                 f"e.g. {sorted(missing)[:3]}")
            H = H.set_axis(idx, axis=0).loc[list(samples)]
        arr, _ = _as_matrix(H)
        if samples is not None and arr.shape[0] != len(samples):
            raise ValueError(f"run {rid!r} has {arr.shape[0]} rows, "
                             f"expected {len(samples)}")
        P_list.append(_row_normalise(arr, rid))

    if samples is None:
        samples = [str(i) for i in range(P_list[0].shape[0])]
    return ids, P_list, list(samples)


def load_pong_filemap(filemap, k=None, root=None):
    """
    Read a pong filemap into ``{K: {run_id: DataFrame}}`` (or one K's dict).

    A pong filemap is three tab-separated columns -- run id, K, path to the .Q
    matrix -- with paths relative to the filemap's own directory. This is the
    format pong, CLUMPAK and Clumppling all consume, so anything already set up
    for those tools can be read straight in.

    Args:
        filemap: path to the ``pong_filemap`` file.
        k: return only this K's runs, as ``{run_id: DataFrame}``. ``None``
            (default) returns every K as ``{K: {run_id: DataFrame}}``.
        root: directory the .Q paths are relative to; defaults to the filemap's
            own directory, which is what pong itself assumes.

    Returns:
        Nested dict of sample x MC DataFrames, columns ``MC1 .. MCK``. Rows
        are named ``i1, i2, ...`` (the .Q file's line numbers) unless you
        reindex them -- .Q files carry no sample ids.
    """
    filemap = os.fspath(filemap)
    root = root or os.path.dirname(os.path.abspath(filemap))
    out = {}
    with open(filemap) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 3:
                continue
            rid, kk, rel = parts[0], int(parts[1]), parts[2]
            if k is not None and kk != k:
                continue
            arr = np.loadtxt(os.path.join(root, rel))
            arr = np.atleast_2d(arr)
            df = pd.DataFrame(arr,
                              index=[f"i{i}" for i in range(1, arr.shape[0] + 1)],
                              columns=[f"MC{t}" for t in range(1, arr.shape[1] + 1)])
            out.setdefault(kk, {})[rid] = df
    if not out:
        raise ValueError(f"{filemap}: no runs read"
                         + (f" at K={k}" if k is not None else ""))
    return out[k] if k is not None else out


# --------------------------------------------------------------------------
# the two methods, behind one call
# --------------------------------------------------------------------------
def _detect(P_by_id, samples, mode_method, params, random_state):
    """
    Run one method and return its own output plus the two things every caller
    needs from either: ``modes`` (run id -> mode id, 1 = major) and
    ``agreement``, the (R, R) run similarity that method decided on -- pong's
    matched-cluster similarity, or Clumppling's ``G' = 1 - sqrt(cost)``.
    """
    if mode_method == "pong":
        from .pong import pong_modes
        detail = pong_modes(P_by_id, samples=samples,
                            sim_threshold=float(params["sim_threshold"]),
                            dist_metric=params["dist_metric"])
        detail["agreement"] = detail["similarity"]
    else:
        from .clumppling import clumppling_modes
        seed = params["random_state"]
        detail = clumppling_modes(
            P_by_id, samples=samples, res=float(params["res"]),
            test_comm=bool(params["test_comm"]),
            min_threshold=float(params["min_threshold"]),
            max_threshold=float(params["max_threshold"]),
            random_state=random_state if seed is None else seed)
        detail["agreement"] = detail["gprime"]
    return detail


def _method_note(mode_method, params, detail):
    """One line saying what decided the modes, for printing."""
    if mode_method == "pong":
        return (f"pong: {params['dist_metric']} similarity > "
                f"{params['sim_threshold']}"
                + (", greedy" if detail["report"].get("greedy") else ""))
    return f"clumppling: {detail['report'].get('route', '')}"


# --------------------------------------------------------------------------
# ordering modes
# --------------------------------------------------------------------------
def mode_similarity(S, modes):
    """Block-average a run similarity by mode -> an (M, M) table.

    Off-diagonal ``[a, b]`` is the mean run similarity between the two modes;
    the diagonal is the mean *within* a mode (1.0 for a singleton). It is the
    same statistic as ``S``, averaged over a block instead of read off a pair --
    the mode-level analogue of
    :func:`~stripesankey.mr_consensus.coarse_affinity`.
    """
    ids = sorted(int(m) for m in set(modes.tolist()))
    idx = {m: list(modes[modes == m].index) for m in ids}
    out = np.eye(len(ids))
    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            if i > j:
                continue
            if a == b:
                sub = S.loc[idx[a], idx[a]].to_numpy()
                n = len(idx[a])
                val = 1.0 if n < 2 else float(
                    (sub.sum() - np.trace(sub)) / (n * (n - 1)))
            else:
                val = float(S.loc[idx[a], idx[b]].to_numpy().mean())
            out[i, j] = out[j, i] = val
    return pd.DataFrame(out, index=ids, columns=ids)


def _seriate(M, anchor=1):
    """Order modes so that adjacent COLUMNS are the most similar modes.

    Mode ids are assigned by size (id 1 = the major mode), and drawing them in
    that order is an arbitrary choice that can be actively bad: at K=7 of pong's
    1000 Genomes example it places the two *least* similar modes side by side.
    Every ribbon that crosses a mode boundary is a sample the two modes place
    differently, so ordering columns by similarity is the same "minimise
    crossings" objective the barycentre layout already serves inside a column.

    Maximises the total similarity of adjacent pairs (the standard seriation /
    open-TSP objective -- every boundary contributes crossings, so the sum is
    what matters), breaking ties on the worst single boundary and then on
    putting ``anchor`` (the major mode) as far left as possible. Exhaustive up
    to 7 modes, average-linkage leaf order beyond that.
    """
    ids = list(M.index)
    n = len(ids)
    if n <= 2:
        return ids
    A = M.to_numpy()
    a_pos = ids.index(anchor) if anchor in ids else 0
    if n <= 7:
        best, key = None, None
        for perm in itertools.permutations(range(n)):
            adj = [A[perm[i], perm[i + 1]] for i in range(n - 1)]
            k = (sum(adj), min(adj), -perm.index(a_pos))
            if key is None or k > key:
                key, best = k, perm
        return [ids[i] for i in best]

    D = 1.0 - A
    np.fill_diagonal(D, 0.0)
    D = np.clip((D + D.T) / 2.0, 0.0, None)
    Z = sch.linkage(squareform(D, checks=False), method="average")
    order = [ids[i] for i in sch.dendrogram(Z, no_plot=True)["leaves"]]
    if order.index(anchor) > (n - 1) / 2:     # keep the major mode on the left
        order = order[::-1]
    return order


# --------------------------------------------------------------------------
# colouring a figure by something other than the consensus clusters
# --------------------------------------------------------------------------
def metadata_palette(values, *, order=None, groups=None, group_order=None,
                     colors=None, title=None, hue0=25.0, arc=230.0,
                     light=(0.76, 0.46), chroma=(0.085, 0.175)):
    """
    A categorical metadata field -> everything a StripeSankey needs to be
    coloured by it instead of by the consensus clusters.

    The consensus colouring answers "which samples does this ensemble keep
    together"; this answers "where do the groups I already know about end up",
    which is the other half of reading a mode split -- on pong's 1000 Genomes
    example it is what turns "the modes disagree about 300 samples" into "the
    modes disagree about the admixed American populations".

    ``groups`` is what makes a many-category field readable. Colouring 26
    populations with 26 unrelated hues asks a reader to hold 26 arbitrary
    pairings in mind; nesting them in their 5 super-populations gives each
    super-population one hue and steps lightness within it, so a band is placed
    to a continent at a glance and to a population on a second look. The legend
    is drawn as that two-level tree for the same reason.

    Args:
        values: sample-indexed Series of the field to colour by.
        order: its categories in legend order, top to bottom -- the stacking
            order of the bands too, since the two must agree. Defaults to
            ``group_order`` then sorted within each group, or plain sorted.
            Categories missing from the data are dropped; categories missing
            from ``order`` are appended, so a canonical list (pong's
            ``pop_order.txt``) can be passed as-is against any subset.
        groups: sample-indexed Series nesting the categories (region for
            population). Each category must sit in exactly one group.
        group_order: the groups in legend order; defaults to first appearance
            in ``order``.
        colors: ``{category: "#rrggbb"}`` overriding the generated palette for
            those categories.
        title: the legend heading, e.g. ``"Population"``. Defaults to the
            Series name.
        hue0, arc: the OKLCH hue sweep the groups (or, ungrouped, the
            categories) are spread over -- the widget's own red-to-blue arc,
            stopped before it wraps back to red.
        light, chroma: ``(first, last)`` of the within-group ramp.

    Returns:
        ``{"clusters", "cluster_colors", "cluster_order", "cluster_legend",
        "categories"}`` -- the first four hand straight to
        ``StripeSankeyInline`` (or to :meth:`ModeAnalysis.stripe`'s
        ``colorby``), ``categories`` is the category each integer id means.
    """
    from .cluster_dendrogram import dendrogram_layout

    values = pd.Series(values)
    values = values[values.notna()]
    if values.empty:
        raise ValueError("metadata_palette: no non-null values to colour by")
    values.index = values.index.map(str)
    vals = values.astype(str)
    present = set(vals.unique())

    # -- categories, and the group each one sits in ------------------------
    cat_group = None
    if groups is not None:
        groups = pd.Series(groups)
        groups.index = groups.index.map(str)
        g = groups.reindex(vals.index).astype(str)
        pairs = pd.DataFrame({"cat": vals, "grp": g}).drop_duplicates()
        dup = pairs["cat"].value_counts()
        bad = list(dup[dup > 1].index)
        if bad:
            raise ValueError(f"metadata_palette: {bad[:5]} sit in more than one "
                             f"group; a category must nest in exactly one.")
        cat_group = dict(zip(pairs["cat"], pairs["grp"]))

    if order is None:
        if cat_group is None:
            order = sorted(present)
        else:
            gs = group_order or sorted({cat_group[c] for c in present})
            order = [c for grp in gs
                     for c in sorted(c for c in present if cat_group[c] == grp)]
    else:
        order = [str(c) for c in order]
        order = [c for c in order if c in present]
        order += sorted(present - set(order))
    cats = list(order)
    cid = {c: i for i, c in enumerate(cats)}

    if cat_group is None:                     # every category its own group
        cat_group = {c: c for c in cats}
        gorder = cats[:]
    else:
        gorder = [str(x) for x in group_order] if group_order else []
        gorder = [g for g in gorder if g in set(cat_group.values())]
        for c in cats:                        # groups in order of first use
            if cat_group[c] not in gorder:
                gorder.append(cat_group[c])

    # -- palette: hue per group, lightness within it -----------------------
    members = {g: [c for c in cats if cat_group[c] == g] for g in gorder}
    pal = {}
    ng = len(gorder)
    for gi, grp in enumerate(gorder):
        h = hue0 + (arc * gi / (ng - 1) if ng > 1 else arc / 2)
        mem = members[grp]
        for mi, c in enumerate(mem):
            t = mi / (len(mem) - 1) if len(mem) > 1 else 0.0
            L = light[0] + (light[1] - light[0]) * t
            C = chroma[0] + (chroma[1] - chroma[0]) * t
            pal[cid[c]] = oklch_to_hex(f"oklch({L:.3f} {C:.3f} {h:.1f})")
    for c, hexv in (colors or {}).items():
        if str(c) in cid:
            pal[cid[str(c)]] = str(hexv)

    # -- legend: leaves merge into their group, groups into the root -------
    # A linkage built by hand rather than from a distance: the hierarchy here
    # is given (a population IS in a super-population), not inferred, and
    # faking a distance matrix to recover a tree already known would only
    # add a way for the drawn tree to disagree with the real one.
    n = len(cats)
    legend = {}
    if n > 1:
        Z, nid = [], n
        roots, sizes = [], {}
        for grp in gorder:
            mem = [cid[c] for c in members[grp]]
            node, size = mem[0], 1
            for nxt in mem[1:]:
                Z.append([node, nxt, 1.0, size + 1])
                node, size = nid, size + 1
                nid += 1
            roots.append(node)
            sizes[node] = size
        node, size = roots[0], sizes.get(roots[0], 1)
        for nxt in roots[1:]:
            Z.append([node, nxt, 2.0, size + sizes.get(nxt, 1)])
            size += sizes.get(nxt, 1)
            node = nid
            nid += 1
        counts = vals.value_counts()
        legend = dendrogram_layout(
            np.asarray(Z, dtype=float), list(range(n)), colors=pal,
            labels={cid[c]: c for c in cats},
            sizes={cid[c]: int(counts.get(c, 0)) for c in cats})
        legend["title"] = str(title if title is not None
                              else (values.name or "Category"))
        # The bands stack in the order the legend ENDS UP drawing its leaves,
        # read back from the layout rather than assumed, so the two agree even
        # if scipy orders a tie differently from the list built above.
        stack = [int(l["id"]) for l in sorted(legend["leaves"],
                                              key=lambda d: d["x"])]
    else:
        stack = [0]

    return {
        "clusters": {s: cid[c] for s, c in vals.items()},
        "cluster_colors": pal,
        "cluster_order": stack,
        "cluster_legend": legend,
        "categories": cats,
    }



@dataclass
class ModeAnalysis:
    """Result of :func:`mode_analysis`. Attributes are plain pandas/numpy."""

    runs: dict                      # {run_id: (N, K) DataFrame}, as given
    samples: list                   # the common sample order, length N
    agreement: pd.DataFrame         # (R, R) the method's own run similarity
    modes: pd.Series                # run_id -> mode id, 1 = major mode
    k: object = None                # the K these runs share
    mode_method: str = "pong"       # "pong" or "clumppling"
    mode_params: dict = field(default_factory=dict)   # its settings, in full
    detail: dict = None             # the method's own output; see mode_analysis
    cluster_kwargs: dict = field(default_factory=dict)   # for the lazy consensus
    _mode_Q: dict = field(default_factory=dict, repr=False)
    _mode_labels: dict = field(default_factory=dict, repr=False)
    _mode_sim: object = field(default=None, repr=False)
    _consensus: object = field(default=None, repr=False)

    # -- the sample-level consensus (lazy) --------------------------------
    # Finding and ordering modes never touches it: `summary`, `separation`,
    # `mode_order` and `run_order` read only the (R, R) run statistics, which
    # cost milliseconds. The (N, N) affinity and its Leiden partition cost
    # seconds to minutes, so they are built on first access instead.
    def _ensure_consensus(self):
        if self._consensus is None:
            kw = dict(self.cluster_kwargs)
            palette_kwargs = kw.pop("palette_kwargs", {})
            ids, P_list, _ = _align_runs(self.runs, self.samples)
            Q = consensus_affinity(dict(zip(ids, P_list)))
            labels = cluster_from_affinity(
                Q, resolution=kw.get("resolution", 0.0),
                noise_threshold=kw.get("noise_threshold", 0.0),
                random_state=kw.get("random_state", 0),
                verbose=kw.get("verbose", False))
            if kw.get("order_by_tree", True):
                labels = renumber_by_tree_position(Q, labels)
            self._consensus = (Q, labels,
                               coherent_cluster_palette(Q, labels, **palette_kwargs))
        return self._consensus

    @property
    def Q(self):
        """(N, N) signed consensus affinity over ALL runs. Built on first use."""
        return self._ensure_consensus()[0]

    @property
    def labels(self):
        """(N,) consensus cluster per sample, ``-1`` = noise. Built on first use."""
        return self._ensure_consensus()[1]

    @property
    def colors(self):
        """``{cluster id: "#rrggbb"}`` from the same ``Q``. Built on first use."""
        return self._ensure_consensus()[2]

    # -- the modes --------------------------------------------------------
    @property
    def n_modes(self):
        return int(self.modes.nunique())

    @property
    def mode_similarity(self):
        """(M, M) mode-level similarity -- :func:`mode_similarity` on the
        method's own run similarity (:attr:`agreement`). Cached."""
        if self._mode_sim is None:
            self._mode_sim = mode_similarity(self.agreement, self.modes)
        return self._mode_sim

    def separation(self):
        """
        Is the method actually deciding something, or splitting hairs?

        Reports the worst similarity found *inside* a mode against the best
        found *between* two modes, on the method's own statistic (pong's run
        similarity, or Clumppling's ``G' = 1 - sqrt(cost)``). The gap between
        them is the room the decision had. A wide gap means the modes would
        survive any reasonable setting; a gap near zero means they are an
        artefact of where the line happened to fall.

        Returns:
            Series: ``n_modes``, ``worst_within``, ``best_between``, ``gap``.
            ``worst_within`` is NaN when every mode is a single run,
            ``best_between`` when there is only one mode.
        """
        A = self.agreement.to_numpy()
        m = self.modes.reindex(self.agreement.index).to_numpy()
        same = m[:, None] == m[None, :]
        iu = np.triu_indices(len(m), k=1)
        within = A[iu][same[iu]]
        between = A[iu][~same[iu]]
        w = float(within.min()) if within.size else np.nan
        b = float(between.max()) if between.size else np.nan
        return pd.Series({
            "n_modes": self.n_modes,
            "worst_within": w,
            "best_between": b,
            "gap": (w - b) if (within.size and between.size) else np.nan,
        }, name=self.mode_method)

    def representative(self, mode_id):
        """The run that stands for one mode -- the method's own choice.

        pong's is the first run of the mode (in input order; pong itself uses
        memory-address order, see :mod:`~stripesankey.pong`). Clumppling's is
        the member with the lowest total alignment cost to the rest of its mode
        (``find_repr_modes``). It is the run a mode column is collapsed to, and
        the reference every other member is permuted onto for
        ``collapse="mean"``.
        """
        return self.detail["representatives"][int(mode_id)]

    def mode_role(self, mode_id):
        """``"major"``, ``"minor"`` or ``"only"`` -- what kind of mode this is.

        Both methods number modes by descending run count, so id 1 is the
        *major mode* and every other id is a minor one. ``"only"`` is the
        unimodal case: with a single mode there is no minor mode for "major"
        to be contrasted with, and saying so would wrongly imply a split.
        """
        if self.n_modes == 1:
            return "only"
        return "major" if int(mode_id) == 1 else "minor"

    def mode_caption(self, mode_id, collapse="representative"):
        """One line of provenance for a mode column: role, evidence, source run.

        What a reader of a mode-axis figure needs in order to weigh the column
        in front of them -- whether it is the ensemble's majority answer, how
        many of the replicates back it, and which run was collapsed down to
        draw it. Used as the ``column_sublabels`` text by :meth:`stripe`.
        """
        mode_id = int(mode_id)
        n = int((self.modes == mode_id).sum())
        R = len(self.modes)
        src = (f"rep. {self.representative(mode_id)}"
               if collapse == "representative" else f"mean of {n}")
        return (f"{self.mode_role(mode_id)} mode · {src} · "
                f"{n} of {R} runs")

    def mode_order(self, by="similarity"):
        """
        The left-to-right order to draw the modes in.

        Args:
            by: ``"similarity"`` (default) -- seriate on
                :attr:`mode_similarity`, so adjacent columns are the modes the
                method itself finds most alike, which keeps ribbon crossings at
                a boundary meaningful rather than incidental. ``"size"`` --
                mode id order, i.e. descending run count, the order pong and
                Clumppling list them in.

        Returns:
            list of mode ids.
        """
        if by == "size":
            return sorted(int(m) for m in set(self.modes.tolist()))
        if by == "similarity":
            return _seriate(self.mode_similarity)
        raise ValueError(f"mode_order(by={by!r}): expected 'similarity' or 'size'")

    def run_order(self, by="similarity", representative_first=True):
        """
        Run ids grouped by mode -- the column order :meth:`stripe` draws in, so
        mode boundaries are the only places the ribbons are allowed to scramble.

        Args:
            by: how to order the modes; see :meth:`mode_order`.
            representative_first: put each mode's representative at the left of
                its block, nearest the previous boundary.
        """
        order = []
        for m in self.mode_order(by=by):
            members = list(self.modes[self.modes == m].index)
            if representative_first and len(members) > 1:
                rep = self.representative(m)
                members = [rep] + [r for r in members if r != rep]
            order.extend(members)
        return order

    # -- tables -----------------------------------------------------------
    def summary(self):
        """One row per mode, in the method's own terms.

        ``"pong"``: ``avg_sim_within``, the "Avg sim within" of pong's
        ``result_summary.txt``; pong's "Avg sim between modes" is in
        ``.attrs["avg_sim_between"]``. ``"clumppling"``: ``cost`` and
        ``performance``, the columns of Clumppling's ``mode_stats.txt``. So
        the table can be checked line for line against the original program.
        """
        stats = self.detail["mode_stats"]
        rows = []
        for m in sorted(int(x) for x in self.modes.unique()):
            members = list(self.modes[self.modes == m].index)
            row = {
                "mode": m,
                "role": self.mode_role(m),
                "n_runs": len(members),
                "runs": " ".join(map(str, members)),
                "representative": self.representative(m),
            }
            s = stats.loc[f"M{m}"]
            if self.mode_method == "pong":
                row["avg_sim_within"] = s["AvgSimWithin"]
            else:
                row["cost"] = s["Cost"]
                row["performance"] = s["Performance"]
            rows.append(row)
        out = pd.DataFrame(rows).set_index("mode")
        if self.mode_method == "pong":
            out.attrs["avg_sim_between"] = self.detail["avg_sim_between"]
        return out

    def cluster_table(self):
        """One row per consensus cluster: size and its own cohesion in ``Q``."""
        Cq = coarse_affinity(self.Q, self.labels)
        sizes = coarse_sizes(self.labels)
        df = pd.DataFrame({"n": sizes, "cohesion": pd.Series(np.diag(Cq), index=Cq.index)})
        df.index.name = "cluster"
        n_noise = int((np.asarray(self.labels) == -1).sum())
        if n_noise:
            df.loc[-1] = [n_noise, np.nan]
        return df

    # -- per-mode consensus ----------------------------------------------
    def mode_Q(self, mode_id):
        """The consensus affinity built from one mode's runs only.

        ``self.Q`` pools every run and so shows what survives the disagreement;
        this shows what a single mode on its own claims. Cached.
        """
        mode_id = int(mode_id)
        if mode_id not in self._mode_Q:
            members = list(self.modes[self.modes == mode_id].index)
            sub = {r: self.runs[r] for r in members}
            ids, P_list, _ = _align_runs(sub, self.samples)
            self._mode_Q[mode_id] = consensus_affinity(dict(zip(ids, P_list)))
        return self._mode_Q[mode_id]

    def mode_labels(self, mode_id, **kw):
        """Consensus clusters this mode alone would give.

        Cached on ``(mode_id, kw)``: Leiden on a dense N x N signed graph is by
        far the most expensive step here, and :meth:`mode_agreement` asks for
        every mode's labels.
        """
        key = (int(mode_id), tuple(sorted(kw.items())))
        if key not in self._mode_labels:
            self._mode_labels[key] = cluster_from_affinity(
                self.mode_Q(mode_id), **kw)
        return self._mode_labels[key]

    def mode_agreement(self, **kw):
        """
        (M, M) DataFrame of adjusted Rand index between the partitions each mode
        implies on its own.

        This is the number that says whether a mode split matters. Two modes can
        differ enough to be separate modes and still agree on 97% of the
        partition -- pong and Clumppling report the split either way; this says
        how much of the answer actually moves.
        """
        from sklearn.metrics import adjusted_rand_score

        ms = sorted(self.modes.unique())
        lab = {m: self.mode_labels(m, **kw) for m in ms}
        A = np.eye(len(ms))
        for i, a in enumerate(ms):
            for j, b in enumerate(ms):
                if i < j:
                    A[i, j] = A[j, i] = adjusted_rand_score(lab[a], lab[b])
        return pd.DataFrame(A, index=[f"M{m}" for m in ms], columns=[f"M{m}" for m in ms])

    def instability(self, normalise=True):
        """
        Per-sample score: how much the modes disagree about **this** sample.

        For every pair of modes, the mean absolute difference between the two
        modes' affinity rows for sample i, weighted by the two modes' run
        counts. High = this sample's relationships change depending on which
        mode a run landed in; ~0 = every mode places it the same way and the
        split is about other samples entirely.

        Args:
            normalise: divide by the largest score, so the top sample is 1.0.
                Set False to keep the raw affinity units.

        Returns:
            Series indexed by sample id, descending. All zero when there is
            only one mode.
        """
        ms = sorted(self.modes.unique())
        n = len(self.samples)
        if len(ms) < 2:
            return pd.Series(np.zeros(n), index=self.samples,
                             name="instability")
        sizes = {m: int((self.modes == m).sum()) for m in ms}
        acc = np.zeros(n)
        wsum = 0.0
        for i, a in enumerate(ms):
            for b in ms[i + 1:]:
                w = sizes[a] * sizes[b]
                acc += w * np.abs(self.mode_Q(a) - self.mode_Q(b)).mean(axis=1)
                wsum += w
        score = acc / wsum
        if normalise and score.max() > 0:
            score = score / score.max()
        return pd.Series(score, index=self.samples,
                         name="instability").sort_values(ascending=False)

    # -- collapsing a mode to one column ----------------------------------
    def mode_usage(self, mode_id, collapse="representative"):
        """
        One (N, K) usage matrix standing for a whole mode.

        Args:
            mode_id: which mode.
            collapse: ``"representative"`` (default) -- the mode's
                representative run, unchanged. This is what pong draws, and it
                involves no alignment at all: the numbers drawn are a real
                run's numbers. ``"mean"`` -- every run of the mode permuted
                onto the representative by the method's own cluster matching
                and averaged (Clumppling's eq. 14; for pong, its Munkres
                matching). Smoother, but the column is then a construct rather
                than a run anyone fitted.

        Returns:
            DataFrame (N x K), sample index, ``MC1..`` columns.
        """
        if collapse == "mean":
            return self.detail["avg_Q"][int(mode_id)].copy()
        if collapse != "representative":
            raise ValueError(f"collapse={collapse!r}: expected "
                             "'representative' or 'mean'")
        rep = self.representative(mode_id)
        _ids, (P,), samples = _align_runs({rep: self.runs[rep]}, self.samples)
        return pd.DataFrame(P, index=samples,
                            columns=[f"MC{t}" for t in range(1, P.shape[1] + 1)])

    def collapse_report(self):
        """
        Per run: its mode, whether it is the representative, and how similar
        it is to that representative on the method's own statistic -- how well
        the column that stands for a mode stands for each of its runs.
        """
        rows = []
        for m in sorted(self.modes.unique()):
            rep = self.representative(m)
            for rid in self.modes[self.modes == m].index:
                rows.append({"mode": int(m), "run": rid,
                             "representative": rid == rep,
                             f"{self.mode_method}_to_representative":
                                 float(self.agreement.loc[rid, rep])})
        return pd.DataFrame(rows).set_index(["mode", "run"])

    # -- visualisation ----------------------------------------------------
    def payload(self, by="mode", *, order=None, mode_order="similarity",
                collapse="representative", label_modes=True, clusters=None):
        """
        The ``sankey_data`` dict for a mode-axis or run-axis StripeSankey.

        The widget indexes its columns by integer, so column *i* is handed to it
        as pseudo-K ``i + 1`` and given its real name back through
        ``column_labels`` -- the axis is the only thing that changes. Every other
        part of the renderer (census nodes, count-accurate ribbons,
        crossing-minimised ordering, OKLCH lineage) is the one used for the K
        axis.

        Args:
            by: ``"mode"`` -- one column per mode, each collapsed by
                ``collapse``; every ribbon is then a mode-to-mode disagreement
                rather than a replicate. ``"run"`` -- one column per run,
                grouped by mode.
            order: explicit column order (mode ids when ``by="mode"``, run ids
                when ``by="run"``); overrides ``mode_order``.
            mode_order: how to order the modes; see :meth:`mode_order`.
            collapse: ``by="mode"`` only; see :meth:`mode_usage`.
            label_modes: append the mode id to a run-axis column heading.
            clusters: ``{sample id: int}`` to colour by instead of
                :attr:`labels`. Anything but ``None`` also means the sample
                consensus is never built, which is the expensive part of this
                class.

        Returns:
            ``(sankey_data, column_labels, column_sublabels)``. The third is the
            small grey qualifier line under each heading -- for ``by="mode"``
            :meth:`mode_caption`; for ``by="run"``, that run's mode role and
            whether it is the representative.
        """
        if by not in ("run", "mode"):
            raise ValueError(f"payload(by={by!r}): expected 'mode' or 'run'")

        if by == "run":
            cols = list(order or self.run_order(by=mode_order))
            ids, P_list, samples = _align_runs({r: self.runs[r] for r in cols},
                                               self.samples)
            heads = [f"{r} · M{int(self.modes[r])}" if label_modes else str(r)
                     for r in ids]
            reps = {self.representative(m) for m in set(self.modes.tolist())}
            subs = [self.mode_role(self.modes[r])
                    + (" mode · representative" if r in reps else " mode")
                    for r in ids]
        else:
            cols = [int(m) for m in (order or self.mode_order(by=mode_order))]
            frames = [self.mode_usage(m, collapse=collapse) for m in cols]
            samples = list(frames[0].index)
            P_list = [f.to_numpy() for f in frames]
            ids = [f"M{m}" for m in cols]
            # One column per mode, so the K every column shares goes on the
            # heading and what separates the columns -- which mode, backed by
            # what -- goes under it.
            kk = "" if self.k is None else f"K = {self.k} · "
            heads = [f"{kk}M{m}" for m in cols]
            subs = [self.mode_caption(m, collapse=collapse) for m in cols]

        theta, labels, sublabels = {}, {}, {}
        for col, (P, head, sub) in enumerate(zip(P_list, heads, subs), start=1):
            # 4 decimals, as the k view sends them: finer than a pixel
            theta[str(col)] = {s: [round(float(v), 4) for v in row]
                               for s, row in zip(samples, P)}
            labels[str(col)] = head
            sublabels[str(col)] = sub
        return {
            "theta": theta,
            "k_range": list(range(1, len(P_list) + 1)),
            "clusters": ({
                "sample_to_cluster": {str(s): int(c) for s, c in clusters.items()},
                "n_clusters": int(len({int(c) for c in clusters.values()
                                       if int(c) != -1})),
            } if clusters is not None else {
                "sample_to_cluster": {s: int(c) for s, c in zip(samples, self.labels)},
                "n_clusters": int(len({int(c) for c in self.labels if c != -1})),
            }),
            "metadata": {
                "total_samples": len(samples),
                "axis": by,
                "k": self.k,
                "mode_method": self.mode_method,
                "columns": ids,
                "modes": {r: int(self.modes[r]) for r in self.modes.index},
                "collapse": collapse if by == "mode" else None,
                "representatives": {int(m): self.representative(m)
                                    for m in sorted(set(self.modes.tolist()))},
                "roles": {int(m): self.mode_role(m)
                          for m in sorted(set(self.modes.tolist()))},
            },
        }, labels, sublabels

    def stripe(self, by="mode", *, order=None, mode_order="similarity",
               collapse="representative", metadata_df=None, hover_field=None,
               width=1400, height=760, save_path=None, legend=True,
               label_modes=True, sublabels=True, colorby=None, **kwargs):
        """
        One StripeSankey column per mode, or per run.

        ``by="mode"`` (default) -- each mode collapsed to one column, so every
        ribbon is a mode-to-mode disagreement and nothing on the page is a
        replicate. This is pong's per-mode barplot summary redrawn as one
        connected figure.

        ``by="run"`` -- one column per run, grouped by mode. Inside a mode the
        ribbons run flat: replicate runs place every sample the same way, and
        the only thing that changed is which integer each component was given,
        which the layout absorbs. At a mode boundary a block of ribbons crosses
        -- those samples, named by :meth:`instability`, are what the modes
        disagree about.

        Args:
            by: ``"mode"`` or ``"run"``; see :meth:`payload`.
            order: explicit column order, overriding ``mode_order``.
            mode_order: ``"similarity"`` (default) or ``"size"``.
            collapse: ``by="mode"`` only -- ``"representative"`` (default) or
                ``"mean"``; see :meth:`mode_usage`.
            metadata_df: sample-indexed metadata for hover composition.
            hover_field: metadata column(s) to break down on hover.
            colorby: colour the bands by a metadata field instead of by the
                consensus clusters -- a column name of ``metadata_df``, or a
                ready-made :func:`metadata_palette` dict. The geometry is
                untouched, so the two colourings of one K are the same figure
                twice. Building the sample consensus is skipped on this path.
            legend: draw the consensus-cluster dendrogram in the left column,
                built from the same ``Q`` the colours come from. With
                ``colorby`` it is that field's own legend instead.
            sublabels: print the qualifier line under each column heading.
            save_path: also write a self-contained interactive .html here.
            **kwargs: forwarded to ``StripeSankeyInline``.

        Returns:
            ``StripeSankeyInline``.
        """
        from .stripesankey import StripeSankeyInline, save_widget_html

        pal = None
        if colorby is not None:
            if isinstance(colorby, dict):
                pal = colorby
            else:
                if metadata_df is None:
                    raise ValueError(f"stripe(colorby={colorby!r}) needs "
                                     "metadata_df to read that column from.")
                if colorby not in metadata_df.columns:
                    raise KeyError(f"stripe(colorby={colorby!r}): not a column "
                                   f"of metadata_df ({list(metadata_df.columns)})")
                pal = metadata_palette(metadata_df[colorby], title=str(colorby))

        data, column_labels, column_sublabels = self.payload(
            by, order=order, mode_order=mode_order, collapse=collapse,
            label_modes=label_modes,
            clusters=(pal["clusters"] if pal else None))
        opts = dict(sankey_data=data, mode="cluster_prox",
                    width=width, height=height,
                    cluster_colors=(pal["cluster_colors"] if pal else self.colors),
                    column_labels=column_labels,
                    column_sublabels=(column_sublabels if sublabels else {}))
        if pal:
            opts["cluster_order"] = pal["cluster_order"]
            if legend and pal["cluster_legend"]:
                opts["cluster_legend"] = pal["cluster_legend"]
        elif legend and len(self.colors) > 1:
            from .cluster_dendrogram import dendrogram_layout
            Cq = coarse_affinity(self.Q, self.labels)
            opts["cluster_legend"] = dendrogram_layout(
                coarse_linkage(Cq), list(Cq.index),
                colors=self.colors, sizes=coarse_sizes(self.labels).to_dict())
        if metadata_df is not None:
            md = metadata_df.copy()
            md.index = md.index.map(str)
            opts["metadata"] = {s: {c: _jsonable(v) for c, v in row.items()}
                                for s, row in md.iterrows()}
        if hover_field is not None:
            opts["hover_field"] = hover_field
        opts.update(kwargs)

        w = StripeSankeyInline(**opts)
        if save_path:
            save_widget_html(w, save_path)
        return w


def _jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "NA"
    return str(v)


# --------------------------------------------------------------------------
# (4) the one-call entry point
# --------------------------------------------------------------------------
def consensus_from_runs(runs, samples=None, *, resolution=0.0,
                        noise_threshold=0.0, random_state=0,
                        order_by_tree=True, **palette_kwargs):
    """
    The sample-level consensus, computed from **any** set of runs and returned
    on its own.

    :func:`mode_analysis` computes this internally from the runs it was given,
    which means the answer depends on *which ensemble you handed it* -- and it
    should, since "what is stable" is only a question about a particular set of
    models. That does make two figures disagree when they were built from
    different ensembles, which is a presentation problem rather than a
    statistical one. On the 1kg_p3 example:

    ======================================== ========= ==========
    ensemble                                  members   clusters
    ======================================== ========= ==========
    one representative run per K (K=2..8)         7          4
    the 8 replicate runs at K=4                   8          4
    the 8 replicate runs at K=6 or K=7            8          5
    the full grid, 7 K x 8 runs                  56          4
    ======================================== ========= ==========

    The full grid agrees with the per-K route almost exactly (ARI 0.999); the
    single-K run ensembles are the outliers (ARI ~0.95 against either), because
    they resolve one extra cluster -- the 64 near-unadmixed PEL/MXL -- that
    pooling across K washes out, there being no Native American component at all
    at K = 2 or 3.

    Pass the result to ``mode_analysis(..., clusters=...)`` when several figures
    should share one labelling and one palette.

    Args:
        runs: ``{run_id: (N, K) usage}``. K may differ between runs; the
            chance correction handles that, which is the whole point of
            :func:`~stripesankey.mr_consensus.consensus_affinity`.
        samples: common sample order to reindex DataFrames onto.
        resolution, noise_threshold, random_state, order_by_tree,
        **palette_kwargs: as in :func:`mode_analysis`.

    Returns:
        ``{"Q", "labels", "colors", "samples"}``.
    """
    ids, P_list, samples = _align_runs(runs, samples)
    Q = consensus_affinity(dict(zip(ids, P_list)))
    labels = cluster_from_affinity(Q, resolution=resolution,
                                   noise_threshold=noise_threshold,
                                   random_state=random_state, verbose=False)
    if order_by_tree:
        labels = renumber_by_tree_position(Q, labels)
    return {"Q": Q, "labels": labels, "samples": samples,
            "colors": coherent_cluster_palette(Q, labels, **palette_kwargs)}


def mode_analysis(runs, *, mode_method="pong", mode_params=None, samples=None,
                  k=None, clusters=None, cluster=True, resolution=0.0,
                  noise_threshold=0.0, random_state=0, order_by_tree=True,
                  verbose=True, **palette_kwargs):
    """
    Replicate runs at one K -> modes, consensus clusters, and a mode-axis figure.

    Runs one of the two published mode-detection methods on the runs, then
    :func:`~stripesankey.mr_consensus.consensus_affinity` over every run ->
    Leiden on the signed affinity -> an OKLCH palette from that same affinity.
    The consensus is taken over *all* runs, not just the major mode, so the
    clusters it reports are the ones every mode agrees on; use
    :meth:`ModeAnalysis.mode_Q` for what one mode says on its own.

    Args:
        runs: ``{run_id: (N, K) usage}`` -- sample x component DataFrames
            (index = sample id) or arrays on a common sample order, every
            replicate at one K. :func:`load_pong_filemap` and
            :func:`~stripesankey.load_runs` both return exactly this. Their
            order is the order ties are broken in.
        mode_method: ``"pong"`` (default) or ``"clumppling"`` -- which
            published method decides the modes.

            * ``"pong"`` -- Behr et al. (2016), ported in
              :mod:`~stripesankey.pong`: Munkres-matched cluster similarity
              between every pair of runs, an edge where it is above 0.97, and
              the maximal cliques as modes. Reproduces pong's modes on its own
              1000 Genomes example at every K.
            * ``"clumppling"`` -- Liu et al. (2024), ported in
              :mod:`~stripesankey.clumppling`: align each pair of runs, score
              it by ``||P - alpha(Q)||_F**2 / (2N)``, test the graph of
              normalised similarities for community structure with a
              Tracy-Widom test, then partition it with Louvain. **Its defaults
              find no structure in a small ensemble**: the Tracy-Widom test is
              asymptotic, and at R = 8 runs per K on the 1000 Genomes example
              it finds none at any K, so every K is one mode. Clumppling's own
              ``examples/align_1kG.sh``, for that dataset, passes
              ``--test_comm F --cd_res 1.05`` -- here
              ``mode_params={"test_comm": False, "res": 1.05}`` -- which finds
              8 / 8 / 7+1 / 8 / 5+3 / 4+4 / 7+1 across K = 2..8. Measured on
              ensembles built from those runs (two modes split 50/50, 75/25 or
              7/1, label-switched, with and without noise), the test never
              found structure at R <= 8, found it only for the 50/50 split at
              R = 10, and always found it from R = 12.

        mode_params: the method's own settings; anything left out keeps the
            original program's default.

            * pong: ``sim_threshold`` (``-s``, 0.97) and ``dist_metric``
              (``--dist_metric``: ``"jaccard"``, ``"G"``, ``"sum_squared"``
              or ``"percent"``).
            * Clumppling: ``res`` (``--cd_res``, 1.0), ``test_comm``
              (``--test_comm``, True), ``min_threshold`` (``--comm_min``,
              1e-6), ``max_threshold`` (``--comm_max``, 1e-2) and
              ``random_state`` (``--random_seed``; default this call's
              ``random_state``, so the Louvain run is repeatable).

        samples: common sample order to reindex onto.
        k: the K these runs share, recorded for labelling. Inferred from the
            runs' width.
        resolution: Constant Potts tau for the sample clustering. ``0.0`` =
            "group samples that co-occur above chance" -- meaningful only
            because the affinity is chance-corrected.
        noise_threshold: samples weakly attached to their own cluster become
            ``-1``.
        order_by_tree: number clusters by their position in their own
            dendrogram rather than by size, so neighbouring ids are
            neighbouring clusters.
        clusters: use this sample labelling instead of computing one from these
            runs -- either the dict :func:`consensus_from_runs` returns, or a
            bare label array/Series on ``samples``. The consensus is a property
            of the ensemble it was computed from, so the runs at one K and the
            sweep over K=2..8 do **not** otherwise give the same clusters (4
            against 5 on the 1000 Genomes example). Pass a shared labelling
            when several figures must agree.
        cluster: build the (N, N) sample-level consensus now (default).
            ``False`` defers it to first use of :attr:`~ModeAnalysis.Q`,
            :attr:`~ModeAnalysis.labels`, :attr:`~ModeAnalysis.colors` or
            :meth:`~ModeAnalysis.stripe`. Finding and ordering modes never
            needs it. Forced on by ``verbose``, which prints the cluster count.
        random_state: seeds the Leiden runs, and Clumppling's Louvain unless
            ``mode_params`` sets its own.
        verbose: print the mode table as it is found.
        **palette_kwargs: forwarded to
            :func:`~stripesankey.mr_consensus.lineage_palette`.

    Returns:
        :class:`ModeAnalysis`. Its ``detail`` is the method's own output --
        for pong, :func:`~stripesankey.pong.pong_modes`; for Clumppling,
        :func:`~stripesankey.clumppling.clumppling_modes` -- with
        ``agreement``, the run similarity the method decided on, added.
    """
    params = _mode_params(mode_method, mode_params)
    ids, P_list, samples = _align_runs(runs, samples)
    widths = {P.shape[1] for P in P_list}
    if len(widths) != 1:
        raise ValueError(f"modes are found among runs at one K; got K = {sorted(widths)}")
    if k is None:
        k = int(widths.pop())

    P_by_id = dict(zip(ids, P_list))
    detail = _detect(P_by_id, samples, mode_method, params, random_state)

    ma = ModeAnalysis(runs={r: runs[r] for r in ids}, samples=samples,
                      agreement=detail["agreement"], modes=detail["modes"], k=k,
                      mode_method=mode_method, mode_params=params, detail=detail,
                      cluster_kwargs=dict(resolution=resolution,
                                          noise_threshold=noise_threshold,
                                          random_state=random_state,
                                          order_by_tree=order_by_tree,
                                          verbose=verbose,
                                          palette_kwargs=palette_kwargs))
    if clusters is not None:
        if isinstance(clusters, dict):
            ma._consensus = (clusters.get("Q"), np.asarray(clusters["labels"]),
                             clusters.get("colors") or {})
        else:
            lab = np.asarray(getattr(clusters, "to_numpy", lambda: clusters)())
            if lab.shape[0] != len(samples):
                raise ValueError(f"clusters has {lab.shape[0]} labels, expected "
                                 f"{len(samples)}")
            ma._consensus = (None, lab, {})
    elif cluster:
        ma._ensure_consensus()
    if (mode_method == "clumppling" and ma.n_modes == 1 and len(ids) > 2
            and detail["report"].get("has_comm_struc") is False):
        warnings.warn(
            f"clumppling: the Tracy-Widom pre-test found no community structure "
            f"among {len(ids)} runs, so every run is one mode. That test needs "
            f"about 12 runs: on ensembles built from pong's 1000 Genomes runs it "
            f"never found two clearly separate modes at 8 runs or fewer, and "
            f"always did from 12. Clumppling's authors pass "
            f"mode_params={{'test_comm': False, 'res': 1.05}} for that dataset, "
            f"which has 8 runs per K.",
            stacklevel=2)
    if verbose:
        labels, colors = ma.labels, ma.colors     # forces the consensus
        n_noise = int((labels == -1).sum())
        print(f"K={k}: {len(ids)} runs -> {ma.n_modes} mode(s) "
              f"[{_method_note(mode_method, params, detail)}]")
        print(ma.summary().to_string())
        _sep = ma.separation()
        if ma.n_modes > 1:
            print(f"separation: worst within {_sep['worst_within']:.4f} vs best "
                  f"between {_sep['best_between']:.4f} -> gap {_sep['gap']:.4f}")
        print(f"consensus over all runs: {len(colors)} cluster(s)"
              + (f", {n_noise} sample(s) noise" if n_noise else ""))
    return ma


def _record(ma):
    """
    What ``sweep`` keeps about one k's modes in ``results/modes.json``: the
    method's decision (each run's mode, each mode's representative) and the
    (R, R) run similarity it decided on. That is everything the mode view
    draws from, so the figure shows the modes ``sweep`` reported -- it never
    detects them again, which for Clumppling (a Louvain run) could differ.
    """
    ids = list(ma.agreement.index)
    mode_ids = sorted(int(m) for m in set(ma.modes.tolist()))
    return {
        "n_runs": len(ids),
        "sizes": [int((ma.modes == m).sum()) for m in mode_ids],
        "representatives": {str(m): str(ma.representative(m)) for m in mode_ids},
        "modes": {str(r): int(ma.modes[r]) for r in ids},
        "agreement": [[round(float(v), 6) for v in row]
                      for row in ma.agreement.to_numpy()],
    }


def _single_record(run):
    """:func:`_record` for a k with one run: one mode, nothing decided."""
    return {"n_runs": 1, "sizes": [1], "representatives": {"1": str(run)},
            "modes": {str(run): 1}, "agreement": [[1.0]]}


def _from_record(runs, rec, mode_method, mode_params, *, samples=None, k=None):
    """A :class:`ModeAnalysis` rebuilt from a :func:`_record`, with no detection."""
    order = list(rec["modes"])
    if sorted(map(str, runs)) != sorted(order):
        raise ValueError(f"the runs given are {sorted(map(str, runs))}; the "
                         f"record is for {sorted(order)}")
    ids, _P, samples = _align_runs({r: runs[r] for r in order}, samples)
    agreement = pd.DataFrame(np.asarray(rec["agreement"], dtype=float),
                             index=ids, columns=ids)
    modes = pd.Series({r: int(rec["modes"][r]) for r in ids}, name="mode")
    reps = {int(m): r for m, r in rec["representatives"].items()}
    return ModeAnalysis(runs={r: runs[r] for r in ids}, samples=samples,
                        agreement=agreement, modes=modes, k=k,
                        mode_method=mode_method, mode_params=dict(mode_params or {}),
                        detail={"representatives": reps, "agreement": agreement})


def modestripe(runs, by="mode", *, mode_method="pong", mode_params=None,
               samples=None, k=None, mode_order="similarity",
               collapse="representative", metadata_df=None, hover_field=None,
               colorby=None, save_path=None, width=1400, height=760,
               verbose=True, **kwargs):
    """
    One call, one figure: replicate runs in, mode- or run-axis StripeSankey out.

    :func:`mode_analysis` followed by :meth:`ModeAnalysis.stripe`, for runs
    held in memory. Runs kept in a base folder are drawn with
    ``ss.stripesankey(base, modes_at=k)`` instead. Returns
    ``(widget, ModeAnalysis)`` so the tables are still reachable.

    Args:
        by: ``"mode"`` (one column per mode) or ``"run"`` (one per run).
        mode_method, mode_params: see :func:`mode_analysis`.
        mode_order, collapse, colorby: see :meth:`ModeAnalysis.stripe`.
    """
    ma = mode_analysis(runs, mode_method=mode_method, mode_params=mode_params,
                       samples=samples, k=k, verbose=verbose)
    w = ma.stripe(by, mode_order=mode_order, collapse=collapse,
                  metadata_df=metadata_df, hover_field=hover_field,
                  colorby=colorby, width=width, height=height,
                  save_path=save_path, **kwargs)
    return w, ma
