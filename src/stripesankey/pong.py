"""
A port of pong's mode-detection step, for use on the run axis.

Mode detection is not this package's contribution, so this module reproduces
the published method of

    Behr AA, Liu KZ, Liu-Fang G, Nakka P, Ramachandran S (2016) pong: fast
    analysis and visualization of latent clusters in population genetic data.
    *Bioinformatics* 32(18):2817-2823.

as implemented in ``ramachandran-lab/pong`` v1.5 (``master``, commit
``bd5f65a``), so that the modes reported here are the modes that tool reports
and can be cited as such. Function names match the originals --
``cluster_dist`` (``dist_metrics.py``), ``match_clusters`` and ``clump``
(``cm.py``) -- to keep the port auditable line by line.

The method, in order
--------------------
1. **Compare every pair of clusters** of two runs at the same K
   (``cluster_dist``). The default metric, ``"jaccard"``, keeps only the
   individuals with at least ``0.1 / K`` membership in either cluster and
   scores ``1 - ||a - b||_2 / sqrt(2 n)`` over those ``n``. ``"G"`` (CLUMPP's
   G' on one column), ``"sum_squared"`` and ``"percent"`` are pong's
   alternatives.
2. **Match the clusters** of the two runs by maximum-weight bipartite
   matching (Munkres) and take the **mean similarity of the matched pairs**.
   That mean is the run-to-run similarity pong prints as "Avg sim".
3. **Join two runs when that similarity is above** ``sim_threshold``
   (0.97, strictly greater).
4. **Modes are the maximal cliques** of that graph, largest first. If they
   overlap -- a run similar enough to two groups that are not similar enough
   to each other -- pong's greedy algorithm (``-g``) takes the largest clique,
   removes its runs, finds the cliques of what is left, and repeats.
5. **Summarise**: the first run of each clique represents it, the largest
   clique is the *major mode*, "Avg sim within" is the mean similarity over
   every pair inside a mode, and "Avg sim between modes" the mean similarity
   between the modes' representatives.

Deviations, all deliberate and all listed
-----------------------------------------
* **Run order is input order, not memory-address order.** pong keys each run
  by ``str(id(run))`` -- where CPython happened to allocate it -- and sorts by
  that string. So "the first run of a clique", which is pong's representative,
  and the order of two equal-size cliques change from one pong process to the
  next. Running pong's own ``cm.clump`` twice on its bundled 1000 Genomes
  example gave ``k2r3``, ``k3r6``, ``k4r1`` as representatives one time and
  ``k2r1``, ``k3r8``, ``k4r4`` the next, with identical modes. This port uses
  the order the runs were given in, so the representative is stable. **Mode
  memberships and every similarity are unaffected** -- they do not depend on
  the order.
* **Equal-size cliques are ordered by their first run's input position.** pong
  keeps networkx's enumeration order there, which inherits the memory-address
  order above.
* **Munkres is** :func:`scipy.optimize.linear_sum_assignment`. Both return an
  optimal matching, so the mean similarity is identical; the permutation can
  differ only between matchings of exactly equal total.
* **The greedy fallback runs without asking.** pong stops to ask on the
  terminal unless ``-g`` is passed; a library cannot, so it proceeds as ``-g``
  does and says so in ``report`` and with a warning.
* **Rows are normalised to sum to 1.** pong reads the Q matrix as it is, which
  is already normalised for ADMIXTURE or STRUCTURE output (to the 6 decimals
  they print). NMF or LDA usage matrices are not, and pong's metrics assume
  memberships in [0, 1].
* **Two empty clusters score 1, not NaN.** With ``"jaccard"``, if no
  individual reaches ``0.1 / K`` in either cluster, pong divides 0 by 0. Both
  clusters are then empty, which is agreement.

Across-K alignment (pong's "hybrid nodes" and ``align_perms_across_K``) is not
ported: it belongs to alignment across K, which StripeSankey handles as layout,
not to mode detection.

Validated on pong's bundled 1000 Genomes Phase 3 example (ADMIXTURE, 2,426
individuals, K = 2..8, 8 runs per K) against pong's own ``cm.clump`` and its
``result_summary.txt``: the modes are 8 / 8 / 7+1 / 8 / 5+2+1 / 4+2+2 / 7+1 on
both sides with the same members, every "Avg sim within" agrees to the 6
decimals pong prints, and every pairwise run similarity agrees to 2e-16 on the
raw Q matrices -- to 7e-9 after the row normalisation above, since ADMIXTURE's
6-decimal rows sum to 1 only within 2e-6. The check is
``test/validate_pong_port.py``.

Needs ``networkx`` (a core dependency), imported lazily.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

__all__ = [
    "DIST_METRICS",
    "cluster_dist",
    "match_clusters",
    "run_sim",
    "clump",
    "pong_modes",
]

#: pong's ``--dist_metric`` choices.
DIST_METRICS = ("jaccard", "G", "sum_squared", "percent")


# --------------------------------------------------------------------------
# step 1: cluster-to-cluster similarity   (dist_metrics.py)
# --------------------------------------------------------------------------
def cluster_dist(c1, c2, K, dist_metric="jaccard"):
    """Similarity of one cluster of one run to one cluster of another --
    ``dist_metrics.cluster_dist``. Despite the name it is a similarity: 1 means
    identical membership columns.

    Args:
        c1, c2: (N,) membership columns.
        K: the number of clusters, which sets the ``"jaccard"`` cut-off
            ``0.1 / K``.
        dist_metric: ``"jaccard"`` (pong's default), ``"G"``,
            ``"sum_squared"`` or ``"percent"``.
    """
    c1 = np.asarray(c1, dtype=np.float64)
    c2 = np.asarray(c2, dtype=np.float64)
    n = c1.shape[0]
    if dist_metric == "sum_squared":
        return float(1 - np.sum((c1 - c2) ** 2) / n)
    if dist_metric == "percent":
        return float(1 - np.sum(np.abs(c1 - c2)) / n)
    if dist_metric == "G":
        return float(1 - np.sqrt(np.sum((c1 - c2) ** 2)) / np.sqrt(2 * n))
    if dist_metric == "jaccard":
        keep = (c1 + c2) >= 0.1 / K
        m = int(keep.sum())
        if m == 0:                       # both clusters empty: pong gives 0/0
            return 1.0
        d = c1[keep] - c2[keep]
        return float(1 - np.sqrt(np.sum(d ** 2)) / np.sqrt(2 * m))
    raise ValueError(f"dist_metric={dist_metric!r}: expected one of {DIST_METRICS}")


def match_clusters(P, Q, dist_metric="jaccard"):
    """Every cluster of ``P`` against every cluster of ``Q`` --
    ``cm.match_clusters`` at fixed K, as a (K, K) array: ``[a, b]`` is
    :func:`cluster_dist` of ``P``'s cluster ``a`` and ``Q``'s cluster ``b``."""
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    if P.shape != Q.shape:
        raise ValueError(f"pong compares runs at one K: got {P.shape} and {Q.shape}")
    K = P.shape[1]
    if dist_metric == "jaccard":
        # The same arithmetic as cluster_dist, for all K*K pairs at once.
        S = np.empty((K, K))
        for a in range(K):
            keep = (P[:, [a]] + Q) >= 0.1 / K            # (N, K)
            d2 = np.where(keep, (P[:, [a]] - Q) ** 2, 0.0).sum(axis=0)
            m = keep.sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                S[a] = np.where(m > 0, 1 - np.sqrt(d2) / np.sqrt(2 * m), 1.0)
        return S
    return np.array([[cluster_dist(P[:, a], Q[:, b], K, dist_metric)
                      for b in range(K)] for a in range(K)])


# --------------------------------------------------------------------------
# step 2: run-to-run similarity   (cm.clump, the Munkres block)
# --------------------------------------------------------------------------
def run_sim(P, Q, dist_metric="jaccard"):
    """
    pong's similarity of two runs: match their clusters one-to-one so the total
    cluster similarity is as large as possible, and average the matched pairs.

    Returns:
        ``(sim, perm)`` -- ``perm[a]`` is the cluster of ``Q`` matched to
        cluster ``a`` of ``P``, so ``Q[:, perm]`` is ``Q`` aligned onto ``P``.
    """
    S = match_clusters(P, Q, dist_metric)
    rows, cols = linear_sum_assignment(1 - S)         # pong: Munkres on 1 - sim
    return float(S[rows, cols].mean()), [int(c) for c in cols]


# --------------------------------------------------------------------------
# steps 3-4: the graph and its cliques   (cm.clump, cm.is_disjoint)
# --------------------------------------------------------------------------
def clump(sim, sim_threshold=0.97, report=None):
    """
    Modes from an (R, R) run similarity -- the clique step of ``cm.clump``.

    Runs are joined when their similarity is **strictly above**
    ``sim_threshold``; modes are the maximal cliques, largest first, with
    pong's greedy algorithm when the cliques overlap.

    Args:
        sim: (R, R) array of :func:`run_sim` values, rows in input order.
        sim_threshold: pong's ``-s`` (default 0.97).
        report: optional dict, filled with ``greedy`` -- whether the cliques
            overlapped and the greedy algorithm had to decide.

    Returns:
        list of modes, each a list of row positions in input order, largest
        mode first; equal sizes by the position of their first run.
    """
    import networkx as nx

    sim = np.asarray(sim, dtype=np.float64)
    R = sim.shape[0]
    rep = {} if report is None else report

    G = nx.Graph()
    G.add_nodes_from(range(R))       # pong adds a self-loop per run for this
    for i in range(R):
        for j in range(i + 1, R):
            if sim[i, j] > sim_threshold:
                G.add_edge(i, j)

    def ordered(graph):
        cl = [sorted(c) for c in nx.find_cliques(graph)]
        return sorted(cl, key=lambda c: (-len(c), c[0]))

    cliques = ordered(G)
    rep["greedy"] = sum(len(c) for c in cliques) != R      # cm.is_disjoint
    if rep["greedy"]:
        taken = []
        while sum(len(c) for c in cliques) != G.number_of_nodes():
            taken.append(cliques[0])
            G.remove_nodes_from(cliques[0])
            cliques = ordered(G)
        cliques = taken + cliques
    return cliques


# --------------------------------------------------------------------------
# the one call this package uses
# --------------------------------------------------------------------------
def _prepare(runs, samples=None):
    """``{run_id: usage}`` -> ``(ids, [row-normalised (N, K) arrays], samples)``.

    Kept local, like :func:`stripesankey.clumppling._prepare`, so this module
    loads on its own with numpy, scipy, pandas and networkx -- which is what
    lets it be checked against pong in an environment that has pong but not
    this package's other dependencies.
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
            missing = set(samples) - set(idx)
            if missing:
                raise ValueError(f"run {rid!r} is missing {len(missing)} sample(s)")
            H = H.set_axis(idx, axis=0).loc[list(samples)]
        arr = np.asarray(H, dtype=np.float64)
        if samples is not None and arr.shape[0] != len(samples):
            raise ValueError(f"run {rid!r} has {arr.shape[0]} rows, "
                             f"expected {len(samples)}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"run {rid!r} has missing or infinite values")
        arr = np.clip(arr, 0, None)
        tot = arr.sum(axis=1, keepdims=True)
        if np.any(tot == 0):
            raise ValueError(f"run {rid!r} has a sample whose memberships are all 0")
        P_list.append(arr / tot)
    if samples is None:
        samples = [str(i) for i in range(P_list[0].shape[0])]
    return ids, P_list, list(samples)


def pong_modes(runs, samples=None, *, sim_threshold=0.97, dist_metric="jaccard"):
    """
    pong's mode decomposition of a set of replicate runs at one K.

    Args:
        runs: ``{run_id: (N, K) membership}`` -- DataFrames (index = sample id)
            or arrays on a common sample order. Row-normalised internally.
            Their order is the order ties are broken in.
        samples: common sample order to reindex DataFrames onto.
        sim_threshold: pong's ``-s``: two runs are in one mode only if their
            similarity is above this (default 0.97).
        dist_metric: pong's ``--dist_metric``: ``"jaccard"`` (default),
            ``"G"``, ``"sum_squared"`` or ``"percent"``.

    Returns:
        dict with

        * ``modes`` -- Series, run id -> mode id, ``1`` = the major mode.
          Mode ids, like the ``M1``, ``M2`` names in ``mode_stats``, count
          from 1.
        * ``similarity`` -- (R, R) DataFrame of pong's run similarities, 1 on
          the diagonal
        * ``representatives`` -- ``{mode id: run id}``, the first run of each
          mode in input order
        * ``mode_stats`` -- the per-mode lines of pong's ``result_summary.txt``:
          ``Representative``, ``Size``, ``Runs``, ``AvgSimWithin`` (NaN for a
          single run, which pong leaves blank)
        * ``avg_sim_between`` -- pong's "Avg sim between modes", the mean
          similarity between representatives; NaN with one mode
        * ``avg_Q`` -- ``{mode id: (N, K) DataFrame}``, each mode's runs
          permuted onto its representative by pong's own cluster matching and
          averaged; columns ``MC1 .. MCK``. pong draws the representative and
          does not average, so this is offered for ``collapse="mean"`` only.
        * ``report`` -- ``{"greedy"}``, whether overlapping cliques had to be
          resolved by the greedy algorithm
    """
    if dist_metric not in DIST_METRICS:
        raise ValueError(f"dist_metric={dist_metric!r}: expected one of {DIST_METRICS}")
    ids, P_list, samples = _prepare(runs, samples)
    widths = {P.shape[1] for P in P_list}
    if len(widths) != 1:
        raise ValueError(f"pong's mode detection is within one K; got K = {sorted(widths)}")

    R = len(ids)
    sim = np.eye(R)
    perm = {}
    for i in range(R):
        for j in range(i + 1, R):
            s, p = run_sim(P_list[i], P_list[j], dist_metric)
            sim[i, j] = sim[j, i] = s
            perm[(i, j)] = p

    report = {}
    cliques = clump(sim, sim_threshold, report=report)
    if report["greedy"]:
        warnings.warn(
            f"pong: no set of disjoint modes at sim_threshold={sim_threshold}; "
            "resolved with pong's greedy algorithm (its -g option), which takes "
            "the largest group first.", stacklevel=2)

    label = np.empty(R, dtype=int)
    stats, avg_Q, reps = [], {}, {}
    for m, members in enumerate(cliques, start=1):     # ids are shown: M1, M2, ...
        label[members] = m
        i_ref = members[0]
        reps[m] = ids[i_ref]
        pairs = [sim[a, b] for x, a in enumerate(members) for b in members[x + 1:]]
        stats.append({
            "Mode": f"M{m}",
            "Representative": ids[i_ref],
            "Size": len(members),
            "Runs": " ".join(str(ids[r]) for r in members),
            "AvgSimWithin": float(np.mean(pairs)) if pairs else np.nan,
        })
        acc = np.zeros_like(P_list[i_ref])
        for r in members:
            if r == i_ref:
                acc += P_list[r]
            else:
                # perm maps the earlier run's clusters onto the later one's
                p = perm[(min(i_ref, r), max(i_ref, r))]
                acc += (P_list[r][:, p] if r > i_ref
                        else P_list[r][:, np.argsort(p)])
        avg_Q[m] = pd.DataFrame(acc / len(members), index=samples,
                                columns=[f"MC{t}" for t in range(1, acc.shape[1] + 1)])

    rep_pos = [members[0] for members in cliques]
    between = [sim[a, b] for x, a in enumerate(rep_pos) for b in rep_pos[x + 1:]]
    return {
        "modes": pd.Series(label, index=ids, name="mode"),
        "similarity": pd.DataFrame(sim, index=ids, columns=ids),
        "representatives": reps,
        "mode_stats": pd.DataFrame(stats).set_index("Mode"),
        "avg_sim_between": float(np.mean(between)) if between else np.nan,
        "avg_Q": avg_Q,
        "report": report,
    }
