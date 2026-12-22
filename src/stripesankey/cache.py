"""
Reading a finished run back.

Two matrices per k, named as the paper names them -- ``X ~ W . H``:

====  ==================  ==============================
name  shape               on disk
====  ==================  ==============================
W     ``sample x LC``     ``results/W/W_{k}.csv``
H     ``LC x feature``    ``results/H/H_{k}.csv``
====  ==================  ==============================

This is also sklearn's convention, so a sklearn-shaped backend maps straight
across. A column of ``W`` is a **latent component (LC)**: nothing in the name
is specific to microbes.

Replicate runs at one k -- several ADMIXTURE or STRUCTURE runs, say -- sit in
the same folder as ``results/W/W_{k}_{run}.csv``, ``run`` being any label
(``r1``, ``seed7``). ``W_{k}.csv`` stays the one run per k that the sweep over
k draws: at a k with replicates, ``sweep(base)`` finds their modes and writes
it as the major mode's representative. What it found -- every run's mode, at
every k -- is ``results/modes.json``; :func:`mode_report` reads it as a table,
and ``stripesankey(base, modes_at=k)`` draws it.
"""

from __future__ import annotations

import json
import os
import re
from typing import Iterable

import numpy as np
import pandas as pd

__all__ = ["load_W", "load_runs", "load_H", "load_run_info", "load_consensus",
           "load_topic_diff", "load_ll", "convergence_report", "unsettled_k",
           "mode_report"]


def load_W(base_directory: str,
           k_list: Iterable[int] | None = None) -> dict:
    """``{k: W}`` -- the sample x LC loading matrices, one fit per k.

    ``W`` and ``H`` follow the paper, which is also sklearn's convention:
    ``X ~ W . H`` with ``W`` the sample x LC loadings and ``H`` the
    LC x feature profiles.
    """
    ks = sorted(int(k) for k in (k_list if k_list is not None
                                 else load_run_info(base_directory)["k_list"]))
    out = {}
    for k in ks:
        path = os.path.join(base_directory, "results", "W", f"W_{k}.csv")
        if os.path.exists(path):
            out[k] = pd.read_csv(path, index_col=0)
    if not out:
        raise FileNotFoundError(
            f"no W tables in {base_directory}/results/W -- run sweep() first")
    return out


def _ks_on_disk(base_directory: str) -> list[int]:
    """The k values with a ``results/W/W_{k}.csv``, whoever wrote it."""
    wdir = os.path.join(base_directory, "results", "W")
    if not os.path.isdir(wdir):
        return []
    found = (re.fullmatch(r"W_(\d+)\.csv", name) for name in os.listdir(wdir))
    return sorted(int(m.group(1)) for m in found if m)


def _natural_key(s):
    """``r2`` before ``r10``: run ids compared as text and numbers."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


def _runs_on_disk(base_directory: str) -> dict[int, list[str]]:
    """``{k: [run, ...]}`` for every ``results/W/W_{k}_{run}.csv``, runs in
    natural order (``r2`` before ``r10``)."""
    wdir = os.path.join(base_directory, "results", "W")
    if not os.path.isdir(wdir):
        return {}
    out: dict[int, list[str]] = {}
    for name in os.listdir(wdir):
        m = re.fullmatch(r"W_(\d+)_(.+)\.csv", name)
        if m:
            out.setdefault(int(m.group(1)), []).append(m.group(2))
    return {k: sorted(v, key=_natural_key) for k, v in sorted(out.items())}


def load_runs(base_directory: str, k: int) -> dict:
    """``{run: W}`` -- the replicate runs at one k, ``results/W/W_{k}_{run}.csv``.

    Runs come back in natural order of their labels (``r2`` before ``r10``),
    which is the order mode detection breaks ties in. See
    :func:`~stripesankey.mode_analysis`.
    """
    runs = _runs_on_disk(base_directory)
    if int(k) not in runs:
        have = sorted(runs)
        raise FileNotFoundError(
            f"no replicate runs at k={k} in {base_directory}/results/W: expected "
            f"W_{k}_<run>.csv, one file per run"
            + (f" (replicates are there for k={have})" if have else ""))
    return {r: pd.read_csv(os.path.join(base_directory, "results", "W",
                                        f"W_{int(k)}_{r}.csv"), index_col=0)
            for r in runs[int(k)]}


def _load_modes(base_directory: str) -> dict | None:
    """``results/modes.json``, or ``None`` for a sweep with no replicate runs."""
    path = os.path.join(base_directory, "results", "modes.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _mode_table(record: dict) -> pd.DataFrame:
    """The ``modes.json`` record as one row per k; see :func:`mode_report`."""
    rows = []
    for k, d in sorted(record["k"].items(), key=lambda kv: int(kv[0])):
        sizes = d["sizes"]
        members = {}
        for run, m in d["modes"].items():
            members.setdefault(int(m), []).append(run)
        rows.append({
            "k": int(k),
            "n_runs": d["n_runs"],
            "n_modes": len(sizes),
            "sizes": "+".join(map(str, sizes)),
            "major_tied": len(sizes) > 1 and sizes[0] == sizes[1],
            "representative": d["representatives"]["1"],
            "members": " | ".join(f"M{m}: " + " ".join(members[m])
                                  for m in sorted(members)),
        })
    out = pd.DataFrame(rows).set_index("k")
    out.attrs.update(method=record["method"], params=record["params"])
    return out


def mode_report(base_directory: str) -> pd.DataFrame:
    """
    One row per k with replicate runs: how many modes ``sweep`` found there.

    Columns: ``n_runs``; ``n_modes``; ``sizes``, runs per mode, major first
    (``"5+2+1"``); ``major_tied``, True when the two largest modes are the same
    size, so the major mode was decided by run order, not by the runs;
    ``representative``, the run ``W_{k}.csv`` is a copy of; ``members``, which
    runs are in which mode. ``.attrs`` holds the method and its settings.

    ``sweep`` prints this table when it finds the modes. Draw the modes at one
    k with ``stripesankey(base, modes_at=k)``.
    """
    record = _load_modes(base_directory)
    if record is None:
        raise FileNotFoundError(
            f"{base_directory} has no results/modes.json: sweep(base) writes it "
            "when results/W/ holds replicate runs, W_<k>_<run>.csv")
    return _mode_table(record)


def load_run_info(base_directory: str) -> dict:
    with open(os.path.join(base_directory, "results", "run_info.json")) as f:
        return json.load(f)


def load_consensus(base_directory: str) -> dict:
    with open(os.path.join(base_directory, "results", "consensus.json")) as f:
        return json.load(f)


def load_H(base_directory: str, k: int) -> pd.DataFrame:
    """``H`` -- the LC x feature profile matrix at this k."""
    return pd.read_csv(
        os.path.join(base_directory, "results", "H", f"H_{k}.csv"),
        index_col=0)


def _report_convergence(run_info: dict, *, verbose: bool = True) -> list[int]:
    """
    Print the per-k convergence verdict and return the k values that failed.

    Nothing is refused here. A k that did not settle stays on disk, because
    throwing away the k values that *did* settle -- along with the time they
    cost -- is worse than carrying a flagged one. The consensus pools every k
    as it is; the figures leave a flagged k out unless told not to
    (``exclude_unsettled``). The built-in budgets are set high enough that a
    flagged k should be rare.
    """
    conv = run_info.get("convergence", {})
    rows, bad = [], []
    for k, d in sorted(conv.items(), key=lambda kv: int(kv[0])):
        ok = d.get("converged")
        rows.append((int(k), d, ok))
        if ok is False:
            bad.append(int(k))

    # The backends report convergence through different quantities, so the
    # table shows whichever ones exist rather than a column of dashes.
    gensim_style = any("passes_run" in d for _k, d, _ok in rows)
    mallet_style = any("ll_ratio" in d for _k, d, _ok in rows)

    if verbose and rows:
        params = run_info.get("params", {})
        if mallet_style:
            print(f"\n[sweep] convergence (rel_tol={params.get('rel_tol')}, "
                  f"max_iter={params.get('max_iter')}):")
            print(f"  {'k':>4} {'n_iter':>7} {'ll_ratio':>10} {'w_drift':>8} "
                  f"{'perplexity':>11}  verdict")
            for k, d, ok in rows:
                ni, ra, px = d.get("n_iter"), d.get("ll_ratio"), d.get("perplexity")
                dr = d.get("w_drift")
                print(f"  {k:>4} {('-' if ni is None else ni):>7} "
                      f"{('-' if ra is None else f'{ra:.2e}'):>10} "
                      f"{('-' if dr is None else f'{dr:.2f}'):>8} "
                      f"{('-' if px is None else f'{px:.1f}'):>11}  "
                      f"{'settled' if ok else 'NOT settled'}")
        elif gensim_style:
            print(f"\n[sweep] convergence (rel_tol={params.get('rel_tol')}, "
                  f"max_passes={params.get('max_passes')}):")
            print(f"  {'k':>4} {'passes':>7} {'docs_conv':>10} {'diff_ratio':>11}  verdict")
            for k, d, ok in rows:
                pr, fr = d.get("passes_run"), d.get("docs_converged_frac")
                ra = d.get("topic_diff_ratio")
                print(f"  {k:>4} {('-' if pr is None else pr):>7} "
                      f"{('-' if fr is None else f'{fr:.3f}'):>10} "
                      f"{('-' if ra is None else f'{ra:.2e}'):>11}  "
                      f"{'settled' if ok else 'NOT settled'}")
        else:
            print("\n[sweep] convergence (the estimator's own criterion):")
            print(f"  {'k':>4} {'n_iter':>7} {'max_iter':>9} {'loss':>12}  verdict")
            for k, d, ok in rows:
                ni, mi = d.get("n_iter"), d.get("max_iter")
                err = d.get("reconstruction_err")
                print(f"  {k:>4} {('-' if ni is None else ni):>7} "
                      f"{('-' if mi is None else mi):>9} "
                      f"{('-' if err is None else f'{err:.2f}'):>12}  "
                      f"{'settled' if ok else 'NOT settled'}")
    if bad and verbose:
        print(f"\n[sweep] WARNING: k={bad} did not settle within the fitting "
              f"budget. They are on disk, flagged in "
              f"run_info.json['convergence'] and included in the consensus; "
              f"the figures leave them out unless exclude_unsettled=False.")
    return bad


def unsettled_k(base_directory: str) -> list[int]:
    """The k values with at least one run that did not settle."""
    return _report_convergence(load_run_info(base_directory), verbose=False)


def load_topic_diff(base_directory: str, k: int) -> pd.Series:
    """gensim's own ``topic diff`` per pass, for this k's fit.

    The shape of it is the argument against an absolute convergence tolerance:
    it decays as a power law, so it keeps falling and never plateaus. Where the
    series ends is where the pass loop stopped.
    """
    return pd.read_csv(
        os.path.join(base_directory, "results", "diagnostics", f"topic_diff_{k}.csv"),
        index_col=0).squeeze("columns")


def load_ll(base_directory: str, k: int) -> pd.Series:
    """MALLET's own ``LL/token``, every 10 sweeps, for this k's fit.

    Rising toward a plateau; where it ends is where the run was stopped. The
    tail is what shows whether the plateau was real -- flat, or still climbing.
    """
    return pd.read_csv(
        os.path.join(base_directory, "results", "diagnostics", f"ll_{k}.csv"),
        index_col=0).squeeze("columns")


def convergence_report(base_directory: str) -> pd.DataFrame:
    """
    One row per k: did the fit settle, and was each ceiling enough?

    The two columns answer two different questions about two different limits:

    ``docs_converged``
        Fraction of documents whose inner E-step reached ``gamma_threshold``
        before hitting the ``iterations`` cap. Low means **`iterations`** is
        too small. It separates cleanly -- 0.54 at 400, 0.95-0.99 at 5000 on
        real tables -- so it is easy to read.
    ``passes``
        How many passes the fit needed. **This is the informative column.** At
        the ceiling (``max_passes``) the fit ran out of budget; well below it,
        the fit settled on its own and the number is what this data costs --
        measured 60-332 on one real table, 43-53 on another.
    ``ll_ratio``, ``w_drift``
        MALLET only, and together its stopping condition. ``ll_ratio``:
        ``LL/token`` gained over the last 200 sweeps, as a fraction of what the
        run gained in total; under ``rel_tol`` once the likelihood is flat.
        ``w_drift``: how far W is from the model 200 sweeps back, over how far
        it is from the one 50 sweeps back; near 1 once W only jitters, larger
        while it is still moving. Like ``diff_ratio``, both carry information
        mainly when ``settled`` is False.
    ``diff_ratio``
        How much the topics moved on the final pass as a fraction of the
        largest move the fit ever made. Note this is also the **stopping
        condition**, so for a fit that settled it sits just under ``rel_tol``
        by construction and carries no extra information; it is only worth
        reading when ``settled`` is False, where it says how far short the fit
        fell. (It is a ratio, not a raw value, because the raw number is a mean
        absolute change in ``Elogbeta``, whose size depends on the vocabulary
        and so does not compare between datasets.)
    """
    info = load_run_info(base_directory)
    params = info.get("params", {})
    rows = []
    for k, d in sorted(info.get("convergence", {}).items(), key=lambda kv: int(kv[0])):
        rows.append({
            "k": int(k),
            "settled": d.get("converged"),
            # gensim's route
            "passes": d.get("passes_run"),
            "docs_converged": d.get("docs_converged_frac"),
            "diff_ratio": d.get("topic_diff_ratio"),
            # an sklearn estimator's own route, and MALLET's
            "n_iter": d.get("n_iter"),
            "max_iter": d.get("max_iter"),
            "ll_ratio": d.get("ll_ratio"),
            "w_drift": d.get("w_drift"),
            "loss": d.get("reconstruction_err"),
            "seconds": d.get("seconds"),
        })
    # Only one backend's columns are ever populated; dropping the empty ones
    # keeps the table from being half dashes.
    out = pd.DataFrame(rows).dropna(axis=1, how="all")
    out.attrs["rel_tol"] = params.get("rel_tol")
    out.attrs["max_passes"] = params.get("max_passes")
    return out
