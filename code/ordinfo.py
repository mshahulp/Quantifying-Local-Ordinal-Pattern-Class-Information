"""ordinfo: temporal-order information of a labelled time-series dataset.

Core quantity
-------------
Pool all ordinal-pattern windows of all series. Each window carries the class
label of its series. Then

    I_real  = I(class ; ordinal pattern)           on the real series
    I_surr  = the same on within-series shuffled surrogates (B of them)
    score   = I_real - mean(I_surr)                "temporal-order information", bits

Also reported: I_value = I(class ; binned value), which ignores order, so that
order information and level/shape information can be shown side by side.

Notes on what this measures (and does not)
------------------------------------------
* Windows of one series are not independent, so the nominal sample size N is
  optimistic. The surrogate subtraction removes most estimator bias, but the
  p-values are only as good as the shuffle null; see run_m1.py for a calibration.
* TIES. Default is time-order (stable) tie-breaking. Then a window's pattern depends on
  how many ties it holds, so classes that differ in how coarse/discrete their values are
  carry class information even after shuffling: the shuffled baseline is NOT zero and the
  score can be negative or biased. Synthetic check (classes with the same dynamics, sd 1
  vs 0.3, rounded to integers): I_shuf = 0.268 bits > I_real = 0.215 bits. On UCR
  (d=4, tau=1, split=all) |I_shuf| reached 0.201 bits (ElectricDevices) with time-order
  ties and never exceeded 0.0008 bits with random ties. For datasets with many ties use
  break_ties_random() (random tie-breaking), which keeps the shuffled baseline at zero.
  Cost: genuine plateau structure (hold length) is no longer counted as order information.
  Windows with no ties give identical results in both modes.
* Estimators are NOT clipped at zero; clipping would add bias.
"""
from __future__ import annotations

from math import factorial

import numpy as np
from scipy.special import digamma

METHODS = ("plugin", "mm", "dirichlet")


# ----------------------------------------------------------------------------
# Ordinal patterns
# ----------------------------------------------------------------------------
def ordinal_codes(X, d: int = 3, tau: int = 1) -> np.ndarray:
    """Ordinal-pattern index (0 .. d!-1) of every window.

    X: (n_series, length). Returns (n_series, length - (d-1)*tau) int array.
    The index is the lexicographic rank of the pattern (Lehmer code).
    Ties are broken by time order.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2-D (n_series, length)")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN/inf; handle missing values first")
    n, L = X.shape
    nw = L - (d - 1) * tau
    if d < 2 or tau < 1 or nw < 1:
        raise ValueError("need d>=2, tau>=1 and length > (d-1)*tau")
    cols = [X[:, j * tau: j * tau + nw] for j in range(d)]
    code = np.zeros((n, nw), dtype=np.int64)
    for j in range(d - 1):
        c = np.zeros((n, nw), dtype=np.int64)
        for k in range(j + 1, d):
            c += cols[k] < cols[j]
        code += c * factorial(d - 1 - j)
    return code


def break_ties_random(X, seed: int = 0) -> np.ndarray:
    """Break exact ties at random: add uniform noise far below the smallest gap between
    distinct values (1% of it), so every strict ordering is kept and only ties change."""
    X = np.asarray(X, dtype=float)
    u = np.unique(X)
    if len(u) < 2:
        return X.copy()
    gap = np.diff(u).min()
    return X + np.random.default_rng(seed).uniform(0.0, 0.01 * gap, X.shape)


def value_codes(X, edges: np.ndarray) -> np.ndarray:
    """Bin every value with fixed edges (order-free view of the data)."""
    return np.searchsorted(edges, np.asarray(X, dtype=float), side="right")


def quantile_edges(X, n_bins: int) -> np.ndarray:
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    return np.unique(np.quantile(np.asarray(X, dtype=float).ravel(), qs))


# ----------------------------------------------------------------------------
# Counts and estimators
# ----------------------------------------------------------------------------
def joint_counts(y_idx: np.ndarray, codes: np.ndarray, n_classes: int, n_symbols: int) -> np.ndarray:
    """N[class, symbol] pooled over all windows."""
    flat = (y_idx[:, None] * n_symbols + codes).ravel()
    return np.bincount(flat, minlength=n_classes * n_symbols).reshape(n_classes, n_symbols)


def _h_plugin(n: np.ndarray) -> float:
    n = np.asarray(n, dtype=float).ravel()
    tot = n.sum()
    p = n[n > 0] / tot
    return float(-(p * np.log(p)).sum())


def _h_mm(n: np.ndarray) -> float:
    n = np.asarray(n, dtype=float).ravel()
    return _h_plugin(n) + (np.count_nonzero(n) - 1) / (2.0 * n.sum())


def _h_dirichlet(n: np.ndarray) -> float:
    """Posterior-mean entropy (Wolpert-Wolf) under a symmetric Dirichlet(1/K) prior."""
    n = np.asarray(n, dtype=float).ravel()
    alpha = n + 1.0 / n.size
    A = alpha.sum()
    return float(digamma(A + 1.0) - ((alpha / A) * digamma(alpha + 1.0)).sum())


_H = {"plugin": _h_plugin, "mm": _h_mm, "dirichlet": _h_dirichlet}


def mutual_information(N: np.ndarray, method: str = "mm") -> float:
    """I(Y;S) in bits from a count table N[y, s] as H(Y)+H(S)-H(Y,S).

    method: 'plugin', 'mm' (Miller-Madow) or 'dirichlet' (Bayesian entropies).
    Not clipped at zero.
    """
    h = _H[method]
    mi_nats = h(N.sum(axis=1)) + h(N.sum(axis=0)) - h(N)
    return float(mi_nats / np.log(2.0))


def label_entropy_bits(y_idx: np.ndarray) -> float:
    return _h_plugin(np.bincount(y_idx)) / np.log(2.0)


def _all_methods(N: np.ndarray) -> dict:
    return {m: mutual_information(N, m) for m in METHODS}


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------
def order_information(X, y, d: int = 4, tau: int = 1, n_surr: int = 100,
                      value_bins: int | None = None, seed: int = 0) -> dict:
    """Temporal-order information of a labelled dataset.

    Returns a dict with, for each estimator m in METHODS:
      I_real[m], I_surr_mean[m], I_surr_sd[m], score[m], z[m], p[m]
    plus I_value[m] (order-free information), H_Y (bits), n_series, n_windows.

    p[m] = (1 + #{I_surr >= I_real}) / (1 + n_surr), one-sided, shuffle null.
      Do NOT use it as the significance test: it is anti-conservative when series
      differ for reasons unrelated to class. Use p_label instead.
    p_label[m] = same form, with class labels permuted across series (calibrated in
      the Phase 1b tests). I_label_mean[m] is the mean MI under that null.
    value_bins defaults to d! so that both views have the same alphabet size.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    classes, y_idx = np.unique(y, return_inverse=True)
    n_cls = len(classes)
    K = factorial(d)
    rng = np.random.default_rng(seed)

    codes = ordinal_codes(X, d, tau)
    real = _all_methods(joint_counts(y_idx, codes, n_cls, K))

    surr = {m: np.empty(n_surr) for m in METHODS}
    for b in range(n_surr):
        Xs = rng.permuted(X, axis=1)  # independent shuffle inside each series
        mi = _all_methods(joint_counts(y_idx, ordinal_codes(Xs, d, tau), n_cls, K))
        for m in METHODS:
            surr[m][b] = mi[m]

    # Label-permutation null: permute class labels across whole series. Keeps each series'
    # internal dependence intact, so it stays calibrated when series differ for reasons
    # unrelated to class (the shuffle p-value does not; see run_phase1b.py).
    # Drawn after the shuffle loop so shuffle results are unchanged by this addition.
    lab = {m: np.empty(n_surr) for m in METHODS}
    for b in range(n_surr):
        mi = _all_methods(joint_counts(rng.permutation(y_idx), codes, n_cls, K))
        for m in METHODS:
            lab[m][b] = mi[m]

    nb = value_bins or K
    edges = quantile_edges(X, nb)
    vN = joint_counts(y_idx, value_codes(X, edges), n_cls, len(edges) + 1)
    value = _all_methods(vN)

    out = {"d": d, "tau": tau, "n_surr": n_surr, "n_series": X.shape[0],
           "n_windows": int(X.shape[0] * (X.shape[1] - (d - 1) * tau)),
           "H_Y": label_entropy_bits(y_idx),
           "I_real": real, "I_value": value,
           "I_surr_mean": {}, "I_surr_sd": {}, "score": {}, "z": {}, "p": {},
           "I_label_mean": {}, "p_label": {}}
    for m in METHODS:
        out["I_label_mean"][m] = float(lab[m].mean())
        out["p_label"][m] = float((1 + np.sum(lab[m] >= real[m])) / (1 + n_surr))
        mu, sd = surr[m].mean(), surr[m].std(ddof=1) if n_surr > 1 else np.nan
        out["I_surr_mean"][m], out["I_surr_sd"][m] = float(mu), float(sd)
        out["score"][m] = float(real[m] - mu)
        out["z"][m] = float((real[m] - mu) / sd) if sd and sd > 0 else float("nan")
        out["p"][m] = float((1 + np.sum(surr[m] >= real[m])) / (1 + n_surr))
    return out
