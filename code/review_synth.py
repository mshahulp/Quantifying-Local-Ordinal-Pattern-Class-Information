"""Synthetic experiments requested in the review (comments 37-43, 53).

    python review_synth.py all           # everything (results/review_synth_*.csv)
    python review_synth.py power --reps 200

Lightweight scorer: codes are computed once; label null uses n_perm permutations; the score uses n_surr shuffles.
All generators are written out in the manuscript supplement (see GENERATORS below).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import ordinfo as oi
import synthetic as sy

D, TAU = 4, 1
K = 24


def score(X, y, rng, n_surr=20, n_perm=99, d=D, tau=TAU, ties=True):
    """Returns dict of raw MI (3 estimators), score (mm), p_label (mm). Random tie-breaking is applied."""
    if ties:
        X = oi.break_ties_random(X, seed=int(rng.integers(1 << 31)))
    classes, yi = np.unique(y, return_inverse=True)
    nc = len(classes)
    codes = oi.ordinal_codes(X, d, tau)
    real = oi._all_methods(oi.joint_counts(yi, codes, nc, K))
    s = np.array([oi.mutual_information(oi.joint_counts(yi, oi.ordinal_codes(rng.permuted(X, axis=1), d, tau), nc, K), "mm")
                  for _ in range(n_surr)])
    lab = np.array([oi.mutual_information(oi.joint_counts(rng.permutation(yi), codes, nc, K), "mm") for _ in range(n_perm)])
    return {"I_plugin": real["plugin"], "I_mm": real["mm"], "I_dir": real["dirichlet"],
            "I_surr": s.mean(), "score": real["mm"] - s.mean(),
            "p_label": (1 + np.sum(lab >= real["mm"])) / (1 + n_perm)}


# ------------------------------------------------------------------ generators (all equations stated in the supplement)
def ramp_blocks(n, L, rng, layout, block=8, gap=6, noise=0.05, gap_noise=0.15):
    """Blocks of 'U' (rising ramp 0..1, `block` samples) and 'D' (falling), each followed by `gap` samples of iid noise around 0.5.
    A window of d=4 samples cannot span both neighbouring blocks, so boundary windows depend on one block only."""
    r = np.linspace(0, 1, block)
    out = np.full((n, 0), 0.0)
    parts = []
    for c in layout:
        parts.append(r + noise * rng.standard_normal((n, block)) if c == "U" else r[::-1] + noise * rng.standard_normal((n, block)))
        parts.append(0.5 + gap_noise * rng.standard_normal((n, gap)))
    x = np.hstack(parts)
    if x.shape[1] < L:
        x = np.hstack([x, 0.5 + gap_noise * rng.standard_normal((n, L - x.shape[1]))])
    return x[:, :L]


def pooling_counterexample(n, L, rng):
    """Class 0: UUUUDDDD, class 1: UDUDUDUD (8 blocks of 8 samples + 6-sample noise gaps = 112 samples; padded with noise).
    Same blocks, same boundary windows, different arrangement of the blocks."""
    a = ramp_blocks(n, L, rng, "UUUUDDDD")
    b = ramp_blocks(n, L, rng, "UDUDUDUD")
    return np.vstack([a, b]), np.array([0] * n + [1] * n)


def position_shift(n, L, rng, noise=0.3):
    """Same sawtooth burst (length L/4) in the first half (class 0) or in the second half (class 1); iid noise elsewhere."""
    q = L // 4
    t = np.arange(q)
    motif = (t % 8) / 8.0 * 2
    def mk(start):
        x = noise * rng.standard_normal((n, L)) * 1.0
        x[:, start:start + q] = motif + noise * rng.standard_normal((n, q))
        return x
    return np.vstack([mk(0), mk(L - q)]), np.array([0] * n + [1] * n)


def ar_delta(phi0, delta):
    def g(n, L, rng):
        return sy._two_class(lambda n_, L_, r: sy._ar1(phi0, n_, L_, r),
                             lambda n_, L_, r: sy._ar1(phi0 + delta, n_, L_, r), n, L, rng)
    return g


def hetero_ar_null(n, L, rng):
    """NULL with heterogeneous series: each series has its own phi ~ U(-0.8, 0.8), unrelated to class."""
    phis = rng.uniform(-0.8, 0.8, 2 * n)
    X = np.empty((2 * n, L))
    for i, ph in enumerate(phis):
        X[i] = sy._ar1(ph, 1, L, rng)[0]
    return X, np.array([0] * n + [1] * n)


def imbalanced(gen, ratio):
    def g(n, L, rng):
        N = 2 * n
        n1 = max(2, int(round(N * ratio)))
        n0 = N - n1
        X, y = gen(N, L, rng)  # N per class, then subsample
        i0 = np.where(y == 0)[0][:n0]
        i1 = np.where(y == 1)[0][:n1]
        idx = np.concatenate([i0, i1])
        return X[idx], y[idx]
    return g


def run_many(gen, reps, n, L, seed, **kw):
    rows = []
    for r in range(reps):
        rng = np.random.default_rng([seed, r])
        X, y = gen(n, L, rng)
        rows.append(score(X, y, rng, **kw))
    return pd.DataFrame(rows)


def summarize(df, name, extra=None):
    d = {"case": name, "reps": len(df), "score_mean": df.score.mean(), "score_sd": df.score.std(),
         "I_mm_mean": df.I_mm.mean(), "I_surr_mean": df.I_surr.mean(),
         "det_p05": (df.p_label <= 0.05).mean(), "det_score01": (df.score > 0.01).mean(),
         "fp_both": ((df.p_label <= 0.05) & (df.score > 0.01)).mean()}
    d.update(extra or {})
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="*", default=["all"])
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    Path(a.out).mkdir(exist_ok=True)
    todo = set(a.what)
    allw = "all" in todo
    t0 = time.time()

    if allw or "arrangement" in todo:  # comments 37, 38, 74
        rows = []
        for name, g, L in [("blocks UUUUDDDD vs UDUDUDUD", pooling_counterexample, 128),
                           ("motif first half vs second half", position_shift, 128),
                           ("sawtooth (reference, order-dependent)", sy.sawtooth, 128),
                           ("pure noise (reference)", sy.pure_noise, 128)]:
            for tau in (1, 4, 8, 16):
                df = run_many(g, a.reps, 50, L, 11, tau=tau)
                rows.append(summarize(df, name, {"tau": tau}))
        pd.DataFrame(rows).to_csv(f"{a.out}/review_synth_arrangement.csv", index=False)
        print(pd.DataFrame(rows).round(4).to_string(index=False), f"[{time.time()-t0:.0f}s]", flush=True)

    if allw or "power" in todo:  # comment 39
        rows = []
        for delta in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5):
            for n in (20, 50, 100):
                df = run_many(ar_delta(0.3, delta), a.reps, n, 128, 21)
                rows.append(summarize(df, f"AR(0.3) vs AR({0.3+delta:.2f})", {"delta_phi": delta, "n_per_class": n}))
        pd.DataFrame(rows).to_csv(f"{a.out}/review_synth_power.csv", index=False)
        print(pd.DataFrame(rows)[["delta_phi", "n_per_class", "score_mean", "score_sd", "det_p05", "det_score01", "fp_both"]].round(3).to_string(index=False), f"[{time.time()-t0:.0f}s]", flush=True)

    if allw or "null" in todo:  # comment 40 (1000 reps, B kept small)
        rows = []
        for name, g in [("pure noise", sy.pure_noise), ("heterogeneous AR (class-free)", hetero_ar_null)]:
            df = run_many(g, 1000, 40, 128, 31, n_surr=10, n_perm=99)
            rows.append(summarize(df, name))
            df.to_csv(f"{a.out}/review_synth_null_{name.split()[0]}.csv", index=False)
        pd.DataFrame(rows).to_csv(f"{a.out}/review_synth_null.csv", index=False)
        print(pd.DataFrame(rows).round(4).to_string(index=False), f"[{time.time()-t0:.0f}s]", flush=True)

    if allw or "estimators" in todo:  # comment 41
        rows = []
        for n in (10, 25, 50, 100):
            df = run_many(sy.pure_noise, a.reps, n, 128, 41, n_surr=20, n_perm=2)
            for m in ("I_plugin", "I_mm", "I_dir", "score"):
                rows.append({"case": "null (truth 0)", "n_per_class": n, "estimator": m, "mean": df[m].mean(), "sd": df[m].std(),
                             "rmse": np.sqrt((df[m] ** 2).mean())})
        pd.DataFrame(rows).to_csv(f"{a.out}/review_synth_estimators.csv", index=False)
        print(pd.DataFrame(rows).round(4).to_string(index=False), f"[{time.time()-t0:.0f}s]", flush=True)

    if allw or "imbalance" in todo:  # comment 42
        rows = []
        for ratio in (0.5, 0.2, 0.05):
            for nm, g in [("pure noise", sy.pure_noise), ("AR(+.8) vs AR(-.8)", sy.ar_pos_neg)]:
                df = run_many(imbalanced(g, ratio), a.reps, 50, 128, 51)
                rows.append(summarize(df, nm, {"minority_share": ratio}))
        pd.DataFrame(rows).to_csv(f"{a.out}/review_synth_imbalance.csv", index=False)
        print(pd.DataFrame(rows)[["case", "minority_share", "score_mean", "score_sd", "det_p05", "det_score01"]].round(3).to_string(index=False), flush=True)

    if allw or "length" in todo:  # comment 43
        rows = []
        for L in (32, 64, 128, 256, 512):
            for nm, g in [("pure noise", sy.pure_noise), ("AR(0.3) vs AR(0.5)", ar_delta(0.3, 0.2))]:
                df = run_many(g, a.reps, 50, L, 61)
                rows.append(summarize(df, nm, {"length": L}))
        pd.DataFrame(rows).to_csv(f"{a.out}/review_synth_length.csv", index=False)
        print(pd.DataFrame(rows)[["case", "length", "score_mean", "score_sd", "det_p05", "det_score01"]].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
