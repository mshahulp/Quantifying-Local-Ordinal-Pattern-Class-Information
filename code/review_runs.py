"""Review-round analyses for real UCR datasets (to be run on the user's machine).

    python review_runs.py data/ucr results/review_ucr.csv --shard 0/2 --tau 1 4 8 16

Per dataset and delay (d = 4, train+test pooled, random tie-breaking), it records:
  * tie-seed stability: score (Miller-Madow) for `--tie-seeds` independent tie-breaking seeds (mean, sd, min, max)
  * whole-series bootstrap 95% CI of the score (series resampled within class; `--boot` resamples; the same surrogate
    shuffles are reused, so the CI covers sampling of series, not of the shuffles)
  * label-permutation p-value of the raw I_real with `--n-perm` (default 999) permutations; p = (1 + #>=) / (1 + n_perm)
Resumable; one row per (dataset, tau).
"""
import argparse, time, zlib
from pathlib import Path
import numpy as np
import pandas as pd
import ordinfo as oi
import ucr_io

D_ORDER = 4


def _mi_batch(tables):
    """Miller-Madow MI (bits) for an array of tables (m, n_classes, K)."""
    return np.array([oi.mutual_information(t, "mm") for t in tables])


def series_counts(codes, K):
    n, nw = codes.shape
    flat = (np.arange(n)[:, None] * K + codes).ravel()
    return np.bincount(flat, minlength=n * K).reshape(n, K)


def analyse(X, y, tau, tie_seeds=5, n_surr=50, n_boot=300, n_boot_surr=10, n_perm=999, seed=0, d=D_ORDER):
    classes, yi = np.unique(y, return_inverse=True)
    nc, K = len(classes), oi.factorial(d)
    Y1 = np.eye(nc)[yi]                                   # n x nc
    out = {}
    scores = []
    for ts in range(tie_seeds):
        Xt = oi.break_ties_random(X, seed * 1000 + ts)
        rng = np.random.default_rng([seed, ts])
        Creal = series_counts(oi.ordinal_codes(Xt, d, tau), K)
        Tr = np.einsum("nc,nk->ck", Y1, Creal)
        Ireal = oi.mutual_information(Tr, "mm")
        Cs = [series_counts(oi.ordinal_codes(rng.permuted(Xt, axis=1), d, tau), K) for _ in range(n_surr)]
        Isurr = np.mean([oi.mutual_information(np.einsum("nc,nk->ck", Y1, C), "mm") for C in Cs])
        scores.append(Ireal - Isurr)
        if ts == 0:                                       # bootstrap and label permutation on the first tie seed
            out["I_real"], out["I_surr"] = Ireal, Isurr
            bs = []
            idx_by_class = [np.where(yi == c)[0] for c in range(nc)]
            for _ in range(n_boot):
                w = np.zeros(len(yi))
                for ids in idx_by_class:
                    np.add.at(w, rng.choice(ids, len(ids)), 1)
                Wc = Y1 * w[:, None]
                Ib = oi.mutual_information(Wc.T @ Creal, "mm")
                Sb = np.mean([oi.mutual_information(Wc.T @ Cs[b], "mm") for b in range(n_boot_surr)])
                bs.append(Ib - Sb)
            out["boot_lo"], out["boot_hi"] = np.percentile(bs, [2.5, 97.5])
            lab = np.array([oi.mutual_information(np.einsum("nc,nk->ck", np.eye(nc)[rng.permutation(yi)], Creal), "mm")
                            for _ in range(n_perm)])
            out["p_label_perm"] = (1 + np.sum(lab >= Ireal)) / (1 + n_perm)
    scores = np.array(scores)
    out.update(score_mean=scores.mean(), score_sd=scores.std(ddof=1) if len(scores) > 1 else np.nan,
               score_min=scores.min(), score_max=scores.max(), score_tieseed0=scores[0], tie_seeds=tie_seeds,
               n_boot=n_boot, n_perm=n_perm)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("out")
    ap.add_argument("--tau", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--tie-seeds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--n-perm", type=int, default=999)
    ap.add_argument("--n-surr", type=int, default=50)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    k, ns = map(int, a.shard.split("/"))
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {(r["dataset"], r["tau"]) for r in rows}
    entries = [e for e in ucr_io.list_datasets(ucr_io.find_root(a.root)) if e[1] == "main"]
    if a.only:
        entries = [e for e in entries if e[0] in a.only]
    entries = [e for i, e in enumerate(entries) if i % ns == k]
    for i, (name, _, folder) in enumerate(entries, 1):
        todo = [t for t in a.tau if (name, t) not in done]
        if not todo:
            continue
        D = ucr_io.load_dataset(folder, "all")
        if not D["usable_as_is"]:
            continue
        X, y = D["X"], D["y"]
        seed = zlib.crc32(name.encode()) % (2 ** 31)
        for tau in todo:
            if X.shape[1] - (D_ORDER - 1) * tau < 1:
                continue
            t0 = time.time()
            r = analyse(X, y, tau, a.tie_seeds, a.n_surr, a.boot, 10, a.n_perm, seed)
            rows.append({"dataset": name, "tau": tau, "n_series": len(y), "length": X.shape[1], "n_classes": len(np.unique(y)),
                         "seconds": round(time.time() - t0, 1), **r})
            pd.DataFrame(rows).to_csv(out, index=False)
        print(f"[{i}/{len(entries)}] {name}", flush=True)


if __name__ == "__main__":
    main()
