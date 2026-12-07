"""Phase 2: temporal-order information for every UCR dataset.

    python run_ucr.py data/ucr results/ucr_scores.csv --split train --B 100 \
        --d 3 4 5 --tau 1 2 4 [--group main] [--only Name1 Name2] [--shard 0/2]

* Resumable: finished (dataset, split, d, tau, B) rows are skipped; the CSV is rewritten
  after every dataset. Use --shard k/n with a different output file per shard to use
  several processes.
* Datasets that are ragged or have missing values are skipped and recorded in
  <out>.skipped.csv with the reason (not silently dropped).
* Seeds depend only on the dataset name, so a rerun gives identical numbers.
* Primary setting (fixed in advance): d=4, tau=1. The other settings are a sensitivity sweep.
"""
import argparse
import time
import zlib
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd

import ordinfo as oi
import ucr_aug
import ucr_io

KEYS = ["dataset", "group", "split", "d", "tau", "B", "ties", "aug"]


def row_from_result(name, group, split, X, y, r, secs, ties="order", aug=0.0):
    d, tau = r["d"], r["tau"]
    n_cls = len(np.unique(y))
    row = {"dataset": name, "group": group, "split": split, "d": d, "tau": tau, "B": r["n_surr"],
           "ties": ties, "aug": aug,
           "n_series": r["n_series"], "length": X.shape[1], "n_classes": n_cls, "H_Y": r["H_Y"],
           "n_windows": r["n_windows"], "windows_per_cell": r["n_windows"] / (factorial(d) * n_cls)}
    for m in oi.METHODS:
        row[f"I_real_{m}"] = r["I_real"][m]
        row[f"I_shuf_{m}"] = r["I_surr_mean"][m]
        row[f"I_label_{m}"] = r["I_label_mean"][m]
        row[f"score_{m}"] = r["score"][m]
        row[f"p_label_{m}"] = r["p_label"][m]
        row[f"I_value_{m}"] = r["I_value"][m]
    row["p_shuffle_mm"] = r["p"]["mm"]
    row["score_frac_mm"] = r["score"]["mm"] / r["H_Y"] if r["H_Y"] > 0 else np.nan
    row["seconds"] = round(secs, 2)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--split", default="train", choices=["train", "test", "all"])
    ap.add_argument("--B", type=int, default=100)
    ap.add_argument("--d", type=int, nargs="+", default=[3, 4, 5])
    ap.add_argument("--tau", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--group", default="main", choices=["main", "adjusted", "both"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--ties", default="order", choices=["order", "random"],
                    help="order: ties broken by time order (primary, fixed in advance); "
                         "random: sensitivity analysis")
    ap.add_argument("--aug", type=float, default=0.0,
                    help="UCR-Augmented construction with this padding fraction (0.2 = Zhang et al.); 0 = off")
    a = ap.parse_args()

    k, n_shards = map(int, a.shard.split("/"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=KEYS)
    if "ties" not in done.columns:          # files written before this option existed
        done["ties"] = "order"
    if "aug" not in done.columns:
        done["aug"] = 0.0
    rows = done.to_dict("records")
    done_keys = {tuple(r[c] for c in KEYS) for r in rows}
    skipped = []

    entries = ucr_io.list_datasets(ucr_io.find_root(a.root))
    if a.group != "both":
        entries = [e for e in entries if e[1] == a.group]
    if a.only:
        entries = [e for e in entries if e[0] in a.only]
    entries = [e for i, e in enumerate(entries) if i % n_shards == k]

    for i, (name, group, folder) in enumerate(entries, 1):
        todo = [(d, t) for d in a.d for t in a.tau
                if (name, group, a.split, d, t, a.B, a.ties, a.aug) not in done_keys]
        if not todo:
            continue
        try:
            D = ucr_io.load_dataset(folder, a.split)
        except Exception as e:
            skipped.append({"dataset": name, "group": group, "reason": f"{type(e).__name__}: {e}"})
            continue
        if not D["usable_as_is"]:
            skipped.append({"dataset": name, "group": group,
                            "reason": f"ragged={D['ragged']} inner_nan={D['inner_nan']}"})
            continue
        X, y = D["X"], D["y"]
        seed = zlib.crc32(name.encode()) % (2 ** 31)
        if a.aug:
            try:
                X = ucr_aug.make_aug(X, np.random.default_rng([seed, 7]), frac=a.aug, normalize=name in ucr_aug.UN_NORMAL)
            except ValueError as e:
                skipped.append({"dataset": name, "group": group, "reason": str(e)})
                continue
        if a.ties == "random":
            X = oi.break_ties_random(X, seed)
        t_ds = time.time()
        for d, tau in todo:
            if X.shape[1] - (d - 1) * tau < 1:
                skipped.append({"dataset": name, "group": group, "reason": f"too short for d={d}, tau={tau}"})
                continue
            t0 = time.time()
            r = oi.order_information(X, y, d=d, tau=tau, n_surr=a.B, seed=seed)
            rows.append(row_from_result(name, group, a.split, X, y, r, time.time() - t0, a.ties, a.aug))
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"[{i}/{len(entries)}] {name:34s} n={X.shape[0]:5d} L={X.shape[1]:5d} "
              f"{time.time() - t_ds:6.1f}s", flush=True)

    if skipped:
        pd.DataFrame(skipped).to_csv(f"{out}.skipped.csv", index=False)
        print(f"{len(skipped)} skips recorded in {out}.skipped.csv")
    print(f"done: {len(rows)} rows in {out}")


if __name__ == "__main__":
    main()
