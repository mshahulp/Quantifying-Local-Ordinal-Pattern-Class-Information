"""Count exact duplicate series between train and test (and within train) for each UCR dataset.

    python check_duplicates.py data/ucr results/duplicates.csv

A test series counts as a duplicate if its exact values (after rounding to 8 decimals) equal a training series.
Swelam et al. (2026) and Ahmad (2026) report such duplicates; they can inflate classifier accuracy.
"""
import sys

import numpy as np
import pandas as pd

import ucr_io

root, out = sys.argv[1], sys.argv[2]
rows = []
for name, group, folder in ucr_io.list_datasets(ucr_io.find_root(root)):
    try:
        tr = ucr_io.load_dataset(folder, "train")
        te = ucr_io.load_dataset(folder, "test")
    except Exception as e:
        rows.append({"dataset": name, "group": group, "error": f"{type(e).__name__}: {e}"})
        continue
    key = lambda X: [np.round(r[~np.isnan(r)], 8).tobytes() for r in X]
    ktr, kte = key(tr["X"]), key(te["X"])
    str_ = set(ktr)
    dup_test = [k in str_ for k in kte]
    rows.append({"dataset": name, "group": group, "n_train": len(ktr), "n_test": len(kte),
                 "test_dup_in_train": int(sum(dup_test)), "share_test_dup": float(np.mean(dup_test)),
                 "train_internal_dups": len(ktr) - len(str_), "error": ""})
pd.DataFrame(rows).to_csv(out, index=False)
d = pd.DataFrame(rows)
print(d[d.get("test_dup_in_train", 0) > 0][["dataset", "test_dup_in_train", "share_test_dup"]].to_string(index=False))
print(f"{(d.test_dup_in_train > 0).sum()} datasets with test series duplicated in train; written to {out}")
