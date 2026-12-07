"""Classifier arm for M3b: how much accuracy do standard classifiers lose when order is destroyed?

    python run_classifiers.py data/ucr results/clf_cheap.csv --classifiers 1nn rf
    python run_classifiers.py data/ucr results/clf_minirocket.csv --classifiers minirocket
    python run_classifiers.py data/ucr results/clf_catch22.csv --classifiers catch22 --shard 0/2

Conditions (per dataset, per seed 0-4):
  original  : data as is
  fixperm   : Zhang et al. (2025): ONE random column permutation (np.random.seed(seed)) applied to every series of train and test
              (replicates their catch22.py / corr.py exactly)
  indep     : every series (train and test) shuffled independently (our surrogate; no positional alignment survives)
  sorted    : each series replaced by its sorted values (keeps only the multiset of values; identical under any shuffle)

Compatibility with Zhang et al. (kept on purpose, so that 'original' and 'fixperm' can be cross-checked against their CSVs):
  * seed 0 = original train/test split; seed > 0 = stratified resample of train+test (their stratified_resample_data)
  * datasets in UN_NORMAL are normalised with their normalize() (note: it divides by the std of the WHOLE array, recomputed
    after every row is modified; copied verbatim)
  * RocketClassifier(rocket_transform='minirocket'), Catch22Classifier, random_state=seed
Excluded by default: Fungi (one training instance per class, removed by Zhang et al.).
Tested with sktime 1.3.0, scikit-learn 1.9.1, numba 0.68.1, numpy 2.5.3.

Resumable: rows already in the output CSV are skipped. Errors are recorded per row (accuracy NaN, 'error' filled).
"""
import argparse
import os
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils import check_random_state

import ucr_io

UN_NORMAL = ['BME', 'Chinatown', 'Crop', 'EOGHorizontalSignal', 'EOGVerticalSignal', 'GunPointAgeSpan',
             'GunPointMaleVersusFemale', 'GunPointOldVersusYoung', 'HouseTwenty', 'InsectEPGRegularTrain',
             'InsectEPGSmallTrain', 'PigAirwayPressure', 'PigArtPressure', 'PigCVP', 'PowerCons', 'Rock',
             'SemgHandGenderCh2', 'SemgHandMovementCh2', 'SemgHandSubjectCh2', 'SmoothSubspace', 'UMD']
CONDITIONS = ("original", "fixperm", "indep", "sorted")
CLASSIFIERS = ("1nn", "rf", "minirocket", "catch22", "qfeat")
KEYS = ["dataset", "seed", "classifier", "condition"]


def normalize_zhang(x):
    """Verbatim from Zhang et al. (x.std() is the std of the whole, partly modified array)."""
    for a in range(x.shape[0]):
        x[a] = (x[a] - x[a].mean()) / x.std()


def stratified_resample_data(X_train, y_train, X_test, y_test, random_state=None):
    """Same logic as Zhang et al. / sktime: pool train+test, re-split per class keeping the train class counts."""
    all_labels = np.concatenate((y_train, y_test), axis=None)
    all_data = np.concatenate([X_train, X_test], axis=0)
    rng = check_random_state(random_state)
    unique_train, counts_train = np.unique(y_train, return_counts=True)
    unique_test, _ = np.unique(y_test, return_counts=True)
    assert list(unique_train) == list(unique_test)
    shape = list(X_train.shape)
    shape[0] = 0
    Xtr, ytr, Xte, yte = np.zeros(shape), np.zeros(0), np.zeros(shape), np.zeros(0)
    for i, label in enumerate(unique_train):
        idx = np.where(all_labels == label)[0]
        rng.shuffle(idx)
        tr, te = idx[:counts_train[i]], idx[counts_train[i]:]
        Xtr = np.concatenate([Xtr, all_data[tr]], axis=0)
        ytr = np.concatenate([ytr, all_labels[tr]], axis=None)
        Xte = np.concatenate([Xte, all_data[te]], axis=0)
        yte = np.concatenate([yte, all_labels[te]], axis=None)
    return Xtr, ytr, Xte, yte


def make_condition(cond, Xtr, Xte, seed, name):
    """Return transformed copies of (train, test)."""
    if cond == "original":
        return Xtr, Xte
    if cond == "fixperm":
        np.random.seed(seed)                      # exactly as in Zhang et al.
        tub = np.arange(Xtr.shape[1])
        np.random.shuffle(tub)
        return Xtr[:, tub], Xte[:, tub]
    if cond == "indep":
        rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
        return rng.permuted(Xtr, axis=1), rng.permuted(Xte, axis=1)
    if cond == "sorted":
        return np.sort(Xtr, axis=1), np.sort(Xte, axis=1)
    raise KeyError(cond)


def make_classifier(kind, seed, n_jobs, rf_trees):
    if kind == "1nn":
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(n_neighbors=1, metric="euclidean", algorithm="brute", n_jobs=n_jobs)
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=rf_trees, n_jobs=n_jobs, random_state=seed)
    if kind == "minirocket":
        from sktime.classification.kernel_based import RocketClassifier
        return RocketClassifier(rocket_transform="minirocket", n_jobs=n_jobs, random_state=seed)
    if kind == "catch22":
        from sktime.classification.feature_based import Catch22Classifier
        return Catch22Classifier(n_jobs=n_jobs, random_state=seed)
    if kind == "qfeat":
        # permutation-invariant baseline: random forest on 21 quantiles (0, 5, ..., 100 %) + mean + sd of each series
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import FunctionTransformer
        return make_pipeline(FunctionTransformer(quantile_features),
                             RandomForestClassifier(n_estimators=rf_trees, n_jobs=n_jobs, random_state=seed))
    raise KeyError(kind)


def quantile_features(X):
    X = np.asarray(X, dtype=float)
    return np.hstack([np.quantile(X, np.linspace(0, 1, 21), axis=1).T, X.mean(axis=1, keepdims=True), X.std(axis=1, keepdims=True)])


def _zrows(X):
    X = np.asarray(X, dtype=float)
    sd = X.std(axis=1, keepdims=True)
    return np.round((X - X.mean(axis=1, keepdims=True)) / np.where(sd > 0, sd, 1.0), 6)


def dedup_test(Xtr, Xte, yte):
    """Drop test series that duplicate a training series. Rows are compared after per-row z-scoring (rounded to 6 decimals),
    so that duplicates are also found in datasets normalised with the whole-array std of Zhang et al. (a shared shift and
    scale per row does not hide an exact copy)."""
    seen = {r.tobytes() for r in _zrows(Xtr)}
    keep = np.array([r.tobytes() not in seen for r in _zrows(Xte)])
    return Xte[keep], yte[keep]


def load_split(folder, name, seed):
    tr = ucr_io.load_dataset(folder, "train")
    te = ucr_io.load_dataset(folder, "test")
    Xtr, ytr, Xte, yte = tr["X"].copy(), tr["y"], te["X"].copy(), te["y"]
    if name in UN_NORMAL:
        normalize_zhang(Xtr)
        normalize_zhang(Xte)
    if seed != 0:
        Xtr, ytr, Xte, yte = stratified_resample_data(Xtr, ytr, Xte, yte, random_state=seed)
    return np.ascontiguousarray(Xtr), np.asarray(ytr), np.ascontiguousarray(Xte), np.asarray(yte)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--classifiers", nargs="+", default=list(CLASSIFIERS), choices=CLASSIFIERS)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--exclude", nargs="*", default=["Fungi"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--rf-trees", type=int, default=200)
    ap.add_argument("--dedup", action="store_true", help="remove test series that exactly equal a training series (review comment 68); write to a separate output file")
    a = ap.parse_args()

    k, n_shards = map(int, a.shard.split("/"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {tuple(r[c] for c in KEYS) for r in rows}

    entries = [e for e in ucr_io.list_datasets(ucr_io.find_root(a.root)) if e[1] == "main" and e[0] not in a.exclude]
    if a.only:
        entries = [e for e in entries if e[0] in a.only]
    entries = [e for i, e in enumerate(entries) if i % n_shards == k]

    for i, (name, _, folder) in enumerate(entries, 1):
        t_ds = time.time()
        try:
            probe = ucr_io.load_dataset(folder, "all")
            if not probe["usable_as_is"]:
                print(f"[{i}/{len(entries)}] {name}: skipped (ragged or missing values)")
                continue
        except Exception as e:
            print(f"[{i}/{len(entries)}] {name}: load error {e}")
            continue
        for seed in a.seeds:
            todo = [(c, cond) for c in a.classifiers for cond in a.conditions if (name, seed, c, cond) not in done]
            if not todo:
                continue
            try:
                Xtr, ytr, Xte, yte = load_split(folder, name, seed)
            except Exception as e:
                rows.append({"dataset": name, "seed": seed, "classifier": "-", "condition": "-", "accuracy": np.nan,
                             "error": f"split: {type(e).__name__}: {e}"})
                continue
            if a.dedup:
                Xte, yte = dedup_test(Xtr, Xte, yte)
                if len(yte) == 0:
                    continue
            vals, cnts = np.unique(ytr, return_counts=True)
            chance = float((yte == vals[np.argmax(cnts)]).mean())     # accuracy of always predicting the train majority class
            for cond in a.conditions:
                Ttr, Tte = make_condition(cond, Xtr, Xte, seed, name)
                for c in a.classifiers:
                    if (name, seed, c, cond) in done:
                        continue
                    t0 = time.time()
                    try:
                        clf = make_classifier(c, seed, a.n_jobs, a.rf_trees).fit(Ttr, ytr)
                        acc, err = float((clf.predict(Tte) == yte).mean()), ""
                    except Exception as e:
                        acc, err = np.nan, f"{type(e).__name__}: {e}"
                    rows.append({"dataset": name, "seed": seed, "classifier": c, "condition": cond, "accuracy": acc,
                                 "chance_majority": chance, "n_train": len(Xtr), "n_test": len(Xte),
                                 "length": Xtr.shape[1], "seconds": round(time.time() - t0, 2), "error": err})
            pd.DataFrame(rows).to_csv(out, index=False)
        print(f"[{i}/{len(entries)}] {name:30s} {time.time() - t_ds:7.1f}s", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"done: {len(rows)} rows in {out}; errors: {sum(1 for r in rows if r.get('error'))}")


if __name__ == "__main__":
    main()
