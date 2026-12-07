import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import run_classifiers as rc
from test_ucr_io import _write


def test_sorted_is_invariant_to_any_shuffle():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((6, 40))
    A, _ = rc.make_condition("sorted", X, X, 0, "d")
    B, _ = rc.make_condition("sorted", rng.permuted(X, axis=1), X, 0, "d")
    assert np.array_equal(A, B)


def test_fixperm_same_permutation_for_every_series_and_matches_numpy_seed():
    X = np.arange(30, dtype=float).reshape(3, 10) + np.arange(3)[:, None] * 100
    tr, te = rc.make_condition("fixperm", X, X[:2], 3, "d")
    np.random.seed(3)
    tub = np.arange(10)
    np.random.shuffle(tub)                         # what Zhang's scripts do
    assert np.array_equal(tr, X[:, tub]) and np.array_equal(te, X[:2][:, tub])


def test_indep_shuffle_differs_per_series_and_keeps_values():
    X = np.tile(np.arange(20, dtype=float), (4, 1))
    tr, _ = rc.make_condition("indep", X, X, 1, "d")
    assert np.array_equal(np.sort(tr, axis=1), np.sort(X, axis=1))
    assert len({tuple(r) for r in tr}) > 1           # not the same permutation for all rows
    tr2, _ = rc.make_condition("indep", X, X, 1, "d")
    assert np.array_equal(tr, tr2)                   # deterministic


def test_resample_keeps_class_counts_and_sizes():
    rng = np.random.default_rng(0)
    Xtr, ytr = rng.standard_normal((12, 8)), np.repeat([1, 2, 3], 4)
    Xte, yte = rng.standard_normal((9, 8)), np.repeat([1, 2, 3], 3)
    a, b, c, d = rc.stratified_resample_data(Xtr, ytr, Xte, yte, random_state=2)
    assert a.shape == (12, 8) and c.shape == (9, 8)
    assert sorted(np.unique(b, return_counts=True)[1]) == [4, 4, 4] and sorted(np.unique(d, return_counts=True)[1]) == [3, 3, 3]
    assert not np.array_equal(a, Xtr)


def test_normalize_zhang_matches_verbatim_loop():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((5, 20)) * 3 + 2
    Y = X.copy()
    for a in range(Y.shape[0]):
        Y[a] = (Y[a] - Y[a].mean()) / Y.std()
    rc.normalize_zhang(X)
    assert np.allclose(X, Y)


@pytest.fixture
def fake_archive(tmp_path):
    root = tmp_path / "UCRArchive_2018"
    rng = np.random.default_rng(0)
    t = np.arange(40)
    for name in ("Alpha", "Beta"):
        for split, n in (("TRAIN", 12), ("TEST", 12)):
            rows = []
            for i in range(n):
                c = 1 + i % 2
                x = np.sin(2 * np.pi * t / (8 if c == 1 else 14) + rng.uniform(0, 6)) + 0.2 * rng.standard_normal(40)
                rows.append([c, *x])
            _write(root / name, name, split, rows)
    return tmp_path


def test_end_to_end_cheap_classifiers_resumable(fake_archive, tmp_path):
    out = tmp_path / "o.csv"
    cmd = [sys.executable, "run_classifiers.py", str(fake_archive), str(out), "--classifiers", "1nn", "rf",
           "--seeds", "0", "1", "--rf-trees", "20", "--n-jobs", "1"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    df = pd.read_csv(out)
    assert len(df) == 2 * 2 * 2 * 4 and df.error.fillna("").eq("").all()
    assert df.accuracy.between(0, 1).all()
    s = df[(df.condition == "sorted")].groupby(["dataset", "seed", "classifier"]).accuracy.first()
    assert len(s) == 8
    again = subprocess.run(cmd, capture_output=True, text=True)
    assert again.returncode == 0 and pd.read_csv(out).equals(df)       # rerun adds nothing


@pytest.mark.slow
def test_minirocket_and_catch22_run(fake_archive, tmp_path):
    out = tmp_path / "o2.csv"
    r = subprocess.run([sys.executable, "run_classifiers.py", str(fake_archive), str(out), "--classifiers", "minirocket",
                        "catch22", "--seeds", "0", "--only", "Alpha", "--conditions", "original", "indep", "--n-jobs", "1"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    df = pd.read_csv(out)
    assert len(df) == 4 and df.error.fillna("").eq("").all() and df.accuracy.notna().all()
