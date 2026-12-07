import numpy as np
import pytest

import audit_ucr
import ucr_io


def _write(folder, name, split, rows, sep="\t"):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{name}_{split}.tsv", "w") as f:
        for r in rows:
            f.write(sep.join("NaN" if np.isnan(v) else repr(float(v)) for v in r) + "\n")


@pytest.fixture
def fake_root(tmp_path):
    root = tmp_path / "wrap" / "UCRArchive_2018"
    rng = np.random.default_rng(0)
    # clean dataset
    for s, n in (("TRAIN", 6), ("TEST", 4)):
        _write(root / "Clean", "Clean", s, [[1 + i % 2, *rng.standard_normal(20)] for i in range(n)])
    # ragged dataset (trailing NaN) lives in the special folder
    adj = root / ucr_io.ADJUSTED_DIR / "Ragged"
    rows = [[1, *rng.standard_normal(20)], [2, *rng.standard_normal(15), *[np.nan] * 5]]
    _write(adj, "Ragged", "TRAIN", rows)
    _write(adj, "Ragged", "TEST", rows)
    # dataset with an inner NaN, comma separated
    _write(root / "Gappy", "Gappy", "TRAIN", [[1, 1, 2, np.nan, 3, 4], [2, 5, 4, 3, 2, 1]], sep=",")
    _write(root / "Gappy", "Gappy", "TEST", [[1, 1, 2, 3, 3, 4]], sep=",")
    return tmp_path / "wrap"


def test_find_root_descends_wrapper(fake_root):
    assert ucr_io.find_root(fake_root).name == "UCRArchive_2018"


def test_list_datasets_groups(fake_root):
    got = {(n, g) for n, g, _ in ucr_io.list_datasets(ucr_io.find_root(fake_root))}
    assert got == {("Clean", "main"), ("Gappy", "main"), ("Ragged", "adjusted")}


def test_clean_load(fake_root):
    folder = [f for n, g, f in ucr_io.list_datasets(ucr_io.find_root(fake_root)) if n == "Clean"][0]
    D = ucr_io.load_dataset(folder, "all")
    assert D["X"].shape == (10, 20) and D["usable_as_is"] and set(D["y"]) == {1, 2}
    assert ucr_io.load_dataset(folder, "train")["X"].shape[0] == 6


def test_ragged_and_inner_nan_flagged(fake_root):
    d = {n: f for n, g, f in ucr_io.list_datasets(ucr_io.find_root(fake_root))}
    R = ucr_io.load_dataset(d["Ragged"], "train")
    assert R["ragged"] and not R["usable_as_is"] and R["valid_len"].tolist() == [20, 15]
    G = ucr_io.load_dataset(d["Gappy"], "train")
    assert G["inner_nan"] == 1 and not G["usable_as_is"]


def test_audit_runs_and_records_flags(fake_root):
    df = audit_ucr.audit(fake_root, "train")
    assert len(df) == 3 and (df.error == "").all()
    assert df.set_index("dataset").loc["Clean", "usable_as_is"]
    assert not df.set_index("dataset").loc["Ragged", "usable_as_is"]


def test_run_ucr_resumable_and_skips(fake_root, tmp_path):
    import subprocess, sys
    import pandas as pd
    out = tmp_path / "o.csv"
    cmd = [sys.executable, "run_ucr.py", str(fake_root), str(out), "--B", "5", "--d", "3", "--tau", "1",
           "--group", "both"]
    r1 = subprocess.run(cmd, capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr
    df = pd.read_csv(out)
    assert set(df.dataset) == {"Clean"}                       # Ragged and Gappy are skipped, not run
    skipped = pd.read_csv(f"{out}.skipped.csv")
    assert set(skipped.dataset) == {"Ragged", "Gappy"}
    r2 = subprocess.run(cmd, capture_output=True, text=True)  # rerun: nothing new, identical file
    assert pd.read_csv(out).equals(df)


def test_make_aug_shape_continuity_and_shift():
    import ucr_aug
    rng = np.random.default_rng(0)
    X = np.cumsum(rng.standard_normal((50, 100)), axis=1)
    A = ucr_aug.make_aug(X, np.random.default_rng(1), frac=0.2)
    assert A.shape == (50, 120)
    for i in range(50):                                    # original series appears contiguously, shifted by 1..19
        k = [s for s in range(0, 21) if np.allclose(A[i, s:s + 100], X[i])]
        assert len(k) == 1 and 1 <= 20 - k[0] <= 19
    assert np.abs(np.diff(A, axis=1)).max() < np.abs(np.diff(X, axis=1)).max() + 1   # no jumps at junctions
    z = ucr_aug.make_aug(X, np.random.default_rng(1), normalize=True)
    assert np.allclose(z[:, :].std(axis=1) > 0, True)
    assert np.array_equal(ucr_aug.make_aug(X, np.random.default_rng(1)), A)          # deterministic
