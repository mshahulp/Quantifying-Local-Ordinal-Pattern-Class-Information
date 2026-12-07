"""Loader for the UCR archive (2018 layout: <root>/<Name>/<Name>_TRAIN.tsv and _TEST.tsv).

Written before seeing a real file, so the format is auto-detected:
  * delimiter: tab, comma or whitespace (decided from the first line)
  * first column = class label, remaining columns = values
  * trailing NaN = padding of shorter series (variable length); inner NaN = missing value
Use audit_ucr.py to see what the real files contain before trusting any result.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ADJUSTED_DIR = "Missing_value_and_variable_length_datasets_adjusted"
_EXTS = (".tsv", ".txt", ".csv")


def _has_split(folder: Path) -> bool:
    return any(folder.glob(f"{folder.name}_TRAIN.*"))


def find_root(base) -> Path:
    """Descend through single wrapper folders until dataset folders are found."""
    p = Path(base)
    for _ in range(4):
        kids = sorted(k for k in p.iterdir() if k.is_dir() and not k.name.startswith(("__", ".")))
        if any(_has_split(k) for k in kids):
            return p
        if len(kids) == 1:
            p = kids[0]
            continue
        sub = [k for k in kids if any(_has_split(c) for c in k.iterdir() if c.is_dir())]
        if sub:
            return p
        break
    raise FileNotFoundError(f"no <Name>/<Name>_TRAIN.* files found under {base}")


def list_datasets(root) -> list[tuple[str, str, Path]]:
    """[(name, group, folder)], group = 'main' or 'adjusted' (the special sub-folder)."""
    root = Path(root)
    out = []
    for k in sorted(root.iterdir()):
        if not k.is_dir() or k.name.startswith(("__", ".")):
            continue
        if _has_split(k):
            out.append((k.name, "main", k))
        elif k.name == ADJUSTED_DIR:
            out += [(c.name, "adjusted", c) for c in sorted(k.iterdir()) if c.is_dir() and _has_split(c)]
    return out


def _find_file(folder: Path, name: str, split: str) -> Path:
    for ext in _EXTS:
        f = folder / f"{name}_{split}{ext}"
        if f.exists():
            return f
    if any(folder.glob(f"{name}_{split}.arff")):
        raise NotImplementedError(f"{name}: only .arff found; convert to .tsv or ask for an ARFF reader")
    raise FileNotFoundError(f"{name}_{split}.* not found in {folder}")


def read_split(path) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, y): X float (n, L) possibly with NaN, y labels."""
    with open(path) as f:
        first = f.readline()
    if "\t" in first:
        df = pd.read_csv(path, header=None, sep="\t")
    elif "," in first:
        df = pd.read_csv(path, header=None, sep=",")
    else:
        df = pd.read_csv(path, header=None, sep=r"\s+", engine="python")
    a = df.to_numpy(dtype=float)
    y, X = a[:, 0], a[:, 1:]
    if np.all(np.isfinite(y)) and np.all(y == np.round(y)):
        y = y.astype(int)
    return X, y


def valid_lengths(X: np.ndarray) -> np.ndarray:
    """Length of each series up to its last finite value."""
    fin = np.isfinite(X)
    last = X.shape[1] - np.argmax(fin[:, ::-1], axis=1)
    return np.where(fin.any(axis=1), last, 0)


def load_dataset(folder, split: str = "train") -> dict:
    """split: 'train', 'test' or 'all' (train+test stacked)."""
    folder = Path(folder)
    name = folder.name
    parts = {"train": ["TRAIN"], "test": ["TEST"], "all": ["TRAIN", "TEST"]}[split]
    Xs, ys = zip(*(read_split(_find_file(folder, name, s)) for s in parts))
    width = max(x.shape[1] for x in Xs)
    Xs = [np.pad(x, ((0, 0), (0, width - x.shape[1])), constant_values=np.nan) for x in Xs]
    X, y = np.vstack(Xs), np.concatenate(ys)
    vl = valid_lengths(X)
    inner_nan = int(sum(np.isnan(X[i, :vl[i]]).sum() for i in range(len(X))))
    return {"name": name, "X": X, "y": y, "valid_len": vl,
            "ragged": bool(vl.min() != vl.max()), "inner_nan": inner_nan,
            "usable_as_is": bool(vl.min() == vl.max() == X.shape[1] and inner_nan == 0)}
