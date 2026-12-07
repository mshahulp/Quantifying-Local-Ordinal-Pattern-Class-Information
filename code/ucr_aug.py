"""UCR Augmented (Zhang, Batista, Kanhere 2025), re-implemented from their UCR_aug.py for our pooled (train+test) analysis.

Procedure, as in their script: (1) z-normalise each series of the 21 un-normalised datasets (per series, own std);
(2) add a Gaussian random walk (step sd 0.01) of length p = int(0.2 * L) in front of and behind each series, starting from
the first / last value; (3) cut a random window of length L + p so that the signal is shifted by a random amount
(left pad l ~ randint(1, p-1), right pad p - l).
Differences: we draw from a seeded numpy Generator (theirs uses the unseeded global state for padding and seed 0 for the shift),
so individual series differ from theirs; the construction is the same. Train and test are pooled in our analysis.
"""
import numpy as np

UN_NORMAL = ['BME', 'Chinatown', 'Crop', 'EOGHorizontalSignal', 'EOGVerticalSignal', 'GunPointAgeSpan',
             'GunPointMaleVersusFemale', 'GunPointOldVersusYoung', 'HouseTwenty', 'InsectEPGRegularTrain',
             'InsectEPGSmallTrain', 'PigAirwayPressure', 'PigArtPressure', 'PigCVP', 'PowerCons', 'Rock',
             'SemgHandGenderCh2', 'SemgHandMovementCh2', 'SemgHandSubjectCh2', 'SmoothSubspace', 'UMD']


def make_aug(X, rng, frac=0.2, std=0.01, normalize=False):
    X = np.asarray(X, dtype=float)
    n, L = X.shape
    p = int(L * frac)
    if p < 2:
        raise ValueError("series too short for padding")
    if normalize:
        X = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)
    front = X[:, [0]] + np.cumsum(rng.normal(0, std, (n, p)), axis=1)     # walk away from X[:,0]; flipped below
    end = X[:, [-1]] + np.cumsum(rng.normal(0, std, (n, p)), axis=1)
    full = np.concatenate([front[:, ::-1], X, end], axis=1)               # length L + 2p
    left = rng.integers(1, p, size=n)                                     # 1 .. p-1, as np.random.randint(1, p)
    out = np.empty((n, L + p))
    for i in range(n):
        out[i] = full[i, p - left[i]: p - left[i] + L + p]
    return out
