"""Synthetic check of amplitude blindness: iid Gaussian noise whose variance follows a sinusoidal envelope over time;
the two classes differ only in the phase of the envelope (0 vs pi). Ordinal patterns of iid noise carry no class information at any delay.
A classifier that sees aligned positions can still separate the classes; an independent shuffle destroys that.
Control: AR(1) +0.8 vs -0.8 (order information in the patterns).
"""
import numpy as np, pandas as pd
import ordinfo as oi, synthetic as syn
from sktime.classification.kernel_based import RocketClassifier

N, L, B = 100, 128, 200

def env_noise(n, L, rng, amp=0.8):
    t = np.arange(L)[None, :]
    mk = lambda ph: (1 + amp * np.sin(2 * np.pi * t / L + ph)) * rng.standard_normal((n, L))
    return np.vstack([mk(0.0), mk(np.pi)]), np.array([0] * n + [1] * n)

def acc(Xtr, ytr, Xte, yte, seed=0):
    return float((RocketClassifier(rocket_transform="minirocket", random_state=seed).fit(Xtr, ytr).predict(Xte) == yte).mean())

rows = []
for name, gen in {"envelope_noise": env_noise, "ar_pos_neg": syn.ar_pos_neg}.items():
    rng = np.random.default_rng(7)
    X, y = gen(N, L, rng); Xt, yt = gen(N, L, np.random.default_rng(8))
    row = {"dataset": name}
    for tau in (1, 4, 8, 16):
        r = oi.order_information(X, y, d=4, tau=tau, n_surr=B, seed=1)
        row[f"score_tau{tau}"] = r["score"]["mm"]
    row["I_value"] = r["I_value"]["mm"]
    pr = np.random.default_rng(3)
    row["acc_original"] = acc(X, y, Xt, yt)
    row["acc_indep_shuffle"] = acc(pr.permuted(X, axis=1), y, pr.permuted(Xt, axis=1), yt)
    perm = np.random.default_rng(4).permutation(L)
    row["acc_fixed_perm"] = acc(X[:, perm], y, Xt[:, perm], yt)
    rows.append(row)
df = pd.DataFrame(rows); df.to_csv("fig/amplitude_test.csv", index=False); print(df.round(4).T)
