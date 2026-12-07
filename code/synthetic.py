"""Synthetic two-class datasets with a known answer about temporal order.

Each generator returns (X, y). Expected behaviour is stated before any run:
  order-dependent : classes differ only (or mainly) in temporal structure
  order-free      : classes differ in level/spread, or not at all
"""
import numpy as np


def _two_class(f0, f1, n, L, rng):
    X = np.vstack([f0(n, L, rng), f1(n, L, rng)])
    y = np.array([0] * n + [1] * n)
    return X, y


def _ar1(phi, n, L, rng, burn=50):
    e = rng.standard_normal((n, L + burn))
    x = np.zeros_like(e)
    for t in range(1, L + burn):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    x = x[:, burn:]
    return x / np.sqrt(1.0 / (1 - phi ** 2))  # same marginal variance for both classes


def sawtooth(n, L, rng, period=8, noise=0.15):
    """ORDER-DEPENDENT: rising vs falling ramps, nearly identical value distribution
    (the falling ramp is the rising one shifted by one level, so value-only information is small but not zero)."""
    t = np.arange(L)
    up = (t % period) / period
    ph = rng.integers(0, period, size=(n, 1))
    mk = lambda s: np.take_along_axis(np.tile(s, (n, 1)), (np.arange(L)[None, :] + ph) % L, 1)
    f0 = lambda n_, L_, r: mk(up) + noise * r.standard_normal((n_, L_))
    f1 = lambda n_, L_, r: mk(1 - up) + noise * r.standard_normal((n_, L_))
    return _two_class(f0, f1, n, L, rng)


def ar_pos_neg(n, L, rng, phi=0.8):
    """ORDER-DEPENDENT: AR(1) +phi vs -phi, same marginal distribution."""
    return _two_class(lambda n_, L_, r: _ar1(phi, n_, L_, r),
                      lambda n_, L_, r: _ar1(-phi, n_, L_, r), n, L, rng)


def sine_freq(n, L, rng, f0=0.05, f1=0.11, noise=0.2):
    """ORDER-DEPENDENT: two sine frequencies, random phase, same value distribution."""
    t = np.arange(L)[None, :]
    mk = lambda f: lambda n_, L_, r: (np.sin(2 * np.pi * f * t + r.uniform(0, 2 * np.pi, (n_, 1)))
                                      + noise * r.standard_normal((n_, L_)))
    return _two_class(mk(f0), mk(f1), n, L, rng)


def trend_easy(n, L, rng, noise=0.05):
    """ORDER-DEPENDENT: global rising vs falling trend, low noise."""
    t = np.linspace(-1, 1, L)[None, :]
    return _two_class(lambda n_, L_, r: t + noise * r.standard_normal((n_, L_)),
                      lambda n_, L_, r: -t + noise * r.standard_normal((n_, L_)), n, L, rng)


def trend_hard(n, L, rng, noise=0.3):
    """HARD CASE (not a pass/fail case): same trend, heavy noise. Local patterns see little."""
    return trend_easy(n, L, rng, noise=noise)


def level_only(n, L, rng, shift=1.0):
    """ORDER-FREE: iid noise, classes differ in mean."""
    return _two_class(lambda n_, L_, r: r.standard_normal((n_, L_)),
                      lambda n_, L_, r: shift + r.standard_normal((n_, L_)), n, L, rng)


def variance_only(n, L, rng):
    """ORDER-FREE: iid noise, classes differ in spread."""
    return _two_class(lambda n_, L_, r: r.standard_normal((n_, L_)),
                      lambda n_, L_, r: 2.0 * r.standard_normal((n_, L_)), n, L, rng)


def level_discrete(n, L, rng, shift=1.0):
    """ORDER-FREE with many ties: level_only rounded to integers (tie stress test)."""
    X, y = level_only(n, L, rng, shift)
    return np.round(X), y


def pure_noise(n, L, rng):
    """NULL: both classes identical iid noise."""
    return _two_class(lambda n_, L_, r: r.standard_normal((n_, L_)),
                      lambda n_, L_, r: r.standard_normal((n_, L_)), n, L, rng)


EXPECTED = {
    "sawtooth": "order", "ar_pos_neg": "order", "sine_freq": "order", "trend_easy": "order",
    "trend_hard": "hard",
    "level_only": "free", "variance_only": "free", "level_discrete": "free", "pure_noise": "free",
}
GENERATORS = {k: globals()[k] for k in
              ["sawtooth", "ar_pos_neg", "sine_freq", "trend_easy", "trend_hard",
               "level_only", "variance_only", "level_discrete", "pure_noise"]}
