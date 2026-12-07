import itertools
from math import factorial

import numpy as np
import pytest

import ordinfo as oi


@pytest.mark.parametrize("d", [2, 3, 4, 5])
def test_codes_are_lexicographic_rank_of_pattern(d):
    perms = list(itertools.permutations(range(d)))  # lexicographic order
    X = np.array(perms, dtype=float)
    codes = oi.ordinal_codes(X, d=d, tau=1)  # one window per row
    assert codes.shape == (len(perms), 1)
    assert codes[:, 0].tolist() == list(range(factorial(d)))


def test_codes_delay_and_window_count():
    x = np.arange(10, dtype=float)[None, :]
    c = oi.ordinal_codes(x, d=3, tau=2)
    assert c.shape == (1, 6)
    assert (c == 0).all()  # strictly rising -> identity pattern


def test_ties_broken_by_time_order():
    # [1,1,0] ranks by stable argsort -> (1,2,0); same as distinct values [1,2,0]
    assert oi.ordinal_codes(np.array([[1.0, 1.0, 0.0]]), 3, 1)[0, 0] == \
           oi.ordinal_codes(np.array([[1.0, 2.0, 0.0]]), 3, 1)[0, 0]


def test_rejects_nan():
    with pytest.raises(ValueError):
        oi.ordinal_codes(np.array([[1.0, np.nan, 2.0, 3.0]]), 3, 1)


def test_mi_perfect_dependence_is_one_bit():
    N = np.array([[500, 0], [0, 500]])
    for m in oi.METHODS:
        assert oi.mutual_information(N, m) == pytest.approx(1.0, abs=0.01)


def test_mi_independent_is_near_zero():
    N = np.array([[250, 250], [250, 250]])
    assert oi.mutual_information(N, "plugin") == pytest.approx(0.0, abs=1e-12)


def test_dirichlet_entropy_uniform_limit():
    # large uniform counts: posterior-mean entropy -> log K
    n = np.full(8, 10_000)
    assert oi._h_dirichlet(n) == pytest.approx(np.log(8), abs=1e-3)


def test_plugin_matches_scipy_entropy():
    from scipy.stats import entropy
    n = np.array([5, 3, 2, 0, 10])
    assert oi._h_plugin(n) == pytest.approx(entropy(n))


def test_miller_madow_correction_size():
    n = np.array([5, 3, 2, 10])
    assert oi._h_mm(n) - oi._h_plugin(n) == pytest.approx(3 / (2 * 20))


def test_surrogate_keeps_values_within_series():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((5, 30))
    Xs = rng.permuted(X, axis=1)
    assert np.allclose(np.sort(X, 1), np.sort(Xs, 1))


def test_shuffled_patterns_near_uniform():
    rng = np.random.default_rng(1)
    X = rng.permuted(np.cumsum(rng.standard_normal((100, 200)), 1), axis=1)
    c = oi.ordinal_codes(X, 3, 1).ravel()
    freq = np.bincount(c, minlength=6) / c.size
    assert np.abs(freq - 1 / 6).max() < 0.01


def test_order_information_runs_and_is_deterministic():
    from synthetic import ar_pos_neg
    X, y = ar_pos_neg(30, 100, np.random.default_rng(0))
    a = oi.order_information(X, y, d=3, n_surr=20, seed=5)
    b = oi.order_information(X, y, d=3, n_surr=20, seed=5)
    assert a["score"] == b["score"]
    assert a["score"]["mm"] > 0.05


def test_label_permutation_p_separates_signal_from_null():
    from synthetic import ar_pos_neg, pure_noise
    Xa, ya = ar_pos_neg(20, 100, np.random.default_rng(0))
    Xn, yn = pure_noise(20, 100, np.random.default_rng(0))
    a = oi.order_information(Xa, ya, d=3, n_surr=49, seed=1)
    n = oi.order_information(Xn, yn, d=3, n_surr=49, seed=1)
    assert a["p_label"]["mm"] == pytest.approx(1 / 50)
    assert n["p_label"]["mm"] > 0.02
    assert abs(n["I_label_mean"]["mm"]) < 0.01


def test_break_ties_random_keeps_strict_order_and_breaks_ties():
    x = np.array([[1.0, 1.0, 1.0, 2.0, 3.0, 3.0]])
    y = oi.break_ties_random(x, seed=0)
    assert np.all(np.argsort(x[0], kind="stable")[[0, 3]] == [0, 3])
    assert len(np.unique(y)) == 6                      # all ties gone
    assert np.all(np.diff(np.sort(y[0])) > 0)
    assert y[0, 3] > y[0, :3].max() and y[0, 4] > y[0, 3]  # strict order between distinct values kept
    assert np.array_equal(oi.break_ties_random(x, 0), oi.break_ties_random(x, 0))  # deterministic


def test_tie_rate_confound_shuffle_baseline():
    # Same dynamics in both classes; only the tie RATE differs (sd 1 vs 0.3, rounded to integers).
    # With time-order ties the shuffled baseline carries class information; with random ties it must not.
    rng = np.random.default_rng(0)
    n, L = 60, 128

    def ar(sd):
        e = rng.standard_normal((n, L + 50))
        x = np.zeros_like(e)
        for t in range(1, L + 50):
            x[:, t] = 0.5 * x[:, t - 1] + e[:, t]
        return x[:, 50:] * sd

    X = np.round(np.vstack([ar(1.0), ar(0.3)]))
    y = np.repeat([0, 1], n)
    stable = oi.order_information(X, y, d=4, n_surr=20, seed=1)
    rand = oi.order_information(oi.break_ties_random(X, 1), y, d=4, n_surr=20, seed=1)
    assert stable["I_surr_mean"]["mm"] > 0.1          # confound present with time-order ties
    assert abs(rand["I_surr_mean"]["mm"]) < 0.005     # removed by random tie-breaking
