"""dip_statistic: Hartigan and Hartigan's (1985) distance of a sample from the nearest unimodal distribution.

Values known by hand, agreement with the definition (solved independently as linear programs) and with an
independent implementation, invariances, repeated values, and degenerate inputs."""

import numpy as np
import pytest
from scipy.optimize import linprog

from pyhctsa.calculator import FeatureCalculator
from pyhctsa.operations.distribution import dip_statistic


def dip(y):
    return dip_statistic(y, do_normalize=False)


def dip_by_definition(y):
    """min over unimodal G of max |F_N - G|, by one linear program for each distinct value as the mode.

    The unknowns are the largest difference d, and G just below and at each distinct value u_i. Between
    neighboring values G is a straight line, which is never worse than a curve (a mode strictly between two values
    is never better than one at either of them). G is continuous except at the mode, its slopes increase up to the
    mode and decrease after it.
    """
    u, counts = np.unique(y, return_counts=True)
    K, F = len(u), np.concatenate(([0], np.cumsum(counts))) / len(y)
    gap = np.diff(u)
    nv, d = 2 * K + 1, 2 * K
    best = np.inf
    for mode in range(K):
        A, b = [], []

        def at_most(terms, rhs=0.0):
            row = np.zeros(nv)
            for var, coef in terms:
                row[var] += coef
            A.append(row)
            b.append(rhs)

        for i in range(K):
            for var, f in ((2 * i, F[i]), (2 * i + 1, F[i + 1])):
                at_most([(var, 1), (d, -1)], f)
                at_most([(var, -1), (d, -1)], -f)
            at_most([(2 * i, 1), (2 * i + 1, -1)])
            if i != mode:
                at_most([(2 * i + 1, 1), (2 * i, -1)])
            if i < K - 1:
                at_most([(2 * i + 1, 1), (2 * i + 2, -1)])
            if 0 < i < K - 1 and i != mode:
                s = 1 if i < mode else -1
                at_most([(2 * i, s / gap[i - 1]), (2 * i - 1, -s / gap[i - 1]),
                         (2 * i + 2, -s / gap[i]), (2 * i + 1, s / gap[i])])
        cost = np.zeros(nv)
        cost[d] = 1
        res = linprog(cost, A_ub=np.array(A), b_ub=b, bounds=[(0, 1)] * nv)
        assert res.status == 0
        best = min(best, res.fun)
    return best


@pytest.mark.parametrize("n", [2, 3, 4, 10, 101, 1000])
def test_evenly_spaced_values_have_the_smallest_dip(n):
    assert dip(np.arange(n)) == pytest.approx(1 / (2 * n), rel=1e-12)
    assert dip_statistic(np.arange(n)) == pytest.approx(1 / (2 * np.sqrt(n)), rel=1e-12)


def test_values_known_by_hand():
    # two atoms: the mode takes the larger one, and the smaller is halved
    assert dip([0] * 70 + [1] * 30) == pytest.approx(0.15)
    assert dip([0, 1] * 50) == pytest.approx(0.25)   # the largest dip of any distribution
    # two far-apart pairs of close values approach the same limit
    assert dip([0, 1e-9, 1, 1 + 1e-9]) == pytest.approx(0.25, abs=1e-8)
    # any three distinct values
    assert dip([0, 1, 50]) == pytest.approx(1 / 6)
    # one atom in evenly spaced values is unimodal: it costs nothing if it is the mode
    assert dip(np.concatenate((np.arange(11), np.full(20, 5)))) == pytest.approx(1 / (2 * 31))


@pytest.mark.parametrize("kind", ["continuous", "two groups", "integers", "partly tied"])
def test_agrees_with_the_definition(kind):
    rng = np.random.default_rng(3)
    for _ in range(40):
        n = int(rng.integers(2, 15))
        y = {"continuous": lambda: rng.standard_normal(n),
             "two groups": lambda: rng.standard_normal(n) + 6 * (rng.random(n) < 0.5),
             "integers": lambda: rng.integers(0, 5, n).astype(float),
             "partly tied": lambda: rng.integers(0, 3, n) + rng.choice([0, 0.3], n)}[kind]()
        assert dip(y) == pytest.approx(dip_by_definition(y), abs=1e-9)


# reference values from the Python package diptest 0.12.0 (dipstat), used as a black box
REFERENCE = {"sine": 0.06104827640008728, "sum of sines": 0.011095174141031023, "cubed": 0.02610759421777574,
             "log": 0.00125, "rounded": 0.07, "trend": 0.007985559871811057}


def _reference_series(name):
    t = np.arange(1, 401)
    return {"sine": np.sin(0.7 * t), "sum of sines": np.sin(0.7 * t) + 0.8 * np.sin(0.31 * t + 1),
            "cubed": np.sin(0.7 * t) ** 3 + 0.01 * np.cos(1.3 * t), "log": np.log(t),
            "rounded": np.round(3 * np.sin(0.7 * t) + 2 * np.cos(0.213 * t)),
            "trend": 0.01 * t + np.sin(1.1 * t)}[name]


@pytest.mark.parametrize("name", list(REFERENCE))
def test_agrees_with_an_independent_implementation(name):
    assert dip(_reference_series(name)) == pytest.approx(REFERENCE[name], rel=1e-10)


@pytest.mark.parametrize("kind", ["normal", "two groups", "rounded"])
def test_invariances(kind):
    rng = np.random.default_rng(5)
    y = rng.standard_normal(500)
    y = {"normal": y, "two groups": y + 3 * (rng.random(500) < 0.4), "rounded": np.round(4 * y) / 4}[kind]
    d = dip_statistic(y)
    assert dip_statistic(rng.permutation(y)) == d             # order: exact
    assert dip_statistic(8 * y) == d                          # scale: exact for a power of two
    assert dip_statistic(-y) == pytest.approx(d, rel=1e-12)   # sign
    assert dip_statistic(3.7e-5 * y) == pytest.approx(d, rel=1e-12)
    assert dip_statistic(100 + 3.7 * y) == pytest.approx(d, rel=1e-9)


def test_two_groups_stand_out_and_one_group_does_not_grow_with_length():
    rng = np.random.default_rng(0)
    for n in (200, 1000, 5000):
        assert dip_statistic(rng.standard_normal(n)) < 0.5
        assert dip_statistic(rng.random(n)) < 0.7
        assert dip_statistic(rng.standard_t(2, n)) < 0.5
        assert dip_statistic(rng.standard_normal(n) + 5 * (np.arange(n) % 2)) > 1.2


def test_coarse_rounding_raises_the_dip():
    # an atom away from the mode costs at least half its size
    y = np.round(np.random.default_rng(1).standard_normal(1000))
    second = np.sort(np.unique(y, return_counts=True)[1])[-2] / 1000
    assert dip(y) >= second / 2 - 1e-12
    assert dip(y) == pytest.approx(dip_by_definition(y), abs=1e-9)


def test_degenerate_inputs():
    assert dip_statistic(np.ones(20)) == 0
    assert dip_statistic([3.0]) == 0
    for bad in ([], [0, 1, np.nan, 2], [0, 1, np.inf, 2]):
        assert np.isnan(dip_statistic(bad))
    # values too close together for their distances to be resolved relative to the range
    assert 0 < dip([-1.0, 1e-20, 2e-20, 3e-20, 1.0]) <= 0.25
    y = np.random.default_rng(2).standard_normal(100)
    before = y.copy()
    dip_statistic(y)
    np.testing.assert_array_equal(y, before)   # the input is not sorted in place


def test_registered_as_one_feature_of_the_default_set():
    calc = FeatureCalculator()
    labels = [f for f in calc.feature_funcs if f.startswith("dip_statistic")]
    assert labels == ["dip_statistic"]
    f = calc.feature_funcs["dip_statistic"]
    y = 5 + 2 * np.random.default_rng(4).standard_normal(300)
    assert f(y) == pytest.approx(dip_statistic(y), rel=1e-9)
    assert np.isnan(f(np.array([0.0, 1.0, 5.0])))   # below min_length
    assert np.isfinite(f(np.array([0.0, 1.0, 5.0, 6.0])))
