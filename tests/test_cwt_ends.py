"""The continuous wavelet transform must not treat the values beyond the ends of a series as zeros:
a series that ends away from zero would then get a transient at each end."""
import numpy as np
import pytest
from scipy.signal import lfilter

from pyhctsa.operations.wavelet import cwt
from pyhctsa.toolboxes.pywavelets.cwt import _custom_cwt
from pyhctsa.utils import z_score

SCALES = np.arange(1, 33)
WAVELETS = ['db3', 'morl']


def _transform(y, w_name):
    return _custom_cwt(y, SCALES, w_name, precision=10)


def _ar1(n, phi=0.7, seed=0, burn=200):
    return lfilter([1.0], [1.0, -phi], np.random.default_rng(seed).standard_normal(n + burn))[burn:]


@pytest.mark.parametrize('w_name', WAVELETS)
@pytest.mark.parametrize('offset', [100.0, -1e4])
def test_features_do_not_depend_on_an_offset(w_name, offset):
    y = _ar1(1000)
    want, got = cwt(y, w_name), cwt(y + offset, w_name)
    assert set(want) == set(got)
    for key in want:
        assert got[key] == pytest.approx(want[key], rel=1e-6, abs=1e-8), key


@pytest.mark.parametrize('w_name', WAVELETS + ['sym2', 'cmor1.5-1.0'])
def test_coefficients_do_not_depend_on_an_offset(w_name):
    y = _ar1(500)
    want = _transform(y, w_name)
    np.testing.assert_allclose(_transform(y + 1e4, w_name), want, atol=1e-9)
    np.testing.assert_allclose(_transform(3 * y, w_name), 3 * want, atol=1e-12)


@pytest.mark.parametrize('w_name', WAVELETS)
def test_constant_series_has_zero_coefficients(w_name):
    assert np.all(_transform(np.full(500, 0.1), w_name) == 0)


@pytest.mark.parametrize('w_name', WAVELETS)
@pytest.mark.parametrize('n', [40, 1000])
def test_series_is_extended_by_symmetric_reflection(w_name, n):
    # the same coefficients as in the middle of an explicitly reflected series; at n = 40 the wavelets
    # are wider than the series at the larger scales
    y = _ar1(n)
    period = np.concatenate([y, y[::-1]])
    reflected = np.tile(period, 2 * (600 // n + 1) + 1)
    first = 2 * n * (600 // n + 1)
    want = _transform(reflected, w_name)[:, first:first + n]
    np.testing.assert_allclose(_transform(y, w_name), want, atol=1e-10)


@pytest.mark.parametrize('w_name', WAVELETS)
def test_interior_coefficients_do_not_depend_on_values_beyond_the_ends(w_name):
    x = _ar1(2000)
    reach = {'db3': 81, 'morl': 257}[w_name]  # half the width of the wavelet at scale 32
    inside = _transform(x, w_name)[:, 500 + reach:1500 - reach]
    np.testing.assert_allclose(_transform(x[500:1500], w_name)[:, reach:-reach], inside, atol=1e-10)


@pytest.mark.parametrize('w_name', WAVELETS)
def test_random_walk_has_no_transient_at_its_ends(w_name):
    # z-scored random walks end far from zero. Near the ends, compare the coefficients with those
    # computed from the true neighboring samples of a longer walk, and with those of the zero-padded series
    err, err_zeros, largest = [], [], []
    for seed in range(20):
        x = np.cumsum(np.random.default_rng(seed).standard_normal(3000))
        x = (x - x[1000:2000].mean()) / x[1000:2000].std()
        y = x[1000:2000]
        truth = _transform(x, w_name)[:, 1000:2000]
        zeros = _transform(np.pad(y, 1000), w_name)[:, 1000:2000]
        coefs = _transform(y, w_name)
        ends = np.r_[0:80, 920:1000]
        err.append(np.sqrt(np.mean((coefs - truth)[:, ends] ** 2)))
        err_zeros.append(np.sqrt(np.mean((zeros - truth)[:, ends] ** 2)))
        largest.append(np.max(np.abs(coefs)) / np.max(np.abs(truth)))
    assert np.mean(err) < 0.5 * np.mean(err_zeros)
    assert 0.9 < np.mean(largest) < 1.1


@pytest.mark.parametrize('w_name', WAVELETS)
def test_registered_features_of_a_trend_reflect_the_noise_and_not_the_ends(w_name):
    # a straight line with a little noise: without a transient, the largest power is not concentrated at the ends
    y = z_score(np.arange(1000) + 10 * np.random.default_rng(0).standard_normal(1000))
    assert cwt(y, w_name)['pover99'] < 0.2


@pytest.mark.parametrize('w_name', WAVELETS)
def test_mean_coefficient_depends_only_on_the_ends_and_is_not_an_output(w_name):
    y = _ar1(1000)
    changed = y.copy()
    changed[130:870] = 3 * _ar1(740, seed=1) + 5
    means = [np.mean(_transform(x, w_name)) for x in (y, changed)]
    assert means[1] == pytest.approx(means[0], abs=1e-4)
    assert 'meanC' not in cwt(y, w_name)
