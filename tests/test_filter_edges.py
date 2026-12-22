"""Filters that reach beyond the ends of a series (resampling, running mean) must not treat
the missing values as zeros: a constant added to the series would then create a transient at each end."""
import numpy as np
import pytest
from scipy.signal import lfilter, resample_poly

from pyhctsa.operations import model_fit, pre_process as pp
from pyhctsa.utils import _resample_poly, z_score

OFFSETS = [100.0, -1e4]


def _ar1(n, phi=0.7, seed=0, burn=200):
    return lfilter([1.0], [1.0, -phi], np.random.default_rng(seed).standard_normal(n + burn))[burn:]


def _assert_same(a, b, **tol):
    assert set(a) == set(b)
    for k in a:
        np.testing.assert_allclose(b[k], a[k], err_msg=k, **tol)


# ---------------------------------------------------------------- the resampling helper
@pytest.mark.parametrize('up,down', [(1, 2), (2, 1), (3, 1), (3, 7), (20, 1), (1, 20), (1999, 10000)])
def test_resample_poly_offset_scale_and_level(up, down):
    y = _ar1(1000)
    r = _resample_poly(y, up, down)
    assert len(r) == -(-1000 * up // down)
    for c in OFFSETS:
        np.testing.assert_allclose(_resample_poly(y + c, up, down) - c, r, atol=1e-10)
    np.testing.assert_allclose(_resample_poly(3 * y, up, down), 3 * r, atol=1e-12)
    np.testing.assert_allclose(_resample_poly(np.full(500, 7.0), up, down), 7.0, rtol=1e-14)


@pytest.mark.parametrize('up,down', [(1, 2), (2, 1)])
def test_resample_poly_interior_is_scipys(up, down):
    # only the outputs within the filter's reach of an end (10 * max(up, down) / down) depend on the padding
    y = z_score(_ar1(1000))
    k = 10 * max(up, down) // down + 1
    np.testing.assert_allclose(_resample_poly(y, up, down)[k:-k], resample_poly(y, up, down)[k:-k], atol=1e-12)


@pytest.mark.parametrize('up,down', [(1, 2), (2, 1), (1, 10)])
def test_resample_poly_ends_follow_a_slow_series(up, down):
    # against the same samples resampled with their true neighbors: a random walk, whose ends are far from its mean
    err, err_zero = [], []
    for seed in range(20):
        x = np.cumsum(np.random.default_rng(seed).standard_normal(3000))
        x -= x[1000:2000].mean()  # so that zero-padding pads with the mean
        y = x[1000:2000]
        truth = resample_poly(x, up, down)[1000 * up // down:2000 * up // down]
        err.append(np.max(np.abs(_resample_poly(y, up, down) - truth)) / y.std())
        err_zero.append(np.max(np.abs(resample_poly(y, up, down) - truth)) / y.std())
    assert np.mean(err) < 0.2 * np.mean(err_zero)


# ---------------------------------------------------------------- the running mean
def test_running_mean_complete_windows():
    y = _ar1(50) + 10
    for n in (1, 2, 5, 50):
        want = [np.mean(y[i:i + n]) for i in range(50 - n + 1)]
        np.testing.assert_allclose(pp._running_mean(y, n), want, rtol=1e-13)
    assert pp._running_mean(y, 51).size == 0


# ---------------------------------------------------------------- the features
@pytest.mark.parametrize('meth', ['resample_1_2', 'resample_2_1', 'resample_3_7', 'rav2', 'rav10',
                                  'medianf3', 'poly1', 'diff1', 'spline24'])
def test_preproc_compare_offset_invariance(meth):
    y = _ar1(1000)
    want = pp.preproc_compare(y, meth)
    want_x = want.pop('kscn_peaksepx')
    for c in OFFSETS:
        got = pp.preproc_compare(y + c, meth)
        # the position of a peak on a grid of 1000 points: rounding can move it by one grid cell (about 0.01),
        # as the peak of the fitted normal lies midway between two cells
        assert got.pop('kscn_peaksepx') == pytest.approx(want_x, abs=0.02)
        _assert_same(want, got, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('meth', ['rav', 'resampleup', 'resampledown', 'medianf', 'diff'])
def test_preproc_iterate_offset_invariance(meth):
    y = _ar1(400)
    _assert_same(pp.preproc_iterate(y, meth), pp.preproc_iterate(y + 100, meth), rtol=1e-4, atol=1e-5)


def test_preproc_iterate_rav_compares_aligned_samples():
    # each running mean is compared with the last sample of its window
    y, n = _ar1(500), 5
    f = pp._iterate_stats(y, pp._running_mean(y, n), lead=n - 1)
    a, b = z_score(y[n - 1:]), z_score(pp._running_mean(y, n))
    norm = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))
    np.testing.assert_allclose(f[7:], [np.dot(a[:-1], b[1:]) / norm, np.dot(a[1:], b[:-1]) / norm,
                                       np.linalg.norm(a - b) / len(a)], rtol=1e-12)


def test_gp_resampled_input_moves_with_the_offset(monkeypatch):
    # the GP has zero mean (its input should be z-scored), so its fit depends on the level of the series,
    # but the points it is fitted to must be the same up to that level
    fitted = []

    def record(t, y, *args):
        fitted.append(y)
        return None, np.nan
    monkeypatch.setattr(model_fit, '_gp_fit_converged', record)
    y = z_score(_ar1(1000))
    points = []
    for c in (0.0, 100.0):
        fitted.clear()
        assert np.isnan(model_fit.gp_hyperparameters(y + c, max_n=200, resample_how='resample'))
        points.append(fitted[0])  # (a NaN result may then run the function on other series, to list its outputs)
    assert len(points[0]) == 200
    np.testing.assert_allclose(points[1] - 100, points[0], atol=1e-10)
