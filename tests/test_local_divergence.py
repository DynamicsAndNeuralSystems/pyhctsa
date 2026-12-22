"""local_divergence: a local, finite-time divergence of nearest neighbors (an FLI analogue)."""
import numpy as np
import pytest

from pyhctsa.operations.nonlinearity import local_divergence

N = 3000


def _logistic(r, n, burn=1000, x=0.4):
    out = np.empty(n + burn)
    for k in range(n + burn):
        x = r * x * (1 - x)
        out[k] = x
    return out[burn:]


def _z(y):
    return (y - y.mean()) / y.std()


@pytest.fixture(scope='module')
def series():
    rng = np.random.default_rng(1)
    return {
        'periodic': _z(_logistic(3.5, N) + 1e-6 * rng.standard_normal(N)),  # stable period 4
        'chaotic': _z(_logistic(4.0, N)),
        'intermittent': _z(_logistic(3.8282, N)),  # type-I intermittency below the period-3 window
        'noise': rng.standard_normal(N),
    }


def test_orders_regular_chaotic_noise(series):
    # normalized divergence: pairs on a cycle stay together, chaotic pairs separate partly within
    # the horizon, and noise pairs decorrelate at once
    m = {k: local_divergence(y)['mean'] for k, y in series.items()}
    assert m['periodic'] < 0.2
    assert 0.2 < m['chaotic'] < 0.7
    assert m['noise'] > 0.7
    assert local_divergence(series['noise'])['frac_saturate'] > 0.3
    assert local_divergence(series['periodic'])['frac_saturate'] == 0


def test_intermittency_persists(series):
    # laminar phases and bursts make divergence persist along the trajectory
    ac = {k: local_divergence(y)['ac_disjoint'] for k, y in series.items()}
    assert ac['intermittent'] > 0.3
    for k in ('periodic', 'chaotic', 'noise'):
        assert abs(ac[k]) < 0.15


def test_scale_invariant(series):
    y = series['chaotic']
    a, b = local_divergence(y), local_divergence(3.7 * y + 2.0)
    assert a.keys() == b.keys()
    for k in a:
        assert a[k] == pytest.approx(b[k], rel=1e-9, abs=1e-12, nan_ok=True)


def test_degenerate_inputs_give_nan_dict():
    fields = local_divergence(np.random.default_rng(0).standard_normal(N)).keys()
    for y in (np.zeros(N), np.random.default_rng(0).standard_normal(40)):
        out = local_divergence(y)
        assert isinstance(out, dict) and out.keys() == fields
        assert all(np.isnan(v) for v in out.values())


def _brute_force_mean_h(y, tau, m, T, theiler):
    """The mean normalized divergence, with every equally near neighbor weighted equally."""
    X = np.column_stack([y[k * tau: y.size - (m - 1 - k) * tau] for k in range(m)])
    n_ref = X.shape[0] - T
    d_ref = np.sqrt(2 * np.sum(np.var(X, axis=0)))
    tol = 1e-12 * d_ref
    hs = []
    for r in range(n_ref):
        far = np.abs(np.arange(n_ref) - r) > theiler
        d = np.linalg.norm(X[:n_ref] - X[r], axis=1)
        d[~far] = np.inf
        d0 = d.min()
        if not (tol < d0 < d_ref):
            continue
        h = []
        for j in np.flatnonzero(d <= d0 + tol)[:100]:
            sep = [np.linalg.norm(X[r + t] - X[j + t]) for t in range(1, T + 1)]
            with np.errstate(divide='ignore'):
                g = np.max(np.log(np.array(sep) / d0))
            if np.isfinite(g):
                h.append(g / np.log(d_ref / d0))
        if h:
            hs.append(np.mean(h))
    return np.mean(hs)


def test_tied_neighbors_weighted_equally():
    # a coarsely quantized series has many equally near neighbors; each counts equally
    rng = np.random.default_rng(3)
    y = np.round(2 * _z(_logistic(3.9, 600)) + 0.3 * rng.standard_normal(600))
    out = local_divergence(y, embed_params=[2, 3], horizon=6, theiler_win=3)
    assert out['mean'] == pytest.approx(_brute_force_mean_h(y, 2, 3, 6, 3), rel=1e-10)
