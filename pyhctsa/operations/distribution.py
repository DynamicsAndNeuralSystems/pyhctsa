import logging
import warnings
from typing import Dict, Union

import numpy as np
from ..utils import _iqr, _quantile
from numba import njit
from numpy.typing import ArrayLike
from scipy import stats
from scipy.optimize import brentq
from scipy.stats import beta as beta_dist
from scipy.stats import gamma as gamma_dist
from scipy.stats import expon, gumbel_l, lognorm, norm, rayleigh, uniform, weibull_min, skew, kurtosis

from ..toolboxes.distribution_fits.distfits import betafit, evfit, gamfit, wblfit
from ..fitting import goodness_of_fit
from ..robust import bf_exp_fit, bf_fit_density_curve, bf_half_sample_mode, bf_hist_edges, bf_ks_density, bf_remove_points, bf_residual_stats
from ..utils import IQR_TO_SIGMA, dict_output, _round_half_away, _sample_std, sign_change, simple_binner, x_corr

logger = logging.getLogger('pyhctsa')

def cumulants(x: ArrayLike, cum_what_may: str = 'skew1') -> float:
    """
    Distributional moments of the input data.

    Parameters
    ----------
    x : array-like
        The input time series.
    cum_what_may : str
        The type of higher order moment:
            - 'skew1': skewness
            - 'skew2': skewness correcting for bias
            - 'kurt1': kurtosis (3 for a Gaussian, not the excess kurtosis)
            - 'kurt2': kurtosis correcting for bias

    Returns
    -------
    float
        The specified higher order moment.
    """
    if cum_what_may == 'skew1':
        return skew(x, bias=True)
    if cum_what_may == 'skew2':
        return skew(x, bias=False)
    if cum_what_may == 'kurt1':
        return kurtosis(x, bias=True, fisher=False)
    if cum_what_may == 'kurt2':
        return kurtosis(x, bias=False, fisher=False)
    else:
        raise ValueError('Unknown cumulant. Choose either skew1, skew2, kurt1, or kurt2.')

@dict_output
def compare_ks_fit(x: ArrayLike, what_distn: str) -> dict:
    """
    Compares a fitted distribution with the smoothed distribution of the data.

    Fits a standard distribution to the data (by maximum likelihood) and compares it
    with a kernel-smoothed estimate of the distribution of the values. ("KS" here
    means kernel-smoothed, not Kolmogorov-Smirnov.) Both curves are evaluated on a
    common grid of 1000 points that covers the smoothed distribution and the body
    of the fitted distribution (out to where it falls to 1/100 of its peak, found by
    root finding; or, for a positive-only distribution whose density is unbounded or
    maximal at 0, from 0 to its 0.99 quantile). The smoothed distribution is
    evaluated at the grid points, and the fitted distribution as its mean density
    over each grid cell (its probability in the cell divided by the cell width),
    which stays finite where the density diverges. They are then compared by the
    area between them, the separation of their peaks, their overlap, and the
    relative entropy.

    The exponential and Rayleigh distributions require non-negative values, and the
    gamma, log-normal and Weibull distributions require positive values; NaN is
    returned if the data do not satisfy this (and for a constant series in the
    Rayleigh and exponential cases). For the beta distribution, the data are first
    rescaled to lie inside (0, 1), and all outputs are then in rescaled units.

    Parameters
    ----------
    x : array-like
        The input data vector.
    what_distn : str
        The type of distribution to fit to the data:
            - 'norm': Gaussian
            - 'ev': extreme value
            - 'uni': uniform
            - 'beta': beta
            - 'rayleigh': Rayleigh
            - 'exp': exponential
            - 'gamma': gamma
            - 'logn': log-normal
            - 'wbl': Weibull

    Returns
    -------
    dict
        adiff: the absolute area between the two distributions (0 for a perfect
        match, at most 2); peaksepy: the maximum of the fitted distribution minus
        that of the smoothed distribution; peaksepx: the position of the peak of
        the fitted distribution minus that of the smoothed distribution (NaN for the
        uniform, which has no peak); olapint:
        the overlap integral of the two distributions, multiplied by the standard
        deviation of the data so that it does not depend on their scale; relent:
        the relative entropy (Kullback-Leibler divergence), in nats, of the fitted
        distribution from the smoothed distribution.

    Notes
    -----
    adiff, olapint and relent do not depend on the scale of the data, but peaksepy
    and peaksepx do.
    """
    x = np.asarray(x, dtype=float)
    if what_distn not in ('norm', 'ev', 'uni', 'beta', 'rayleigh', 'exp', 'gamma', 'logn', 'wbl'):
        raise ValueError(f"Unknown distribution: {what_distn}.")
    if what_distn == 'beta':
        # a simple (crude) rescaling of the data into the open interval (0,1)
        if np.all(x == x[0]):
            logger.warning("Data are a constant; the beta distribution cannot be fitted.")
            return np.nan  # no variation to fit
        sd = _sample_std(x)
        x = (x - np.min(x) + 0.01 * sd) / (np.max(x) - np.min(x) + 0.02 * sd)
    n = len(x)
    x_step = _sample_std(x) / 100  # set a step size

    # ----------------------------
    # Fit distribution & find the support bounds over which to compare
    # ----------------------------
    # Each branch defines the fitted distribution `dist` and the threshold `thresh` below
    # which the density is negligible (1/100 of its peak). The edges of the fitted
    # distribution are the points where the density crosses `thresh`, searched outwards
    # from a starting point (`left_start`, `right_start`); for the positive-only
    # distributions the left edge is pinned at 0 (`left_start = None`) and the right
    # tail is searched from `tail_start`, or, when the density is unbounded at 0
    # (gamma shape < 1, Weibull shape < 1), the edge is the 0.99 quantile (for the
    # exponential, the limiting case, this is exactly where the density is 1/100 of its peak).
    tail_start = None
    right_quantile = None
    if what_distn == 'norm':
        # Normal distribution (normfit uses the unbiased standard deviation)
        loc, scale = np.mean(x), _sample_std(x)
        dist = norm(loc=loc, scale=scale)
        thresh = dist.pdf(loc) / 100.0
        left_start = right_start = np.mean(x)

    elif what_distn == 'ev':
        # Extreme value (left Gumbel) distribution
        loc, scale = evfit(x)
        dist = gumbel_l(loc=loc, scale=scale)
        thresh = dist.pdf(loc) / 100.0
        left_start = right_start = loc

    elif what_distn == 'uni':
        # Uniform distribution (peak of PDF = 1 / (b - a))
        loc, scale = uniform.fit(x)
        dist = uniform(loc=loc, scale=scale)
        thresh = dist.pdf(np.mean(x)) / 100.0
        left_start = right_start = np.mean(x)

    elif what_distn == 'beta':
        a, b = betafit(x)
        dist = beta_dist(a, b)
        thresh = 1e-5  # ok -- consistent since all scaled to the same range
        left_start = right_start = np.mean(x)

    elif what_distn == 'rayleigh':
        if np.any(x < 0):
            logger.warning("The data are not positive, but Rayleigh is a positive-only distribution.")
            return np.nan
        if np.all(x == x[0]):
            logger.warning("Data are a constant.")
            return np.nan
        scale = np.sqrt(np.mean(x ** 2) / 2)  # raylfit
        dist = rayleigh(scale=scale)
        thresh = dist.pdf(scale) / 100.0  # peak is at the scale parameter
        left_start, tail_start = None, scale

    elif what_distn == 'exp':
        if np.any(x < 0):
            logger.warning("The data contains negative values, but Exponential is a positive-only distribution.")
            return np.nan
        if np.all(x == x[0]):
            logger.warning("Data are a constant.")
            return np.nan
        # Exponential distribution (maximum likelihood: scale = mean); peak is at 0
        lam = np.mean(x)
        dist = expon(loc=0, scale=lam)
        thresh = dist.pdf(0) / 100.0
        left_start, tail_start = None, 0.0

    elif what_distn == 'gamma':
        if np.any(x <= 0):
            # (the gamma likelihood is degenerate at an exact zero: log(0) enters it)
            logger.warning("The data are not positive, but Gamma is a positive-only distribution.")
            return np.nan
        a, b = gamfit(x)
        if not (np.isfinite(a) and np.isfinite(b)):
            logger.warning("No finite gamma fit for this data.")
            return np.nan
        dist = gamma_dist(a, scale=b)
        if a < 1:
            right_quantile = gamma_dist(a, scale=b).ppf(0.99)   # density unbounded at 0
            thresh = np.nan
        else:
            thresh = dist.pdf((a - 1) * b) / 100.0
        left_start, tail_start = None, (a - 1) * b

    elif what_distn == 'logn':
        if np.any(x <= 0):
            logger.warning("The data are not positive, but Log-Normal is a positive-only distribution.")
            return np.nan
        # Log-normal distribution (lognfit uses the unbiased std of log(x)); peak is at the mode
        lx = np.log(x)
        mu, sigma = np.mean(lx), _sample_std(lx)
        mode = np.exp(mu - sigma ** 2)
        dist = lognorm(s=sigma, loc=0, scale=np.exp(mu))
        thresh = dist.pdf(mode) / 100.0
        left_start, tail_start = None, mode

    else:  # 'wbl'
        if np.any(x <= 0):
            logger.warning("The data are not positive, but Weibull is a positive-only distribution.")
            return np.nan
        a, c = wblfit(x)  # scale, shape
        if not (np.isfinite(a) and np.isfinite(c)):
            logger.warning("No finite Weibull fit for this data.")
            return np.nan
        dist = weibull_min(c, scale=a)
        if c <= 1:
            right_quantile = weibull_min(c, scale=a).ppf(0.99)   # peak at (or unbounded at) 0
            thresh = np.nan
            tail_start = 0.0
        else:
            mode = a * ((c - 1) / c) ** (1 / c)
            thresh = dist.pdf(mode) / 100.0
            tail_start = mode
        left_start = None

    pdf_func = dist.pdf
    if right_quantile is not None:
        xf = [0.0, float(right_quantile)]
    elif tail_start is not None:
        xf = [0.0, _density_edge(pdf_func, tail_start, +1, x_step, thresh)]
    else:
        xf = [_density_edge(pdf_func, left_start, -1, x_step, thresh),
              _density_edge(pdf_func, right_start, +1, x_step, thresh)]

    # ----------------------------
    # Estimate smoothed empirical distribution
    # ----------------------------
    f, xi, _ = bf_ks_density(x)
    xi = xi[f > 1e-6]  # only keep values greater than 1E-6
    if xi.size == 0:
        return np.nan
    # Round outward
    xi = [np.floor(xi[0] * 10) / 10, np.ceil(xi[-1] * 10) / 10]
    # Find appropriate range [x1 x2] that incorporates the full range of both
    x1 = min(xf[0], xi[0])
    x2 = max(xf[1], xi[1])

    # Rerun both over the same range
    xi = np.linspace(x1, x2, 1000)
    dx = xi[1] - xi[0]
    f, _, _ = bf_ks_density(x, xi)
    # The fitted distribution as its mean density over each grid cell [xi - dx/2, xi + dx/2]
    # (its probability in the cell divided by dx): finite where the density diverges (a gamma
    # or Weibull with shape < 1 at 0) and independent of where the grid points fall relative to
    # a jump (the ends of a uniform). The probability is a difference of the CDF below the
    # median and of the survival function above it, so that tail cells keep their precision.
    with np.errstate(all='ignore'):
        lo_edge, hi_edge = xi - dx / 2, xi + dx / 2
        use_lower = dist.cdf(xi) <= 0.5
        ffit = np.where(use_lower, dist.cdf(hi_edge) - dist.cdf(lo_edge),
                        dist.sf(lo_edge) - dist.sf(hi_edge)) / dx
        ffit = np.maximum(ffit, 0.0)  # (rounding)

    # ----------------------------
    # Statistics
    # ----------------------------
    # (max/argmax skip NaN, which a degenerate fit, such as one to a constant series, produces)
    out = {}
    with np.errstate(all='ignore'):
        # ADIFF: returns absolute area between the curves
        out['adiff'] = np.sum(np.abs(f - ffit) * dx)
        # PEAKSEPY: separation (in y) between the maxima of each distribution
        out['peaksepy'] = _nanmax_or_nan(ffit) - _nanmax_or_nan(f)
        # PEAKSEPX: separation (in x) between the maxima of each distribution
        # (NaN for the uniform: its density is flat, so it has no peak position)
        out['peaksepx'] = (np.nan if what_distn == 'uni'
                           else xi[_nanargmax_or_zero(ffit)] - xi[_nanargmax_or_zero(f)])
        # OLAPINT: overlap integral between the two curves; multiplying by std(x) makes
        # this scale-invariant
        out['olapint'] = np.sum(f * ffit * dx) * _sample_std(x)
        # RELENT: relative entropy of the two distributions (points where either
        # density is exactly zero are skipped: 0*log(0) := 0)
        r = (ffit != 0) & (f != 0)
        out['relent'] = np.sum(f[r] * np.log(f[r] / ffit[r]) * dx)

    return out


def _nanmax_or_nan(v: np.ndarray) -> float:
    """Maximum ignoring NaN; NaN if every element is NaN (or the input is empty)."""
    a = np.asarray(v, dtype=float).ravel()
    return float(np.nanmax(a)) if np.any(~np.isnan(a)) else float('nan')


def _nanargmax_or_zero(v: np.ndarray) -> int:
    """Index of the first maximum ignoring NaN; 0 if every element is NaN (or the input is empty)."""
    a = np.asarray(v, dtype=float).ravel()
    valid = np.flatnonzero(~np.isnan(a))
    return int(valid[np.argmax(a[valid])]) if valid.size else 0   # (np.nanargmax would mis-handle -inf)


def _density_edge(pdf_func, start: float, direction: int, x_step: float, thresh: float) -> float:
    """Point beyond ``start`` (in ``direction`` = +1 or -1) where a density falls to ``thresh``.

    The distance from ``start`` is doubled (beginning at ``x_step``) until the density is at most
    ``thresh``, and the crossing in the last bracket is located by root finding (Brent). A
    discontinuous density (e.g. a uniform) therefore gives its jump point. Returns ``start`` if
    the density is already at most ``thresh`` there.
    """
    if not pdf_func(start) > thresh:
        return float(start)
    inside, stride = float(start), float(x_step)
    for _ in range(200):
        outside = start + direction * stride
        if not np.isfinite(outside):
            break
        if not pdf_func(outside) > thresh:
            lo, hi = sorted((inside, outside))
            return float(brentq(lambda z: pdf_func(z) - thresh, lo, hi, xtol=1e-13 * (hi - lo),
                                rtol=4 * np.finfo(float).eps, maxiter=500))
        inside, stride = outside, stride * 2.0
    raise RuntimeError('Could not bracket the edge of the fitted distribution')


def withinp(x: ArrayLike, p: float = 1.0, mean_or_median: str = 'mean') -> float:
    """
    Proportion of data points within p standard deviations of the mean or median.

    Parameters
    -----------
    x : array-like
        The input time series.
    p : float
        The number (proportion) of standard deviations. Default is 1.0
    mean_or_median : str 
        Whether to use units of 'mean' and standard deviation, or 'median' 
        and rescaled interquartile range (``IQR_TO_SIGMA * IQR``,
        ``IQR_TO_SIGMA = 1/(2 Phi^{-1}(3/4))``).
        Default is ``'mean'``.

    Returns
    --------
    float: 
        The proportion of data points within p standard deviations.
    """
    x = np.asarray(x)
    N = len(x)

    if mean_or_median == 'mean':
        mu = np.mean(x)
        sig = _sample_std(x)
    elif mean_or_median == 'median':
        mu = np.median(x)
        iqr_val = _iqr(x)
        sig = IQR_TO_SIGMA * iqr_val
    else:
        raise ValueError(f"Unknown setting: '{mean_or_median}'")

    # The withinp statistic:
    return np.divide(np.sum((x >= mu - p * sig) & (x <= mu + p * sig)), N)

def unique(y: ArrayLike) -> float:
    """
    The proportion of the time series that are unique values.

    Parameters
    ----------
    y : array-like
        The input time series or data vector.

    Returns
    -------
    float
        The proportion of time series that are unique values.
    """
    y = np.asarray(y)
    return np.divide(len(np.unique(y)), len(y))

def spread(y: ArrayLike, spread_measure: str = 'std') -> float:
    """
    Measure of spread of the input time series.

    Returns the spread of the raw data vector using different statistical measures.

    Parameters
    ----------
    y : array-like
        The input time series.
    spread_measure : str, optional
        The spread measure to use:

        - 'std': standard deviation
        - 'iqr': interquartile range 
        - 'mad': mean absolute deviation
        - 'mead': median absolute deviation

        Default is ``'std'``.

    Returns
    -------
    float
        The calculated spread measure.
    """
    y = np.asarray(y)
    if spread_measure == 'std':
        out = _sample_std(y)
    elif spread_measure == 'iqr':
        out = _iqr(y)
    elif spread_measure == 'mad':
        # mean absolute deviation
        out = np.mean(np.absolute(y - np.mean(y, None)), None)
    elif spread_measure == 'mead':
        # median absolute deviation
        out = np.median(np.absolute(y - np.median(y, None)), None)
    else:
        raise ValueError('spread must be one of std, iqr, mad or mead')
    
    return out

def quantile(y: ArrayLike, p: float = 0.5) -> float:
    """ 
    Calculates the quantile value at a specified proportion, p.

    Parameters
    ----------
    y : array-like
        The input data vector.
    p : float 
        The quantile proportion. Default is 0.5, which is the median.

    Returns
    -------
    float: 
        The calculated quantile value.
    """
    y = np.asarray(y)    
    if not isinstance(p, (int, float)) or p < 0 or p > 1:
        raise ValueError("p must specify a proportion, in [0,1]")
    
    return float(_quantile(y, p))

def proportion_values(x: ArrayLike, prop_what: str = 'positive') -> float:
    """
    Calculate the proportion of values meeting specific conditions in a time series.

    Parameters
    ----------
    x : array-like
        Input time series.
    prop_what : str, optional
        Type of values to count:

        - 'zeros': values equal to zero
        - 'positive': values strictly greater than zero
        - 'geq0': values greater than or equal to zero

        Default is ``'positive'``.

    Returns
    -------
    float
        Proportion of values meeting the specified condition.
    """
    x = np.asarray(x)
    N = len(x)

    if prop_what == 'zeros':
        # returns the proportion of zeros in the input vector
        out = sum(x == 0) / N
    elif prop_what == 'positive':
        out = sum(x > 0) / N
    elif prop_what == 'geq0':
        out = sum(x >= 0) / N
    else:
        raise ValueError(f"Unknown condition to measure: {prop_what}")

    return out

def pleft(y: ArrayLike, th: float = 0.1) -> float:
    """
    Distance from the mean at which a given proportion of data are more distant.
    
    Finds the distance from the mean that is exceeded by a given proportion, `th`, of 
    the time-series data points (deviations above and below the mean are pooled). Normalizes 
    by the standard deviation of the time series.
    
    Parameters
    ----------
    y : array-like
        The input data vector.
    th : float, optional
        The proportion of data points further from the mean than the returned distance. 
        Default is 0.1.
    
    Returns
    -------
    float
        The distance from the mean exceeded by a proportion `th` of the data, normalized by 
        the standard deviation.
    """
    y = np.asarray(y)
    p = _quantile(np.abs(y - np.mean(y)), 1-th)
    # A proportion, th, of the data lie further than p from the mean
    out = np.divide(p, _sample_std(y))

    return float(out)

def min_max(y: ArrayLike, min_or_max: str = 'max') -> float:
    """
    The maximum and minimum values of the input data vector.

    Parameters
    ----------
    y : array-like
        Input time series or data vector
    min_or_max : str, optional
        Return either the minimum or maximum of y:

        - 'min': minimum of y
        - 'max': maximum of y

        Default is ``'max'``.

    Returns
    -------
    float
        The calculated min or max value.
    """
    y = np.asarray(y)
    if min_or_max == 'max':
        out = max(y)
    elif min_or_max == 'min':
        out = min(y)
    else:
        raise ValueError(f"Unknown method '{min_or_max}'")
    
    return out

def mean(y: ArrayLike, mean_type: str = 'arithmetic') -> float:
    """
    A given measure of location of a data vector.

    Parameters
    ----------
    y : array-like
        Input time series or data vector
    mean_type : str, optional
        Type of mean to calculate:

        - 'norm' or 'arithmetic': standard arithmetic mean
        - 'median': middle value (50th percentile)
        - 'geom': geometric mean (nth root of product)
        - 'harm': harmonic mean (reciprocal of mean of reciprocals), defined for positive
          data: NaN if any value is negative (the sum of reciprocals then has poles, so the
          result is not a measure of location), and 0, its limit, if any value is zero
        - 'rms': root mean square (quadratic mean)
        - 'iqm': interquartile mean (mean of values between Q1 and Q3)
        - 'midhinge': average of first and third quartiles

        Default is ``'arithmetic'``.

    Returns
    -------
    float
        The calculated mean value.
    """
    y = np.asarray(y)
    N = len(y)

    if mean_type in ['norm', 'arithmetic']:
        out = np.mean(y)
    elif mean_type == 'median': # median
        out = np.median(y)
    elif mean_type == 'geom': # geometric mean
        out = stats.gmean(y)
    elif mean_type == 'harm': # harmonic mean (of non-negative data)
        if np.any(y < 0):
            out = np.nan
        elif np.any(y == 0):
            out = 0.0  # the limit as any value goes to zero
        else:
            out = N / np.sum(1.0 / y)
    elif mean_type == 'rms':
        out = np.sqrt(np.mean(y**2))
    elif mean_type == 'iqm': # interquartile mean
        p = _quantile(y, [0.25, 0.75])
        out = np.mean(y[(y >= p[0]) & (y <= p[1])])
    elif mean_type == 'midhinge':  # average of 1st and third quartiles
        p = _quantile(y, [0.25, 0.75])
        out = np.mean(p)
    else:
        raise ValueError(f"Unknown mean type '{mean_type}'")

    return float(out)

def high_low_mu(y: ArrayLike) -> float:
    """
    The high_low_mu statistic.

    The high_low_mu statistic is the ratio of the mean of the data that is above the
    (global) mean compared to the mean of the data that is below the global mean.

    Parameters
    ----------
    y: array-like
        The input data vector

    Returns
    --------
    float
        The high_low_mu statistic.
    """
    y = np.asarray(y)
    mu = np.mean(y) # mean of data
    mhi = np.mean(y[y > mu]) # mean of data above the mean
    mlo = np.mean(y[y < mu]) # mean of data below the mean
    out = np.divide((mhi-mu), (mu-mlo)) # ratio of the differences

    return out

def fit_mle(y: ArrayLike, fit_what: str = 'gaussian') -> Union[Dict[str, float], float]:
    """
    Maximum likelihood distribution fit to data.

    Fits a specified probability distribution to the data using maximum likelihood 
    estimation (MLE) and returns the fitted parameters.

    Parameters
    ----------
    y : array-like
        Input time series or data vector
    fit_what : {'gaussian', 'uniform', 'geometric'}, optional
        Distribution type to fit:

        - 'gaussian': Normal distribution (returns mean and std)
        - 'uniform': Uniform distribution (returns bounds a and b)
        - 'geometric': Geometric distribution (returns p parameter)

        Default is ``'gaussian'``.

    Returns
    -------
    Union[Dict[str, float], float]
        For 'gaussian':
            dict with keys:
                - 'mean': location parameter
                - 'std': scale parameter
        For 'uniform':
            dict with keys:
                - 'a': lower bound
                - 'b': upper bound
        For 'geometric':
            float: success probability p
    """
    y = np.asarray(y)
    out = {}
    if fit_what == 'gaussian':
        loc, scale = stats.norm.fit(y, method="MLE")
        out['mean'] = loc
        out['std'] = scale
    elif fit_what == 'uniform':
        loc, scale = stats.uniform.fit(y, method="MLE")
        out['a'] = loc
        out['b'] = loc + scale 
    elif fit_what == 'geometric':
        samp_mean = np.mean(y)
        p = 1/(1+samp_mean)
        return p
    else:
        raise ValueError(f"Invalid fit specifier, {fit_what}")

    return out

def cv(x: ArrayLike, k: int = 1) -> float:
    """
    Calculate the coefficient of variation of order k.

    The coefficient of variation (CV) of order :math:`k` is defined as

    .. math::

        \\left( \\frac{\\sigma}{\\mu} \\right)^{k},

    where :math:`\\sigma` is the standard deviation and :math:`\\mu` is the
    mean of the input data. It is negative (for odd :math:`k`) when the mean is
    negative, and undefined when the mean is zero, so NaN is returned when the mean
    is at the level of rounding error relative to the spread
    (:math:`|\\mu| < 10^{-10}\\sigma`, as for a centered or z-scored series).

    Parameters
    ----------
    x : array-like
        Input time series or data vector.

    k : int, optional
        Order of the coefficient of variation. Default is 1.

    Returns
    -------
    float
        The coefficient of variation of order :math:`k`, or NaN if the mean is zero
        up to rounding error.
    """
    if not isinstance(k, int) or k < 0:
        logger.warning('k should probably be a positive integer')
        # carry on with just this warning, though

    # Compute the coefficient of variation (of order k) of the data
    mu = np.mean(x)
    sigma = _sample_std(x)
    if abs(mu) < 1e-10 * sigma:
        # the mean is zero up to rounding error (e.g., a centered or z-scored series), so
        # the ratio is rounding noise of order 1e17
        return np.nan
    return float((sigma / mu) ** k)

def custom_skewness(y: ArrayLike, what_skew: str = 'pearson') -> float:
    """
    Compute custom skewness measures of a time series.

    Calculates the Pearson skewness (using the median or the mode) or the Bowley
    (quartile) skewness coefficient.

    The Pearson skewness (with the median) is defined as

    .. math::

        \\frac{3(\\mu - \\tilde{x})}{\\sigma},

    where :math:`\\mu` is the mean, :math:`\\tilde{x}` is the median,
    and :math:`\\sigma` is the standard deviation. The mode-based version is
    :math:`(\\mu - \\text{mode})/\\sigma`, with the mode estimated by the half-sample
    mode (:func:`pyhctsa.robust.bf_half_sample_mode`), which needs no bins.

    The Bowley skewness is defined as

    .. math::

        \\frac{Q_3 + Q_1 - 2Q_2}{Q_3 - Q_1},

    where :math:`Q_1`, :math:`Q_2`, and :math:`Q_3` are the first,
    second (median), and third quartiles, respectively.

    Parameters
    ----------
    y : array-like
        Input time series.

    what_skew : str, optional
        Skewness measure to compute.

        - ``"pearson"`` (or ``"pearsonMedian"``): Pearson skewness coefficient
          from the median.
        - ``"pearsonMode"``: Pearson skewness coefficient from the half-sample
          mode.
        - ``"bowley"``: Bowley (quartile) skewness coefficient.

        Default is ``"pearson"``.

    Returns
    -------
    float
        The calculated skewness value.

        - Positive values indicate right skew.
        - Negative values indicate left skew.
        - Zero indicates symmetry.

    Notes
    -----
    The mode of a histogram depends on the number and edges of its bins, so the
    half-sample mode is used instead: closed-form, robust, and without a smoothing
    parameter.
    """
    y = np.asarray(y)
    out = 0.0
    if what_skew == 'pearsonMode':
        out = (np.mean(y) - bf_half_sample_mode(y)) / _sample_std(y)
    elif what_skew in ('pearson', 'pearsonMedian'):
        out = (3 * (np.mean(y) - np.median(y)) / _sample_std(y))
    elif what_skew == 'bowley':
        qs = _quantile(y, [0.25, 0.5, 0.75])
        out = (qs[2]+qs[0] - 2 * qs[1]) / (qs[2] - qs[0]) 
    else:
        raise ValueError(f"Unknown skewness type '{what_skew}'.")
    
    return float(out)

def burstiness(y: ArrayLike) -> dict:
    """
    Calculate burstiness statistics of a time series.

    Implements both the original Goh & Barabasi burstiness, :math:`B = (r - 1)/(r + 1)`
    with :math:`r = \\sigma/\\mu` the coefficient of variation, and the Kim & Jo version,
    which corrects it for the finite length of the series.

    Burstiness is a statistic of non-negative data (inter-event times, counts), for which
    :math:`B` lies between -1 (regular) and 1 (bursty), with 0 for a Poisson process.
    Both versions are NaN if any value is negative: :math:`r` is then not a relative
    spread, and :math:`B` is unbounded, with a pole at :math:`\\mu = -\\sigma`.

    ``B`` uses the sample standard deviation (divisor :math:`N - 1`). ``B_Kim`` is
    Eq. (22) of [2]_,

    .. math::

        A_N(r) = \\frac{\\sqrt{N + 1}\\, r - \\sqrt{N - 1}}
                       {(\\sqrt{N + 1} - 2)\\, r + \\sqrt{N - 1}},

    with :math:`r` from the population standard deviation (divisor :math:`N`), as Kim & Jo
    define it. For non-negative data this :math:`r` lies between 0 (all values equal) and
    :math:`\\sqrt{N - 1}` (a single nonzero value), which :math:`A_N` maps to -1 and 1, so
    ``B_Kim`` lies in [-1, 1] and reaches both bounds. (With the sample standard deviation,
    a single nonzero value gives :math:`r = \\sqrt{N}` and ``B_Kim`` above 1, e.g. 1.157 at
    :math:`N = 5`.)

    References
    ----------
    .. [1] Goh & Barabasi (2008). Europhys. Lett. 81, 48002
    .. [2] Kim & Jo (2016). Measuring burstiness for finite event sequences. Phys. Rev. E 94,
           032311. http://arxiv.org/abs/1604.01125
    
    Parameters
    ----------
    y : array-like
        Input time series
    
    Returns
    -------
    dict:

        - 'B': Original burstiness statistic
        - 'B_Kim': Improved burstiness for finite series, in [-1, 1]

        Both are NaN if any value is negative, or if all values are zero.
    """
    y = np.asarray(y)
    me = np.mean(y)
    if np.any(y < 0) or not me > 0:
        # outside the domain of the statistic (non-negative data with a positive mean)
        return {'B': np.nan, 'B_Kim': np.nan}

    # Original Goh and Barabasi burstiness statistic, B, from the coefficient of variation
    # (sample standard deviation); B < 1 for any standard deviation
    r = np.divide(_sample_std(y), me)
    b = np.divide((r - 1), (r + 1))

    # Improved burstiness statistic, corrected for the finite length of the series:
    # Kim and Jo (2016), Eq. (22), A_n(r) for n values. The correction maps r = 0 to -1 and the
    # largest possible r, sqrt(n - 1) (a single nonzero value), to 1. That maximum holds for the
    # population standard deviation (divisor n, their Eq. (13)), with which they define r; with the
    # sample standard deviation r reaches sqrt(n), and A_n then exceeds 1.
    N = len(y)
    r_pop = np.divide(np.std(y, ddof=0), me)
    p1 = np.sqrt(N+1)*r_pop - np.sqrt(N-1)
    p2 = (np.sqrt(N+1)-2)*r_pop + np.sqrt(N-1)

    # (clipped to its range [-1, 1] only to remove round-off, e.g. 1 + 2e-16 for a single
    # nonzero value)
    b_kim = np.clip(np.divide(p1, p2), -1.0, 1.0)

    out = {'B': b, 'B_Kim': b_kim}

    return out

def moments(y: ArrayLike, the_mom: int = 0, do_normalize: bool = True) -> float:
    """
    A moment of the distribution of the input time series.
    Returns the standardized central moment: the ``the_mom``-th central moment
    divided by the (population, divisor N) standard deviation raised to the power
    ``the_mom``, so that ``the_mom = 3`` is the skewness and ``the_mom = 4`` the
    kurtosis (3 for a Gaussian) (or, with
    ``do_normalize=False``, the raw central moment).

    Parameters
    ----------
    y : array-like
        Input time series or data vector.
    the_mom: int, optional
        The moment to calculate. Default is 0.
    do_normalize: bool, optional
        Whether to divide by std(y, ddof=0)**the_mom, giving the scale-invariant
        standardized moment (True, the default), or to return the raw central
        moment (False).

    Returns
    -------
    float
        The calculated moment.
    """
    y = np.asarray(y)

    if not do_normalize:
        return stats.moment(y, the_mom)
    return stats.moment(y, the_mom) / np.std(y, ddof=0) ** the_mom

def _fit_lin_gof(x: np.ndarray, y: np.ndarray) -> tuple:
    """Ordinary least-squares line ``a*x + b``, with R^2 and root-mean-square error (n - 2
    degrees of freedom). Returns (a, b, R^2, RMSE), all NaN for fewer than 3 points or a
    curve that is constant to within 1e-12 of its largest magnitude."""
    n = len(y)
    if n < 3 or not np.ptp(y) > 1e-12 * np.max(np.abs(y)):  # (constant to within rounding)
        return (np.nan,) * 4
    a, b = np.polyfit(x, y, 1)
    gof = goodness_of_fit(y, a * x + b, 2, guard_sst=False)
    return a, b, gof['rsquare'], gof['rmse']


def _exp_fit_outputs(x: np.ndarray, y: np.ndarray) -> tuple:
    """Rate b, R^2 and RMSE of the global exponential fit ``a*exp(b*x) + c`` (:func:`pyhctsa.robust.bf_exp_fit`).

    The amplitude a and offset c are not output: they are poorly determined when the
    curve is close to a straight line, as a and c then become large and opposite in sign.
    """
    f = bf_exp_fit(x, y, True)
    return f['b'], f['r2'], f['rmse']


@dict_output
def outlier_include(y: ArrayLike, threshold_how: str = 'abs', inc: float = 0.01,
                    fixed_thresh: Union[float, None] = None) -> dict:
    """
    How the timing and spacing of extreme values change as the threshold rises.

    Raises a threshold th from 0 to the maximum value of the series, in increments of
    ``inc``, and at each threshold takes the "events": the points at or beyond it (for
    'abs', values with abs(y) >= th; for 'pos', y >= th; for 'neg', y <= -th). The
    threshold is applied to y itself, so the series should be z-scored. At each
    threshold it records:

    1. the mean gap (in samples) between successive events, and its standard error
       (std of the gaps / sqrt of their number),
    2. the percentage of points that are events (the number of gaps over the number of
       candidate points, times 100),
    3. the median and mean time of the events, rescaled so that the start of the series
       is -1, the middle is 0 and the end is 1, and std(times)/sqrt(their number)
       (in samples).

    The sweep stops when events are 2% or fewer of the points. The outputs measure how
    these curves change with th, using exponential [f(x) = a*exp(b*x) + c] and linear
    [f(x) = a*x + b] fits, and simple statistics across thresholds. The exponential fits
    are global least-squares fits (:func:`pyhctsa.robust.bf_exp_fit`), which need no
    starting point; only the rate b and the fit quality are returned. If a fit is
    degenerate (a constant curve, too few points), its outputs are NaN.

    If ``fixed_thresh`` is given, the sweep and fits are skipped, and the statistics in
    (1)-(3) are returned for that one threshold.

    Parameters
    ----------
    y : array-like
        The input time series (ideally z-scored).
    threshold_how : {'abs', 'pos', 'neg'}, optional
        The method for determining outliers:

            - 'abs': values furthest from zero in either direction (default).
            - 'pos': the greatest positive values.
            - 'neg': the greatest negative values.

    inc : float, optional
        The increment to move through (in units of the standard deviation if the
        time series is z-scored). Default is 0.01. Unused when ``fixed_thresh`` is given.
    fixed_thresh : float, optional
        A single threshold (in the units of y, e.g., 2 for two standard deviations of a
        z-scored series). If given, the sweep is skipped.

    Returns
    -------
    dict
        From the sweep (``fixed_thresh`` not given):

        - ``mfexpb``, ``mfexpr2``, ``mfexprmse``: the rate b, R^2 and root-mean-square
          error of the exponential fit to the mean gap vs. th;
        - ``nfexpb``, ``nfexpr2``, ``nfexprmse``: the same for an exponential fit to the
          percentage of points that are events vs. th;
        - ``nfla``, ``nflb``, ``nflr2``, ``nflrmse``: slope a, intercept b, R^2 and
          RMSE of a linear fit to the percentage of points that are events vs. th;
        - ``mdtm``, ``mdtmd``, ``mdtstd``: mean, median and standard deviation of the
          mean gap across thresholds;
        - ``mdrm``, ``mdrmd``, ``mdrstd``: mean, median and standard deviation, across
          thresholds, of the median time of the events (-1 to 1);
        - ``mrm``, ``mrmd``, ``mrstd``: the same for the mean time of the events;
        - ``xcmerr1``, ``xcmerrn1``: cross-correlation between the mean gap and its
          standard error across thresholds, at lags +1 and -1 (the means are not removed);
        - ``stdrfexpb``, ``stdrfexpr2``, ``stdrfexprmse``:
          the rate and fit quality of an exponential fit to
          std(times)/sqrt(their number) vs. th;
        - ``stdrfla``, ``stdrflb``, ``stdrflr2``, ``stdrflrmse``: the same for a linear fit.

        From a single threshold (``fixed_thresh`` given; all NaN except ``propIncluded``
        if events are 2% or fewer of the points): ``meanDt``, ``seDt`` (the mean gap
        between events and its standard error), ``propIncluded`` (the percentage of
        points that are events), ``medianRelTime``, ``meanRelTime`` (the median and mean
        time of the events, -1 to 1) and ``stdRelTime`` (std(times)/sqrt(their number),
        in samples).

        A constant time series returns NaN.
    """
    y = np.asarray(y)

    # Handle constant time series
    if np.all(y[0] == y):
        logger.warning("The time series is a constant!")
        return np.nan

    N = len(y)
    if threshold_how not in ('abs', 'pos', 'neg'):
        raise ValueError(f"Invalid thresholdHow: '{threshold_how}'. Must be 'abs', 'pos', or 'neg'.")

    def _events(idx, th):
        """Indices (of those in idx) of events at threshold th."""
        if threshold_how == 'abs':
            return idx[np.abs(y[idx]) >= th]
        if threshold_how == 'pos':
            return idx[y[idx] >= th]
        return idx[y[idx] <= -th]

    total_points = {'abs': N, 'pos': np.sum(y >= 0), 'neg': np.sum(y <= 0)}[threshold_how]
    trim_threshold = 2  # percent

    # ----------------------------
    # Single threshold: skip the sweep and curve fits
    # ----------------------------
    if fixed_thresh is not None:
        r = _events(np.arange(N), fixed_thresh)
        time_diffs = np.diff(r)
        mean_dt = np.mean(time_diffs) if len(time_diffs) > 0 else np.nan
        prop_included = len(time_diffs) / total_points * 100
        # Same "too few events to say anything meaningful" bar as the sweep
        if np.isnan(mean_dt) or prop_included <= trim_threshold:
            return {'meanDt': np.nan, 'seDt': np.nan, 'propIncluded': prop_included,
                    'medianRelTime': np.nan, 'meanRelTime': np.nan, 'stdRelTime': np.nan}
        return {
            'meanDt': mean_dt,
            'seDt': _sample_std(time_diffs) / np.sqrt(len(time_diffs)),
            'propIncluded': prop_included,
            'medianRelTime': 2 * np.median(r) / (N - 1) - 1,  # 0-based sample index mapped to [-1, 1]
            'meanRelTime': 2 * np.mean(r) / (N - 1) - 1,
            'stdRelTime': _sample_std(r) / np.sqrt(len(r)),
        }

    # Initialize thresholds based on method
    if threshold_how == 'abs':
        thresholds = np.arange(0, max(abs(y)), inc)
    elif threshold_how == 'pos':
        thresholds = np.arange(0, max(y), inc)
    else:
        thresholds = np.arange(0, max(-y), inc)

    if len(thresholds) == 0:
        logger.warning("Error setting increments through the time-series values")
        return np.nan

    # Calculate statistics of over-threshold events, looping over thresholds. Stop as
    # soon as too few events remain to be useful: raising the threshold can only shrink
    # the set of events, so the criteria keep failing for all higher thresholds. This
    # also lets each threshold search only the previous one's events (in time order).
    # Columns: [mean_diff, std_err, percentage, median_pos, mean_pos, std_pos]
    rows = []
    r = np.arange(N)
    for threshold in thresholds:
        r = _events(r, threshold)
        # Intervals between consecutive over-threshold events
        time_diffs = np.diff(r)
        if len(time_diffs) == 0:
            break
        prop_included = len(time_diffs) / total_points * 100  # percentage of events
        if prop_included <= trim_threshold:
            break
        rows.append([
            np.mean(time_diffs),  # mean time between events
            _sample_std(time_diffs) / np.sqrt(len(time_diffs)),  # standard error
            prop_included,
            2 * np.median(r) / (N - 1) - 1,  # median position (-1 to 1)
            2 * np.mean(r) / (N - 1) - 1,  # mean position (-1 to 1)
            _sample_std(r) / np.sqrt(len(r)),  # position std error
        ])
    statistics = np.array(rows).reshape(-1, 6)
    thresholds = thresholds[:len(statistics)]

    results = {}

    # Fit an exponential to the mean inter-event interval as a function of the threshold
    mfexp = _exp_fit_outputs(thresholds, statistics[:, 0])
    results.update(dict(zip(['mfexpb', 'mfexpr2', 'mfexprmse'], mfexp)))

    # Fit an exponential, then a linear trend, to the percentage of points included
    nfexp = _exp_fit_outputs(thresholds, statistics[:, 2])
    results.update(dict(zip(['nfexpb', 'nfexpr2', 'nfexprmse'], nfexp)))
    nfl = _fit_lin_gof(thresholds, statistics[:, 2])
    results.update(dict(zip(['nfla', 'nflb', 'nflr2', 'nflrmse'], nfl)))

    # Basic statistics on mean times
    results.update({
        'mdtm': np.mean(statistics[:, 0]),
        'mdtmd': np.median(statistics[:, 0]),
        'mdtstd': _sample_std(statistics[:, 0])
    })

    # Statistics on median position deviations
    results.update({
        'mdrm': np.mean(statistics[:, 3]),
        'mdrmd': np.median(statistics[:, 3]),
        'mdrstd': _sample_std(statistics[:, 3])
    })

    # Statistics on mean position deviations
    results.update({
        'mrm': np.mean(statistics[:, 4]),
        'mrmd': np.median(statistics[:, 4]),
        'mrstd': _sample_std(statistics[:, 4])
    })

    # Cross-correlation between mean and error
    if statistics.shape[0] >= 2:
        _, cross_corr = x_corr(statistics[:, 0], statistics[:, 1], max_lags=1)
    else:  # a single threshold: no lag-1 cross-correlation (x_corr would raise)
        cross_corr = [np.nan, np.nan]
    results.update({
        'xcmerr1': cross_corr[-1],
        'xcmerrn1': cross_corr[0]
    })

    # Fit an exponential, then a linear trend, to the std of event times
    stdrfexp = _exp_fit_outputs(thresholds, statistics[:, 5])
    results.update(dict(zip(['stdrfexpb', 'stdrfexpr2', 'stdrfexprmse'], stdrfexp)))
    stdrfl = _fit_lin_gof(thresholds, statistics[:, 5])
    results.update(dict(zip(['stdrfla', 'stdrflb', 'stdrflr2', 'stdrflrmse'], stdrfl)))

    return results

def outlier_test(y: ArrayLike, p: float = 2,
                 just_me: Union[str, None] = None) -> Union[dict, float]:
    """
    How distributional statistics depend on distributional outliers.

    Removes the p% of highest and lowest values in the time series (i.e., 2*p% removed in total;
    values strictly between the p-th and (100-p)-th percentiles are kept) and returns the mean
    of the remaining values and their standard deviation divided by the standard deviation of
    the full series.

    Parameters
    ----------
    y : array-like
        The input data vector.
    p : float
        The percentage of values to remove beyond upper and lower percentiles. Default is 2.
    just_me : {'mean', 'std'}, optional
        If specified, just returns a number:

        - 'mean': returns the mean of the middle portion of the data
        - 'std': returns the std of the middle portion of the data, divided by the std of the
          full series

        If None (default), returns a dictionary.

    Returns
    -------
    float or dict
        If just_me is specified, returns the mean of the middle portion of the data, or its std
        divided by the std of the full series. Otherwise, returns a dictionary with both
        (keys ``mean`` and ``std``).
    """

    # mean of the middle (100-2*p)% of the data
    y = np.array(y)
    lower_bound, upper_bound = _quantile(y, [p / 100, (100 - p) / 100])
    
    middle_portion = y[(y > lower_bound) & (y < upper_bound)]
    
    # Mean of the middle (100-2*p)% of the data
    mean_middle = np.mean(middle_portion)
    
    # Std of the middle (100-2*p)% of the data
    std_middle = _sample_std(middle_portion) / _sample_std(y)  # [although std(y) should be 1]

    out = {'mean': mean_middle, 'std': std_middle}

    if just_me == 'mean':
        return out['mean']
    elif just_me == 'std':
        return out['std']     
    
    return out

def trimmed_mean(x: ArrayLike, p_exclude: float = 0.0) -> float:
    """
    Mean of the trimmed time series.

    Returns the mean of the time series after removing a specified total percentage of 
    values, half from the highest and half from the lowest. The number removed from each end
    is N*p_exclude/200, rounded to the nearest integer (halves round down), so small
    percentages can remove nothing (e.g., 1% removes no values for N <= 100).

    Parameters
    ----------
    x : array-like
        The input time series or data vector
    p_exclude : float, optional
        The total percentage of values to exclude from the mean calculation, half from the
        highest and half from the lowest values (e.g., 10 excludes the highest 5% and the
        lowest 5%). Default is 0.0, which gives the standard mean.

    Returns
    -------
    float
        The mean of the trimmed time series.
    """
    if not 0 <= p_exclude < 100:
        raise ValueError("The 'percent' argument must be between 0 and 100.")

    x = np.asarray(x)
    # handle the edge case of an empty array
    if x.size == 0:
        return np.nan

    # sort the array; np.sort conveniently places NaNs at the end
    x_sorted = np.sort(x)

    # count non-NaN values for an accurate trimming calculation
    non_nan_count = np.count_nonzero(~np.isnan(x_sorted))
    if non_nan_count == 0:
        return np.nan

    # calculate the number of elements to trim from each end (k)
    k = non_nan_count * (p_exclude / 100.0) / 2.0

    lowercut = int(np.ceil(k - 0.5))

    # If all data would be trimmed, return NaN
    if (2 * lowercut) >= non_nan_count:
        return np.nan

    # slice the sorted, non-NaN part of the array
    trimmed_x = x_sorted[lowercut : non_nan_count - lowercut]

    out = np.mean(trimmed_x)

    return float(out)

def _explicit_histogram(y: np.ndarray, num_bins: int) -> tuple:
    """Counts in ``num_bins`` equal-width bins spanning ``y``, with explicit edges (``bf_hist_edges``).

    An empty ``y`` (nothing on this side of the mean) has no histogram: zero counts and NaN edges.
    """
    num_bins = int(num_bins)
    if len(y) == 0:
        return np.zeros(num_bins), np.full(num_bins + 1, np.nan)
    edges = bf_hist_edges(y, num_bins)
    counts, _ = np.histogram(y, bins=edges)
    return counts, edges


def histogram_asymmetry(y: ArrayLike, num_bins: int = 10, do_simple: bool = True) -> dict:
    """
    Calculate measures of histogram asymmetry for a time series.

    Computes various measures of asymmetry by analyzing the positive and negative 
    values in the histogram distribution separately.

    Parameters
    ----------
    y : array-like
        Input time series
    num_bins : int, optional
        Number of bins to use in histogram calculation. Default is 10.
    do_simple : bool, optional
        If True, uses linearly spaced bins; a series with no positive values or no
        negative values then raises a ValueError. If False, uses equal-width bins spanning
        the values on each side, with explicit edges (:func:`pyhctsa.robust.bf_hist_edges`).
        Default is `True`.

    Returns
    -------
    dict
        Dictionary containing asymmetry measures (with ``do_simple=False``, NaN modes for a
        side with no values).
    """
    y = np.asarray(y)
    # compute the histogram seperately from positive and negative values in the data
    y_pos = y[y > 0]  # filter out the positive vals
    y_neg = y[y < 0]  # filter out the negative vals

    if do_simple:
        counts_pos, bin_edges_pos = simple_binner(y_pos, num_bins)
        counts_neg, bin_edges_neg = simple_binner(y_neg, num_bins)
    else:
        counts_pos, bin_edges_pos = _explicit_histogram(y_pos, num_bins)
        counts_neg, bin_edges_neg = _explicit_histogram(y_neg, num_bins)
    # normalise by the total counts
    n_non_zero = np.sum(y != 0)
    p_pos = np.divide(counts_pos, n_non_zero)
    p_neg = np.divide(counts_neg, n_non_zero)

    # compute bin centers from bin edges
    bin_centers_pos = np.mean([bin_edges_pos[:-1], bin_edges_pos[1:]], axis=0)
    bin_centers_neg = np.mean([bin_edges_neg[:-1], bin_edges_neg[1:]], axis=0)

    # Histogram counts and overall density differences
    out = {}
    out['densityDiff'] = (np.sum(y > 0) - np.sum(y < 0)) / n_non_zero  # measure of asymmetry about the mean
    out['modeProbPos'] = np.max(p_pos)
    out['modeProbNeg'] = np.max(p_neg)
    out['modeDiff'] = out['modeProbPos'] - out['modeProbNeg']

    # Mean position of maximums (if multiple)
    out['posMode'] = np.mean(bin_centers_pos[p_pos == out['modeProbPos']])
    out['negMode'] = np.mean(bin_centers_neg[p_neg == out['modeProbNeg']])
    out['modeAsymmetry'] = out['posMode'] + out['negMode']

    return out

def histogram_mode(y: ArrayLike, num_bins: Union[int, str] = 10, do_simple: bool = True) -> float:
    """
    Measures the mode of the data vector using histograms with a given number
    of bins.

    The mode is the center of the fullest bin of an equal-width histogram (the mean of
    the centers if several bins are equally full). The bin edges are given explicitly
    (:func:`pyhctsa.robust.bf_hist_edges`), so that the result does not depend on how a
    histogram routine rounds its bin limits and width.

    Parameters
    -----------
    y : array-like
        The input time series.
    num_bins : int or str, optional
        The number of bins to use in the histogram, or the name of a rule for the
        number of bins (``'auto'``, ``'fd'``, ``'sqrt'`` or ``'sturges'``; see
        :func:`pyhctsa.robust.bf_hist_edges`). Default is 10.
    do_simple : bool, optional
        Deprecated and ignored: the bins are always equal-width between the minimum and
        maximum with explicit edges. ``False`` raises a ``DeprecationWarning``.

    Returns
    --------
    float
        The mode of the data vector using histograms with num_bins bins. 
    """
    y = np.asarray(y, dtype=float)
    if not do_simple and not isinstance(num_bins, str):
        warnings.warn("do_simple=False is deprecated and ignored: histogram_mode always uses "
                      "equal-width bins between the minimum and maximum (do_simple=True).",
                      DeprecationWarning, stacklevel=2)
    bin_edges = bf_hist_edges(y, num_bins)
    N, _ = np.histogram(y, bins=bin_edges)
    # compute bin centers from bin edges
    bin_centres = np.mean([bin_edges[:-1], bin_edges[1:]], axis=0)

    # mean position of maximums (if multiple)
    out = np.mean(bin_centres[N == np.max(N)])

    return float(out)

def remove_points(y: ArrayLike, remove_how: str = 'absfar', p: float = 0.1,
                  remove_or_saturate: str = 'remove', random_seed: Union[int, str, None] = None) -> dict:
    """
    How time-series properties change as points are removed.

    Removes a proportion, p, of points from the time series according to a specified rule,
    and computes a set of statistics before and after the change.

    Parameters
    ----------
    y : array-like
        The input time series.
    remove_how : {'absclose', 'absfar' (default), 'min', 'max', 'random'}, optional
        How to remove points from the time series:

        - 'absclose': those that are the closest to the mean,
        - 'absfar': those that are the furthest from the mean (default),
        - 'min': the lowest values,
        - 'max': the highest values,
        - 'random': at random.

        Default is ``'absfar'``.

    p : float, optional
        The proportion of points to remove. Default is 0.1.
    remove_or_saturate : {'remove', 'saturate'}, optional
        Whether to remove points ('remove') or saturate their values ('saturate').
        Default is ``'remove'``.
    random_seed : int, optional
        Seed of the random ordering used when ``remove_how='random'`` (see
        :func:`pyhctsa.robust.bf_random_seed`; ``None`` is seed 0). The ordering comes from the portable
        generator :func:`pyhctsa.robust.bf_random`, so it depends on the seed alone.

    Returns
    -------
    dict
        Order-free statistics of the changed series: ``mean``, ``median``, ``std``,
        ``skewnessdiff`` (the difference skew(y_transform) - skew(y)) and ``kurtosisrat``
        (the ratio kurtosis(y_transform) / kurtosis(y)). The autocorrelation statistics of the
        same change are in :func:`pyhctsa.operations.correlation.remove_points`.
    """
    y = np.asarray(y, dtype=float).ravel()
    y_transform = bf_remove_points(y, remove_how, p, remove_or_saturate, random_seed)

    out = {}
    out['mean'] = np.mean(y_transform)
    out['median'] = np.median(y_transform)
    out['std'] = _sample_std(y_transform)
    # difference rather than ratio: a ratio blows up (and changes sign) when skew(y) is near 0
    out['skewnessdiff'] = stats.skew(y_transform) - stats.skew(y)
    # Pearson kurtosis (not the excess kurtosis, which can be zero or negative and makes the ratio unstable)
    out['kurtosisrat'] = stats.kurtosis(y_transform, fisher=False) / stats.kurtosis(y, fisher=False)
    return out


def _hill_estimate(s: np.ndarray, k: int) -> float:
    """Hill estimator from the k largest of the descending-sorted positive values ``s``."""
    if len(s) <= k or s[k] <= 0 or s[k - 1] == s[k]:
        return np.nan  # too few values, or a tie at the threshold
    return float(np.mean(np.log(s[:k])) - np.log(s[k]))


def _moment_estimate(s: np.ndarray, k: int) -> float:
    """Dekkers-Einmahl-de Haan moment estimator of the tail index (as ``_hill_estimate``)."""
    if len(s) <= k or s[k] <= 0 or s[k - 1] == s[k]:
        return np.nan
    log_excess = np.log(s[:k]) - np.log(s[k])
    m1 = np.mean(log_excess)
    m2 = np.mean(log_excess ** 2)
    if m2 <= 0:
        return np.nan
    with np.errstate(all='ignore'):
        xi = m1 + 1 - 0.5 / (1 - m1 ** 2 / m2)
    return float(xi) if np.isfinite(xi) else np.nan


def _gpd_shape(exceed: np.ndarray) -> float:
    """Shape parameter of a generalized Pareto distribution (threshold 0), by probability-weighted moments.

    Hosking and Wallis (1987): with ``a0`` the mean of the exceedances and ``a1`` the
    mean of ``(1 - p_i) z_i`` for the ascending exceedances ``z_i`` with plotting
    positions ``p_i = (i - 0.35)/n``, the shape is ``2 - a0/(a0 - 2 a1)``.
    """
    if np.any(exceed <= 0):
        return np.nan  # ties between the tail values and the threshold
    n = len(exceed)
    z = np.sort(exceed)
    a0 = np.mean(z)
    a1 = np.mean((1 - (np.arange(1, n + 1) - 0.35) / n) * z)
    with np.errstate(all='ignore'):
        xi = 2 - a0 / (a0 - 2 * a1)
    return float(xi) if np.isfinite(xi) else np.nan


def tail_index(y: ArrayLike, tail_frac: float = 0.05) -> dict:
    """
    Tail index of the distribution of values: how heavy its tails are.

    The tail index is estimated in several ways from the ``k = round(tail_frac * N)``
    most extreme values in each tail (taken relative to the median of the data):
    Hill's estimator, a moment estimator, and the shape parameter of a generalized
    Pareto distribution fitted to the exceedances over the (k+1)-th most extreme value
    (by probability-weighted moments, Hosking and Wallis 1987, which has a closed form).
    A larger index means a heavier tail (a power-law tail of exponent alpha has index
    1/alpha; a Gaussian has an index of about zero). NaN is returned for every
    output if there are fewer than 10 tail values or if k is at least N/2.

    Parameters
    ----------
    y : array-like
        The input time series.
    tail_frac : float, optional
        The fraction of the data in each tail used to estimate the index
        (default 0.05).

    Returns
    -------
    dict
        hillUpper, hillLower: Hill estimator for the upper and lower tail (distances
        above and below the median); hillAsym: their difference; momentAbs: the moment
        estimator for the distances from the median; gpdUpper, gpdLower: the generalized
        Pareto shape parameter for the upper and lower exceedances; gpdAsym: their
        difference.
    """
    names = ['hillUpper', 'hillLower', 'hillAsym', 'momentAbs', 'gpdUpper', 'gpdLower', 'gpdAsym']
    out = dict.fromkeys(names, np.nan)

    y = np.asarray(y, dtype=float).ravel()
    y = y[np.isfinite(y)]
    n = len(y)
    k = int(_round_half_away(tail_frac * n))  # number of values in each tail
    if k < 10 or k >= n // 2:
        return out  # too few tail values to estimate a tail index

    dev = y - np.median(y)
    tail_up = np.sort(dev[dev > 0])[::-1]  # distances above the median
    tail_lo = np.sort(-dev[dev < 0])[::-1]  # distances below the median
    tail_abs = np.sort(np.abs(dev))[::-1]  # distances from the median

    out['hillUpper'] = _hill_estimate(tail_up, k)
    out['hillLower'] = _hill_estimate(tail_lo, k)
    out['hillAsym'] = out['hillUpper'] - out['hillLower']
    out['momentAbs'] = _moment_estimate(tail_abs, k)

    ys = np.sort(y)[::-1]
    out['gpdUpper'] = _gpd_shape(ys[:k] - ys[k])  # upper exceedances
    ys = np.sort(y)
    out['gpdLower'] = _gpd_shape(ys[k] - ys[:k])  # lower exceedances
    out['gpdAsym'] = out['gpdUpper'] - out['gpdLower']
    return out


@njit(cache=True)
def _convex_minorant(u: np.ndarray, c: np.ndarray, a: int, b: int, sign: int, hull: np.ndarray) -> int:
    """Greatest convex minorant (``sign=1``) or least concave majorant (``sign=-1``) of the points
    ``(u[i], c[i])``, ``a <= i <= b``. Writes the indices of its vertices to ``hull`` and returns their number."""
    k = 0
    for i in range(a, b + 1):
        while k >= 2:  # drop the last vertex if it is on or beyond the line from the one before it to point i
            p, q = hull[k - 2], hull[k - 1]
            if sign * ((c[q] - c[p]) * (u[i] - u[p]) - (c[i] - c[p]) * (u[q] - u[p])) < 0:
                break
            k -= 1
        hull[k] = i
        k += 1
    return k


@njit(cache=True)
def _interp_hull(u: np.ndarray, c: np.ndarray, hull: np.ndarray, k: int, out: np.ndarray) -> None:
    """Evaluate the piecewise linear function through the ``k`` vertices ``hull`` at the points between them."""
    for j in range(k - 1):
        p, q = hull[j], hull[j + 1]
        for i in range(p, q):
            out[i] = c[p] + (c[q] - c[p]) * ((u[i] - u[p]) / (u[q] - u[p]))
    out[hull[k - 1]] = c[hull[k - 1]]


@njit(cache=True)
def _dip_counts(u: np.ndarray, below: np.ndarray, upto: np.ndarray) -> float:
    """``2 N`` times the dip, from the sorted distinct values ``u`` and the numbers of data points
    below (``below``) and at or below (``upto``) each of them."""
    n = len(u)
    gcm = np.empty(n)
    lcm = np.empty(n)
    g_hull = np.empty(n, dtype=np.int64)
    l_hull = np.empty(n, dtype=np.int64)
    a, b = 0, n - 1  # the current modal interval
    dip = 0.0
    while a < b:
        ng = _convex_minorant(u, below, a, b, 1, g_hull)
        nl = _convex_minorant(u, upto, a, b, -1, l_hull)
        _interp_hull(u, below, g_hull, ng, gcm)
        _interp_hull(u, upto, l_hull, nl, lcm)

        # the largest gap between the two curves, at a vertex of either, and the modal interval it gives:
        # from that vertex to the nearest vertex of the other curve (above it for a vertex of the minorant,
        # below it for a vertex of the majorant)
        gap = -1.0
        a_new, b_new = a, b
        j = 0
        for i in range(ng):
            v = g_hull[i]
            while l_hull[j] < v:
                j += 1
            if lcm[v] - gcm[v] > gap:
                gap = lcm[v] - gcm[v]
                a_new, b_new = v, l_hull[j]
        j = 0
        for i in range(nl):
            v = l_hull[i]
            while j + 1 < ng and g_hull[j + 1] <= v:
                j += 1
            if lcm[v] - gcm[v] > gap:
                gap = lcm[v] - gcm[v]
                a_new, b_new = g_hull[j], v
        if gap <= dip:
            break

        # the distance from the empirical distribution to the convex part on the left of the new modal
        # interval, and to the concave part on its right. the ends of the interval are left out: they are
        # covered by the next pass, or are the mode itself, where a unimodal distribution may have an atom
        for i in range(a, a_new):
            dip = max(dip, upto[i] - gcm[i])
        for i in range(b_new + 1, b + 1):
            dip = max(dip, lcm[i] - below[i])
        a, b = a_new, b_new
    return dip


def dip_statistic(y: ArrayLike, do_normalize: bool = True) -> float:
    """
    Hartigan's dip statistic: how far the distribution of values is from having a single mode.

    The dip of [1]_ is the smallest possible value of the largest difference between the empirical
    cumulative distribution function of the data, :math:`F_N`, and any unimodal distribution function,
    :math:`G`,

    .. math:: D = \\min_G \\max_x |F_N(x) - G(x)|,

    where a unimodal distribution function is convex up to a mode and concave after it (and may jump at the
    mode). It needs no bandwidth, number of bins, or model of the modes. By default the dip is multiplied by
    :math:`\\sqrt{N}`. For data with a single mode the dip shrinks as :math:`N` grows, in proportion to
    :math:`1/\\sqrt{N}` for a uniform distribution (the reference of the test in [1]_) and somewhat faster
    for one with a pronounced peak, so the raw dip mostly reflects the length of the series unless the modes
    are well separated. :math:`\\sqrt{N} D` is about 0.4 for uniform data of any length.

    The minimum is found as described in [1]_, from the greatest convex minorant and the least concave
    majorant of :math:`F_N` on an interval that contains the mode. The interval starts as the full range and
    is narrowed around the point at which the two curves are furthest apart, until they are no further
    apart than :math:`F_N` is from the convex curve on the left of the interval and from the concave curve on
    its right. The dip is half of that distance.

    The dip depends only on the order-free distribution of values, and is unchanged by shifting, rescaling
    or reflecting them.

    References
    ----------
    .. [1] J. A. Hartigan and P. M. Hartigan, "The Dip Test of Unimodality", The Annals of Statistics
        13(1), 70-84 (1985). DOI: 10.1214/aos/1176346577

    Parameters
    ----------
    y : array-like
        The input time series.
    do_normalize : bool, optional
        Whether to multiply the dip by :math:`\\sqrt{N}` (True, the default) or return the dip itself
        (False), which lies between :math:`1/(2N)` and 1/4 for distinct values.

    Returns
    -------
    float
        The dip statistic: larger the further the values are from having a single mode. It is 0 for a
        constant series (a single point is unimodal), and NaN if there are no values or any is not finite.

    Notes
    -----
    Repeated values are treated as the definition requires: a unimodal distribution can have an atom only at
    its mode, so data recorded on a coarse grid have a raised dip (at least half the proportion of the data at
    the second most common value) even if the quantity measured has a single mode. For two or more modes the
    normalized dip grows as :math:`\\sqrt{N}`. The dip does not count modes, is small for a mode with little
    weight, and does not use the time order: a level shift and rapid switching between the same two levels
    give the same value. A slowly varying series also tends to have a raised dip, because it visits few
    independent values.
    """
    y = np.sort(np.asarray(y, dtype=float).ravel())
    n = len(y)
    if n == 0 or not np.isfinite(y).all():
        return np.nan
    first = np.flatnonzero(np.concatenate(([True], y[1:] > y[:-1])))  # the first of each set of equal values
    counts = np.append(first, n).astype(float)
    dip = _dip_counts(y[first], counts[:-1], counts[1:]) / (2 * n)
    return float(dip * np.sqrt(n)) if do_normalize else float(dip)


def _fmt_threshold(prefix: str, thr: float) -> str:
    """Output name for a threshold: the prefix and the threshold to two decimals, without the dot."""
    return f"{prefix}_{thr:.2f}".replace('.', '')


@dict_output
def fit_kernel_smooth(x: ArrayLike, area: Union[None, float, list] = None,
                      numcross: Union[None, float, list] = None,
                      arclength: Union[None, float, list] = None) -> dict:
    """
    Statistics of a kernel-smoothed distribution of the data.

    The data are smoothed with a Gaussian kernel with Silverman's normal-reference bandwidth
    using a robust (median absolute deviation) scale estimate
    (:func:`pyhctsa.robust.bf_ks_density`: 100 points from three bandwidths below the
    minimum to three above the maximum) and the smoothed density, f, is summarized by its number of peaks,
    maximum, entropy, and asymmetry about the mean, plus optional threshold-based
    statistics.

    Parameters
    ----------
    x : array-like
        The input data vector.
    area : float or list of float, optional
        Thresholds for which to compute the integral of f over the region where
        f is below the threshold.
    numcross : float or list of float, optional
        Thresholds for which to count the crossings of f through the threshold.
    arclength : float or list of float, optional
        Half-widths of a window around the mean; the arc length (total absolute change
        in f) within the window is computed.

    Returns
    -------
    dict
        npeaks: the number of 'large enough' maxima of f (those with second difference
        below -0.0002); max: the maximum of f; entropy: the entropy of f; asym: the
        area of f above the mean divided by that below it (NaN if there is essentially
        none below); plsym: the ratio of the total variation of f below the mean to that
        above it (NaN if there is none above); and, for each threshold t,
        ``numcross_t``, ``area_t``, ``arclength_t`` (t formatted to two decimals with the
        dot removed, e.g. ``numcross_005`` for 0.05). NaN (not a dict) for a constant
        series, which has no scale to smooth over.
    """
    x = np.asarray(x, dtype=float).ravel()
    for name, v in (('area', area), ('numcross', numcross), ('arclength', arclength)):
        if v is not None and np.any(np.asarray(v) <= 0):
            raise ValueError(f"'{name}' thresholds must be positive.")
    area, numcross, arclength = (None if v is None else np.atleast_1d(np.asarray(v, dtype=float))
                                 for v in (area, numcross, arclength))

    m = np.mean(x)
    f, xi, _ = bf_ks_density(x)
    if np.any(np.isnan(f)):  # constant data: no scale to smooth over
        return np.nan
    dx = xi[1] - xi[0]
    out = {}

    df = np.diff(f)
    ddf = np.diff(df)
    sdsp = ddf[sign_change(df, 1)]
    out['npeaks'] = int(np.sum(sdsp < -0.0002))  # 'large enough' maxima
    out['max'] = float(np.max(f))  # maximum of the distribution
    fp = f[f > 0]
    out['entropy'] = float(-np.sum(fp * np.log(fp) * dx))
    mass_above = np.sum(f[xi > m] * dx)
    mass_below = np.sum(f[xi < m] * dx)
    # (essentially) no mass below the mean: the ratio is not meaningful
    out['asym'] = np.nan if mass_below < 1e-10 else float(mass_above / mass_below)
    var_below = np.sum(np.abs(np.diff(f[xi < m])) * dx)
    var_above = np.sum(np.abs(np.diff(f[xi > m])) * dx)
    out['plsym'] = np.nan if var_above < 1e-10 else float(var_below / var_above)  # no variation above the mean

    if numcross is not None:  # crossing statistics
        for thr in numcross:
            out[_fmt_threshold('numcross', thr)] = int(np.sum(sign_change(f - thr)))
    if area is not None:  # area statistics
        for thr in area:
            out[_fmt_threshold('area', thr)] = float(np.sum(f[f < thr] * dx))
    if arclength is not None:  # arc length statistics
        for thr in arclength:
            fd = np.abs(np.diff(f[(xi > m - thr) & (xi < m + thr)]))
            out[_fmt_threshold('arclength', thr)] = float(np.sum(fd * dx))
    return out


_SIMPLE_FIT_MODELS = {'gauss1': ('gauss', 3), 'gauss2': ('gauss2', 6), 'exp1': ('exp', 2), 'power1': ('power', 2)}


@dict_output
def simple_fit(x: ArrayLike, dmodel: str, num_bins: Union[int, str] = 'sqrt') -> Union[dict, float]:
    """
    Fits a simple curve to the distribution of the values.

    Fits a simple parametric curve to an estimate of the distribution of values in the
    time series, ignoring their temporal ordering. The distribution is estimated either
    as a histogram, with a specified number of bins, or as a kernel-smoothed density.
    The outputs measure the goodness of fit, and test the residuals (in order of
    increasing value) for remaining structure. The curve is fitted by least squares to
    the density in a deterministic way, with no random starts and no optimizer defaults
    (:func:`pyhctsa.robust.bf_fit_density_curve`).

    Parameters
    ----------
    x : array-like
        The input data vector.
    dmodel : {'gauss1', 'gauss2', 'exp1', 'power1'}
        The curve to fit: a Gaussian, the sum of two Gaussians, an exponential
        ``a*exp(b*x)``, or a power law ``a * x ** b`` (cannot be fit if any bin center is
        not positive; NaN is returned). NaN is also returned if there are no more bins
        than parameters of the model. (The time-series models, the sinusoids and
        Fourier series, are fitted by ``sinusoid_fit`` in the spectral module; the
        names 'sin1', 'sin2', 'sin3' are passed on to it.)
    num_bins : int or str, optional
        How to estimate the distribution: the name of a rule for the number of histogram bins
        (default ``'sqrt'``), the number of histogram bins, or 0 for a kernel-smoothed density.

    Returns
    -------
    dict
        r2: R-squared of the fit; adjr2: R-squared adjusted for the number of
        coefficients; rmse: root-mean-square error of the fit, in units of probability
        density of the standardized series (multiplied by the standard deviation of the
        data); resAC1, resAC2: autocorrelations of the residuals, in order of increasing
        value, at lags 1 and 2; resrunsz: the signed z-statistic of a runs test on the
        residuals (:func:`pyhctsa.robust.bf_runs_z`; negative when the residuals have
        fewer runs about their median than expected for a random order); resAC1, resAC2
        and resrunsz are NaN if the residuals have no variation beyond floating-point
        round-off, as for an exact fit (:func:`pyhctsa.robust.bf_residual_stats`). NaN (not a
        dict) if the model cannot be fitted, or for a constant series with ``num_bins = 0``.

    Notes
    -----
    The histogram has equal-width bins spanning the data with explicit edges
    (:func:`pyhctsa.robust.bf_hist_edges`; a number of bins or a rule: ``'auto'``, ``'fd'``,
    ``'sqrt'``, ``'sturges'``), and the kernel-smoothed density is
    :func:`pyhctsa.robust.bf_ks_density`, so neither depends on the rounding of a histogram or
    kernel-density routine's defaults.
    """
    x = np.asarray(x, dtype=float).ravel()
    if dmodel in ('sin1', 'sin2', 'sin3', 'fourier1', 'fourier2', 'fourier3'):
        from .spectral import sinusoid_fit
        return sinusoid_fit(x, dmodel)
    if dmodel not in _SIMPLE_FIT_MODELS:
        raise ValueError(f"Invalid distribution model '{dmodel}' specified")

    if isinstance(num_bins, str) or num_bins != 0:
        # histogram with an explicit number of equal-width bins (a number, or a rule)
        edges = bf_hist_edges(x, num_bins)
        counts, _ = np.histogram(x, bins=edges)
        dnx = (edges[:-1] + edges[1:]) / 2
        dny = counts / (np.sum(counts) * np.mean(np.diff(edges)))  # counts -> probability density
    else:  # kernel-smoothed density instead of a histogram
        dny, dnx, _ = bf_ks_density(x)
        if np.any(np.isnan(dny)):  # constant series: no distribution to fit
            return np.nan

    if dmodel == 'power1' and np.any(dnx <= 0):
        logger.warning(f"The model '{dmodel}' can not be applied to non-positive data")
        return np.nan

    curve, num_params = _SIMPLE_FIT_MODELS[dmodel]
    dfe = len(dny) - num_params  # degrees of freedom of the error
    if dfe < 1:  # no more bins than parameters: the fit is not meaningful
        return np.nan

    # Fit the model by least squares for the density
    dny_fit = bf_fit_density_curve(dnx, dny, curve)

    # Residuals (in order of increasing value) and goodness of fit as in the Curve Fitting
    # Toolbox: R^2, R^2 adjusted for the number of fitted parameters, and the root-mean-square
    # error from the residual sum of squares divided by the degrees of freedom of the error
    res = dny - dny_fit
    gof = goodness_of_fit(dny, dny_fit, num_params, guard_sst=False, adj_from_rsquare=True)

    # Remaining structure in the residuals, in order of increasing value:
    res_ac1, res_ac2, res_runsz = bf_residual_stats(res, dny)
    return {
        'r2': gof['rsquare'],
        'adjr2': gof['adjrsquare'],
        'rmse': float(gof['rmse'] * _sample_std(x)),
        'resAC1': float(res_ac1),
        'resAC2': float(res_ac2),
        'resrunsz': float(res_runsz),
    }
