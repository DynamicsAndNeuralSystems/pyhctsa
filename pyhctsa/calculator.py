import copy
import difflib
import hashlib
import importlib
import inspect
import math
import os
import re
import time
from functools import partial, wraps
from itertools import product
from pathlib import Path
from typing import Union, Any, Callable
import logging
import warnings

logger = logging.getLogger('pyhctsa')

import numpy as np
import pandas as pd
import yaml
from numpy.typing import ArrayLike
from rich.progress import Progress, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn

from .utils import (_check_optional_deps, _input_problem, _zscore, decimate_ac1e, decimation_phases, detrend_linear,
                    nan_outputs, z_score, SHORT_SERIES_WARNING_LENGTH, _round_half_away,
                    TIE_WARNING_FRACTION, _tied_fraction, _scrub_home)
from .quality import Quality, classify, quality_summary
from .results import ERROR_COLUMNS, save_results
from .distribute import (_compute_config_features_for_chunk, _compute_features_for_chunk,
                         _extract_features_single_series, _quiet_feature_warnings)

class RangeList(list):
    """A list produced by the ``!range`` YAML constructor.

    Behaves exactly like a plain ``list`` but remembers the ``(start, stop, step)``
    it was built from so it can be rendered compactly in feature labels.
    """
    def __init__(self, values, start, stop, step):
        super().__init__(values)
        self.start = start
        self.stop = stop
        self.step = step

def range_constructor(loader, node) -> RangeList:
    """Construct an (inclusive) range from a YAML config.

    Usage in YAML:
        !range [start, stop]          # integer step of 1, inclusive of stop
        !range [start, stop, step]    # custom step (int or float), inclusive of stop

    Examples:
        !range [1, 40]          -> [1, 2, ..., 40]
        !range [0, 0.95, 0.05]  -> [0.0, 0.05, ..., 0.95]
    """
    seq = loader.construct_sequence(node)
    if len(seq) == 2:
        start, stop = seq
        step = 1
    elif len(seq) == 3:
        start, stop, step = seq
    else:
        raise ValueError(
            "!range expects [start, stop] or [start, stop, step], "
            f"got {len(seq)} values"
        )
    if step == 0:
        raise ValueError("!range step must be non-zero")
    n = int(round((stop - start) / step)) + 1
    # round to mitigate floating-point drift (e.g. 0.30000000000000004)
    values = [round(start + i * step, 10) for i in range(n)]
    return RangeList(values, start, stop, step)
yaml.SafeLoader.add_constructor("!range", range_constructor)

# The input transforms a config can request with ``preprocess:`` (besides ``zscore:`` and
# ``abs:``), and the suffix each adds to the feature label. ``x_z`` is the z-scored series
# (``zscore: True``).
_PREPROCESS_LABELS = {
    'decimate_ac1e': '_dec',     # mean over phases p of f(zscore(x_z[p::tau])), tau = get_tau(x_z, 'ac1e')
    'decimate_ac1e-rank': '_dec-rank',  # the same with tau = get_tau(x_z, 'ac1e-rank')
    'diff1': '_diff1',           # diff(x_z)
    'zscore_abs': '_mag',        # zscore(abs(x_z)): the magnitudes, re-z-scored
    'zscore_sign': '_sign',      # zscore(sign(x_z)): the signs, re-z-scored
    'detrend': '_lindt',         # zscore(detrend_linear(x_z)): the least-squares line removed, re-z-scored
}


def _detrend_input(x, rezscore: bool):
    """The residual of the least-squares line through ``x`` (re-z-scored if ``rezscore``), or a
    scalar ``nan`` when ``x`` is a line up to round-off (fewer than 3 samples, a constant, or
    an exact ramp): nothing meaningful is left to compute a feature on."""
    x = np.asarray(x, dtype=float)
    r = detrend_linear(x)
    rms = np.sqrt(np.mean(x ** 2)) if x.size else 0.0
    if x.size < 3 or np.std(r) <= 10 * x.size * np.finfo(float).eps * rms:
        return np.nan
    return _zscore(r) if rezscore else r


def _transform_input(x, zscore: bool = False, absval: bool = False,
                     preprocess: Union[str, None] = None):
    """The series a feature function is called on: z-score, then ``preprocess``, then abs.

    Returns a scalar ``nan`` when ``decimate_ac1e`` cannot determine its delay or would leave
    fewer than 3 samples, or when ``detrend`` leaves only round-off (the series was a line);
    the feature is then undefined.
    """
    if zscore:
        x = z_score(x)
    if preprocess == 'decimate_ac1e':
        x = decimate_ac1e(x, rezscore=zscore)
        if not isinstance(x, np.ndarray):
            return np.nan
    elif preprocess == 'detrend':
        x = _detrend_input(x, rezscore=zscore)
        if not isinstance(x, np.ndarray):
            return np.nan
    elif preprocess == 'diff1':
        x = np.diff(np.asarray(x, dtype=float))
    elif preprocess == 'zscore_abs':
        x = _zscore(np.abs(x))
    elif preprocess == 'zscore_sign':
        x = _zscore(np.sign(x))
    if absval:
        x = np.abs(x)
    return x

# The phase-averaged decimations and the delay rule of each
_DECIMATE_RULES = {'decimate_ac1e': 'ac1e', 'decimate_ac1e-rank': 'ac1e-rank'}


def _average_outputs(outs: list):
    """The mean over decimation phases of a feature's outputs: field by field for dict outputs,
    ignoring phases where a field is NaN (NaN if it is NaN in every phase). Phases whose output
    is a bare NaN (nothing computable) are ignored."""
    dicts = [o for o in outs if isinstance(o, dict)]
    if dicts:
        keys = list(dicts[0])
        for d in dicts[1:]:
            keys += [k for k in d if k not in keys]
        res = {}
        for k in keys:
            vals = np.array([float(d.get(k, np.nan)) for d in dicts])
            res[k] = float(np.mean(vals[~np.isnan(vals)])) if np.any(~np.isnan(vals)) else np.nan
        return res
    vals = np.array([float(o) for o in outs])
    return float(np.mean(vals[~np.isnan(vals)])) if np.any(~np.isnan(vals)) else np.nan


def _preprocess_decorator(zscore: bool = False, absval: bool = False,
                          preprocess: Union[str, None] = None,
                          min_length: Union[int, None] = None,
                          field_min_lengths: Union["_FieldMinLengths", None] = None) -> Callable:
    """
    Decorator that gives a feature function the input its config asks for.

    The order is: z-score (``zscore``), then the named ``preprocess`` step, then the absolute
    value (``absval``). ``preprocess`` is one of the keys of ``_PREPROCESS_LABELS``:

    - ``'decimate_ac1e'``: the series decimated to one sample per floored 1/e autocorrelation
      time ``tau``, from each of the ``tau`` starting phases, each z-scored again if ``zscore``
      (see :func:`pyhctsa.utils.decimation_phases`); the function is computed on every
      subseries of at least 3 samples (and of at least the operation's own ``min_length``) and
      its outputs are averaged over them (NaN phases ignored). If the delay cannot be set or no
      subseries qualifies, the outputs are all NaN (:func:`~pyhctsa.utils.nan_outputs`);
    - ``'decimate_ac1e-rank'``: the same, with the delay set from the ranks (``'ac1e-rank'``),
      for features that depend on the data only through their order;
    - ``'diff1'``: incremental differences, ``diff(x_z)`` (not re-z-scored);
    - ``'zscore_abs'`` / ``'zscore_sign'``: ``zscore(abs(x_z))`` / ``zscore(sign(x_z))``;
    - ``'detrend'``: the least-squares line removed (:func:`~pyhctsa.utils.detrend_linear`)
      and the residual z-scored again if ``zscore`` (features named ``*_lindt``). A series that
      is a line up to round-off has no residual to work with, so the outputs are all NaN.

    ``min_length`` is the shortest series (after these transforms, so for ``decimate_ac1e`` the
    decimated series) on which the feature is defined: for a shorter one the function is not called
    and its outputs are all NaN (:func:`~pyhctsa.utils.nan_outputs`): the feature is not appropriate
    for that input. ``field_min_lengths`` does the same for single fields of a dict output: a field
    whose own minimum exceeds the length is set to NaN after the function has run.
    """
    if preprocess is not None and preprocess not in _PREPROCESS_LABELS:
        raise ValueError(f"Unknown preprocess setting '{preprocess}'; "
                         f"supported: {sorted(_PREPROCESS_LABELS)}")

    def decorator(func):
        @wraps(func)
        def wrapper(x, *args, **kwargs):
            if preprocess in _DECIMATE_RULES:  # average over the decimation phases
                x = z_score(x) if zscore else x
                phases = decimation_phases(x, _DECIMATE_RULES[preprocess], rezscore=zscore)
                if not isinstance(phases, list):
                    return nan_outputs(func, *args, **kwargs)
                outs = []
                for xp in phases:
                    if absval:
                        xp = np.abs(xp)
                    if min_length is not None and len(xp) < min_length:
                        continue
                    out = func(xp, *args, **kwargs)
                    if field_min_lengths is not None and isinstance(out, dict):
                        out = field_min_lengths.apply(out, len(xp))
                    outs.append(out)
                if not outs:
                    return nan_outputs(func, *args, **kwargs)
                return _average_outputs(outs)
            x = _transform_input(x, zscore, absval, preprocess)
            if np.ndim(x) == 0:  # no 1/e time: every output undefined
                return nan_outputs(func, *args, **kwargs)
            if min_length is not None and len(x) < min_length:  # too short to be defined
                return nan_outputs(func, *args, **kwargs)
            out = func(x, *args, **kwargs)
            if field_min_lengths is not None and isinstance(out, dict):
                out = field_min_lengths.apply(out, len(x))
            return out
        return wrapper
    return decorator

def classify_output(res) -> int:
    """The :class:`~pyhctsa.quality.Quality` code of one raw output, as an int.

    Kept for compatibility; :func:`pyhctsa.quality.classify` also returns the stored value.
    A string starting with ``"Error:"`` (the old way of recording an exception) is ``ERROR``.
    """
    if isinstance(res, str) and res.startswith("Error:"):
        return int(Quality.ERROR)
    return int(classify(res)[1])

def _apply_selection_wrapper(func: Callable, filter_keys: Union[str, list[str]],
                             keep: bool = True, label: Union[str, None] = None) -> Callable:
    """
    Wraps a function to selectively filter keys from its dict output.

    If the wrapped function does not return a dict, the result is passed through unchanged.

    Parameters
    ----------
        func (Callable): The function to wrap.
        filter_keys (str or list[str]): Key or keys to keep or discard from the output dict.
        keep (bool): If True, only the specified keys are retained. If False, the specified
                    keys are discarded and all remaining keys are returned. Defaults to True.
        label (str or None): The feature label, for the warning given when a key is not among
                    the outputs of the function (a misspelled ``select`` or ``exclude`` name).

    Returns
    -------
        Callable: Wrapped function with filtered dict output.
    """
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
    
        if isinstance(filter_keys, str):
            keys = [filter_keys]
        elif isinstance(filter_keys, list):
            keys = filter_keys
        else:
            raise ValueError(f'Unexpected type for filter_keys: {type(filter_keys)}. Must be str or list[str]')

        if isinstance(result, dict):
            missing = [k for k in keys if k not in result] # log all of the missing keys
            if missing:
                warnings.warn(f"{label or getattr(func, '__name__', 'A feature function')}: "
                              f"{', '.join(repr(k) for k in missing)} (named in "
                              f"{'select' if keep else 'exclude'}) not among its outputs: "
                              f"{', '.join(result)}.", stacklevel=2)
            if keep:
                return {k: result[k] for k in keys if k in result}
            else:
                # discard instead of keep
                return {k: v for k, v in result.items() if k not in keys}
        return result
    return wrapper

def _is_series_like(ts) -> bool:
    """Whether ``ts`` is a container of samples (a list, tuple, pandas Series, or an array with at
    least one dimension) rather than a single sample."""
    return isinstance(ts, (list, tuple, pd.Series)) or (isinstance(ts, np.ndarray) and ts.ndim >= 1)


def _as_series(ts, position: Union[int, None] = None) -> np.ndarray:
    """One time series as a 1-D float array. ``position`` (its index in a list of series) is only
    used in error messages."""
    which = "The time series" if position is None else f"Time series {position}"
    try:
        arr = np.asarray(ts)
    except ValueError as e:  # ragged nested sequences
        raise ValueError(f"{which} is not a 1D sequence of numbers ({e}).") from None
    if np.iscomplexobj(arr):
        raise ValueError(f"{which} is complex-valued: features are defined for real-valued series.")
    if arr.ndim != 1:
        raise ValueError(f"{which} is not 1D (shape {arr.shape}): give each series as a 1D sequence "
                         f"of numbers.")
    try:
        return np.asarray(arr, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{which} is not numeric (dtype {arr.dtype}).") from None


def _standardise_inputs(data) -> list[np.ndarray]:
    """The input of :meth:`FeatureCalculator.extract` as a list of 1-D float arrays, one per series.

    Accepts one series (a 1-D array, a pandas Series, or a list or tuple of numbers), or several:
    a 2-D array with one series per row, or a list or tuple of series (lists, tuples, arrays or
    pandas Series, of any lengths).
    """
    if isinstance(data, pd.DataFrame):
        raise ValueError("A pandas DataFrame does not say whether its rows or its columns are the "
                         "time series: pass df.to_numpy() (one series per row), df.to_numpy().T "
                         "(one series per column), or a list of series.")
    if isinstance(data, pd.Series):
        return [_as_series(data)]
    if isinstance(data, np.ndarray):
        if data.ndim == 1:
            return [_as_series(data)]
        if data.ndim == 2:
            if data.shape[0] > data.shape[1]:
                warnings.warn(f"The 2D input has shape {data.shape}, read as {data.shape[0]} time "
                              f"series of {data.shape[1]} samples each (one series per row). "
                              f"Transpose it if the series are its columns.", stacklevel=3)
            return [_as_series(row, i) for i, row in enumerate(data)]
        raise ValueError("NumPy array must be 1D or 2D.")
    if isinstance(data, (list, tuple)):
        if len(data) == 0:
            raise ValueError("The input is empty.")
        series_like = [_is_series_like(ts) for ts in data]
        if all(series_like):  # a list of series
            return [_as_series(ts, i) for i, ts in enumerate(data)]
        if not any(series_like):  # one series, given as a list of numbers
            return [_as_series(data)]
        raise ValueError("The input mixes numbers and sequences: give one series (a sequence of "
                         "numbers) or a list of series.")
    raise ValueError("Input must be a 1D series, a list of 1D series, or a 2D array "
                     "with shape (n_series, n_samples)")


def _format_range_bound(val) -> str:
    """Render a single !range bound for a label by dropping the decimal point.

    0 -> '0', 0.05 -> '005', 0.95 -> '095', 1.0 -> '1'.
    """
    if isinstance(val, float) and val.is_integer():
        val = int(val)
    if isinstance(val, int):
        return str(val)
    return str(val).replace(".", "")

def _format_param_value(val, key=None) -> str:
    """ 
    Format parameter value for label: 
    - For bools: if True, return the key name.
    - For floats/ints: as before. 
    - For lists: if contiguous range, show as 'start_to_end', else join all values. 
    """
    # New Logic for Booleans
    if isinstance(val, bool):
        return key if val and key else ""

    # A !range with a known start/stop/step renders compactly as
    # 'start_step_stop', dropping the decimal point (e.g. 0 to 0.95 in
    # steps of 0.05 -> '0_005_095').
    if isinstance(val, RangeList):
        return "_".join(_format_range_bound(v) for v in (val.start, val.step, val.stop))

    if isinstance(val, list):
        # Check if it's a contiguous range
        if len(val) > 1 and all(isinstance(x, (int, float)) for x in val):
            diffs = [val[i+1] - val[i] for i in range(len(val)-1)]
            if all(d == 1 for d in diffs):
                # Pass key down for recursion if needed, though usually lists aren't bools
                return f"{_format_param_value(val[0])}_to_{_format_param_value(val[-1])}"
        return "_".join(_format_param_value(x) for x in val)

    if isinstance(val, (float, int)):
        if val < 0:
            return 'm' + _format_param_value(-val)
        elif val == int(val):
            return str(int(val))
        elif 0 < val < 1:
            return '0p' + str(val).split(".")[1].rstrip('0')
        else:
            return str(val).replace('.', 'p').rstrip('0').rstrip('p')
    return str(val)

def _build_label(base_name, combo_dict, ordered_args, do_zscore, do_absval, preprocess=None):
    """Constructs the feature string based on params and flags."""
    parts = []
    # Process parameters
    if ordered_args:
        for arg in ordered_args:
            if arg in combo_dict:
                formatted = _format_param_value(combo_dict[arg], key=arg)
                if formatted:
                    parts.append(formatted)
    else:
        for k, v in combo_dict.items():
            formatted_v = _format_param_value(v, key=k)
            parts.append(formatted_v if isinstance(v, bool) else f"{k}{formatted_v}")
    # join base and parts, filter out empty strings
    label = "_".join([base_name] + [p for p in parts if p])
    # append suffix flags
    if not do_zscore:
        label += '_raw'
    if do_absval:
        label += '_abs'
    if preprocess:
        label += _PREPROCESS_LABELS[preprocess]
    return label

# import name -> PyPI distribution name, where the two differ
_DIST_NAMES = {"sklearn": "scikit-learn", "pywt": "PyWavelets", "yaml": "pyyaml"}


def _import_failure_message(module_key: str, exc: ImportError) -> str:
    """Message for an operations module that failed to import (a missing required dependency)."""
    name = (getattr(exc, "name", None) or "").split(".")[0]
    dist = _DIST_NAMES.get(name, name)
    if name and not name.startswith("pyhctsa"):
        return (f"pyhctsa cannot import its operations module '{module_key}' because the required "
                f"package '{dist}' is not installed. Install it with `pip install {dist}` "
                f"(or reinstall pyhctsa with `pip install pyhctsa` to get all required dependencies). "
                f"Original error: {exc}")
    return (f"pyhctsa cannot import its operations module '{module_key}': {exc}. "
            f"This is a required module, so no features can be loaded without it.")


def _assemble(records: list, problems: list, index: pd.Index):
    """Build the values, quality, errors and calc_time tables of one extraction.

    ``records`` holds one worker record per series (``None`` for a series rejected by the input
    check, whose reason is in ``problems``). Columns are the union of the computed outputs, in
    order of first appearance; a computed series missing one of them has ``Quality.LINK_ERROR``
    there, and a rejected series has ``Quality.REJECTED`` everywhere. Each error message has the
    user's home directory replaced by ``~`` (:func:`~pyhctsa.utils._scrub_home`).
    """
    computed = [r for r in records if r is not None]
    columns = list(dict.fromkeys(c for r in computed for c in r["values"]))
    funcs = list(dict.fromkeys(f for r in computed for f in r["times"]))
    n, p = len(records), len(columns)
    values = np.full((n, p), np.nan)
    quality = np.full((n, p), int(Quality.LINK_ERROR), dtype=np.uint8)
    times = np.full((n, len(funcs)), np.nan)
    col_idx = {c: j for j, c in enumerate(columns)}
    f_idx = {f: j for j, f in enumerate(funcs)}
    errors = []
    for i, (r, problem) in enumerate(zip(records, problems)):
        if r is None:
            quality[i] = int(Quality.REJECTED)
            errors.append((index[i], None, "InvalidInput", _scrub_home(problem)))
            continue
        for c, v in r["values"].items():
            values[i, col_idx[c]] = v
            quality[i, col_idx[c]] = r["quality"][c]
        for f, t in r["times"].items():
            times[i, f_idx[f]] = t
        errors.extend((index[i], f, etype, _scrub_home(msg)) for f, etype, msg in r["errors"])
    return (pd.DataFrame(values, index=index, columns=columns),
            pd.DataFrame(quality, index=index, columns=columns),
            pd.DataFrame(errors, columns=ERROR_COLUMNS),
            pd.DataFrame(times, index=index, columns=funcs))


def _is_numeric(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)


def _num(x, default):
    """``x`` if it is a number, else ``default`` (for parameters that may be a rule such as 'ac1e')."""
    return x if _is_numeric(x) else default


def _is_fnn(x) -> bool:
    """Whether an embedding-dimension parameter is a false-nearest-neighbour rule, ['fnn', p]."""
    return isinstance(x, (list, tuple)) and len(x) > 0 and x[0] == 'fnn'


def _dec_len(w_name: str) -> int:
    """The length of a wavelet's decomposition filter (db3: 6, sym2: 4)."""
    import pywt
    return pywt.Wavelet(w_name).dec_len


# Names a ``min_length`` expression in feature_config.yaml may use, besides the operation's parameters.
_MIN_LENGTH_NAMESPACE = {
    'num': _num, 'isnum': _is_numeric, 'fnn': _is_fnn, 'dec_len': _dec_len,
    'floor': math.floor, 'ceil': math.ceil, 'sqrt': math.sqrt, 'round': _round_half_away,
    'max': max, 'min': min, 'int': int, 'len': len, 'abs': abs, 'range': range,
    'isinstance': isinstance, 'list': list, 'str': str,
}


def _eval_min_length(spec, op_func: Callable, params: dict, label: str) -> Union[int, None]:
    """The minimum series length of one master operation, from the ``min_length`` of its feature_config.yaml
    entry: an int, or a Python expression in the operation's parameters (the configured values,
    and the function's defaults for those not configured). ``None``/absent: no minimum."""
    if spec is None:
        return None
    if isinstance(spec, bool):
        raise ValueError(f"min_length of '{label}' must be an int or an expression, not {spec!r}")
    if isinstance(spec, (int, np.integer)):
        value = spec
    elif isinstance(spec, str):
        names = {}
        for name, par in list(inspect.signature(op_func).parameters.items())[1:]:
            if par.default is not inspect.Parameter.empty:
                names[name] = par.default
        names.update(params)
        try:
            # (one namespace, so that names are visible inside comprehensions too)
            value = eval(spec, {'__builtins__': {}, **_MIN_LENGTH_NAMESPACE, **names})
        except Exception as e:
            raise ValueError(f"Could not evaluate min_length '{spec}' for '{label}': {e}") from e
    else:
        raise ValueError(f"min_length of '{label}' must be an int or an expression, not {spec!r}")
    if value is None:
        return None
    if not _is_numeric(value) or value != int(value) or value < 0:
        raise ValueError(f"min_length of '{label}' must be a non-negative integer, got {value!r}")
    return int(value)



class _FieldMinLengths:
    """The ``field_min_length`` of one master operation: the shortest series on which particular
    fields of its dict output are defined (fields not listed need only the operation's own
    ``min_length``).

    The YAML gives ``{field: int or expression}``. A field name may contain ``{k}``, which matches
    any integer (e.g. ``ami{k}`` matches ``ami1``, ``ami2``, ...); the expression may then use ``k``.
    """
    def __init__(self, spec: dict, op_func: Callable, params: dict, label: str):
        if not isinstance(spec, dict):
            raise ValueError(f"field_min_length of '{label}' must be a mapping, not {spec!r}")
        self._op_func, self._params, self._label = op_func, params, label
        self._exact, self._templates, self._cache = {}, [], {}
        for field, fspec in spec.items():
            if '{k}' in field:
                pattern = re.compile(re.escape(field).replace(re.escape('{k}'), r'(\d+)'))
                self._templates.append((pattern, fspec))
            else:
                self._exact[field] = _eval_min_length(fspec, op_func, params, f"{label}.{field}")
        for _, fspec in self._templates:  # check the expressions now, at k = 1
            _eval_min_length(fspec, op_func, {**params, 'k': 1}, label)

    def bound(self, field: str) -> Union[int, None]:
        """The minimum length of one field (None: no field-specific minimum)."""
        if field in self._exact:
            return self._exact[field]
        if field not in self._cache:
            b = None
            for pattern, fspec in self._templates:
                m = pattern.fullmatch(field)
                if m:
                    b = _eval_min_length(fspec, self._op_func, {**self._params, 'k': int(m.group(1))},
                                         f"{self._label}.{field}")
                    break
            self._cache[field] = b
        return self._cache[field]

    def apply(self, out: dict, n: int) -> dict:
        """``out`` with every field whose minimum length exceeds ``n`` set to NaN."""
        return {k: (np.nan if (b := self.bound(k)) is not None and n < b else v) for k, v in out.items()}


# The keys of a master operation's entry in a configuration file. ``legacy_name`` is accepted and
# ignored (configurations written for pyhctsa 1.x carry it).
_ENTRY_KEYS = {'base_name', 'dependencies', 'configs', 'ordered_args', 'variant_of', 'min_length',
               'field_min_length', 'legacy_name'}


def _n_feature_functions(entry: dict) -> int:
    """The number of feature functions (parameter combinations) one master operation's entry
    builds: for each config, the product of the lengths of its list-valued parameters."""
    meta = {'zscore', 'abs', 'preprocess', 'select', 'exclude'}
    return sum(math.prod(len(v) if isinstance(v, list) else 1
                         for k, v in c.items() if k not in meta)
               for c in entry.get('configs', [{}]))


def _did_you_mean(name: str, candidates) -> str:
    close = difflib.get_close_matches(name, list(candidates), n=3)
    return f" Did you mean {' or '.join(repr(c) for c in close)}?" if close else ""


def _check_entry(where: str, entry) -> None:
    """Checks the shape of one master operation's entry (``where`` is ``module.operation``)."""
    if not isinstance(entry, dict):
        raise ValueError(f"The entry of '{where}' must be a mapping (base_name, configs, ...), "
                         f"not {entry!r}. Check the indentation of the configuration file.")
    for key in entry:
        if key not in _ENTRY_KEYS:
            warnings.warn(f"Unknown key '{key}' in the entry of '{where}' is ignored."
                          f"{_did_you_mean(key, _ENTRY_KEYS)}", stacklevel=5)
    configs = entry.get('configs', [{}])
    if not isinstance(configs, list) or not all(isinstance(c, dict) for c in configs):
        raise ValueError(f"'configs' of '{where}' must be a list of mappings (one per parameter "
                         f"setting), not {configs!r}.")


def _check_meta(where: str, do_zscore, do_absval, select, exclude) -> None:
    """Checks the meta keys of one config of ``where``."""
    for key, value in (('zscore', do_zscore), ('abs', do_absval)):
        if not isinstance(value, bool):
            raise ValueError(f"'{key}' of a config of '{where}' must be true or false, not {value!r}.")
    if select is not None and exclude is not None:
        raise ValueError(f"A config of '{where}' has both 'select' and 'exclude': give one of them.")
    for key, value in (('select', select), ('exclude', exclude)):
        if value is None:
            continue
        names = [value] if isinstance(value, str) else value
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise ValueError(f"'{key}' of a config of '{where}' must be an output name or a "
                             f"non-empty list of output names, not {value!r}.")


def _check_parameters(where: str, op_func: Callable, params: dict) -> None:
    """Checks that the function of ``where`` has every parameter a config sets."""
    try:
        accepted = inspect.signature(op_func).parameters
    except (TypeError, ValueError):  # no introspectable signature: checked when it is called
        return
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in accepted.values()):
        return
    names = list(accepted)[1:]  # the first parameter is the time series
    for key in params:
        if key not in names:
            raise ValueError(f"A config of '{where}' sets '{key}', which is neither a parameter of "
                             f"{op_func.__name__}() ({', '.join(names) or 'it has none'}) nor a meta "
                             f"key (zscore, abs, preprocess, select, exclude)."
                             f"{_did_you_mean(key, names + ['zscore', 'abs', 'preprocess', 'select', 'exclude'])}")


# The configurations shipped with pyhctsa, which FeatureCalculator also takes by name: the default feature
# set, and the candidate features not yet in it (see candidates.yaml)
_PACKAGED_CONFIGS = {'default': 'feature_config.yaml', 'candidates': 'candidates.yaml'}


class FeatureCalculator:
    """
    A configuration-driven feature extraction calculator for time series data.
    
    Attributes
    ----------
    config: dict
        The parsed YAML configuration containing feature definitions.
    feature_funcs: dict
        A dictionary mapping feature labels to their corresponding callable functions.
    
    Parameters
    ----------
    config_path: str or None, optional
        Path to the YAML configuration file, or the name of a packaged configuration:
        ``'default'`` (the default feature set, ``feature_config.yaml``) or ``'candidates'``
        (``candidates.yaml``: operations not yet in the default set, see the contributing
        guide). If None, uses the default feature set.
    
    Notes
    -----
    Besides the operation's own arguments, each entry of a feature's ``configs`` list may
    carry these meta keys (not passed to the function):

    - ``zscore: True``: z-score the series first (label gets no suffix; without it, ``_raw``);
    - ``abs: True``: take the absolute value last (suffix ``_abs``);
    - ``preprocess``: one more input transform, applied to the (z-scored) series before ``abs``;
      its label suffix follows ``_abs``. The values:

      * ``decimate_ac1e`` (suffix ``_dec``): with ``tau`` the floored 1/e autocorrelation time,
        the series is decimated to one sample per ``tau`` from each of the ``tau`` starting
        phases (``x_z[p::tau]``, ``p = 0, ..., tau - 1``), each subseries z-scored again (with
        ``zscore: True``). The function is computed on every subseries that has at least 3
        samples and at least the operation's ``min_length``, and its outputs are averaged over
        them (field by field, ignoring NaN). The feature is NaN if ``tau`` cannot be determined
        (e.g. the ACF never falls to 1/e) or no subseries qualifies. See
        :func:`pyhctsa.utils.decimation_phases`;
      * ``decimate_ac1e-rank`` (``_dec-rank``): the same, with ``tau`` set from the ranks of the
        series (``get_tau(x_z, 'ac1e-rank')``), for features that depend on the data only
        through their order;
      * ``detrend`` (``_lindt``): the least-squares line removed and the residual z-scored again
        (with ``zscore: True``); NaN if the series is a line up to round-off;
      * ``diff1`` (``_diff1``): ``diff(x_z)``;
      * ``zscore_abs`` (``_mag``): ``zscore(abs(x_z))``; ``zscore_sign`` (``_sign``):
        ``zscore(sign(x_z))``. (``abs: True`` alone is ``abs(x_z)``.)
    - ``select`` / ``exclude``: keep or drop keys of a dict-valued output.

    A feature's entry (alongside ``configs``) may also give ``min_length``: the shortest series on
    which it is defined (an int, or an expression in its parameters such as ``"tau + 1"``; see
    ``_MIN_LENGTH_NAMESPACE`` for the helpers it may use). It applies to the series the function
    receives (after ``zscore``/``preprocess``); for a shorter series every output of that feature is
    NaN, so the set of feature columns never depends on the length. The minima are listed in
    :attr:`min_lengths`. ``field_min_length`` (a mapping ``{field: int or expression}``; a field
    name may contain ``{k}``, an integer the expression can use) gives single fields of a dict
    output a larger minimum: below it that field alone is NaN (:attr:`field_min_lengths`).

    Examples
    --------
    >>> fc = FeatureCalculator()  # Load default configuration
    >>> x = np.random.randn(1000)
    >>> df = fc.extract(x)
    """
    def __init__(self, config_path: Union[str, None] = None):
        """
        Initialises a FeatureCalculator instance.  

        Parameters
        ----------
        config_path : str or None, optional
            Path to the YAML configuration file, or ``'default'`` or ``'candidates'`` for a
            packaged configuration. If None, uses the default configuration.
        """
        if config_path is None:
            config_path = 'default'
        if isinstance(config_path, str) and config_path in _PACKAGED_CONFIGS \
                and not os.path.exists(config_path):  # a packaged configuration, by name
            config_path = Path(__file__).resolve().parent / "configurations" / _PACKAGED_CONFIGS[config_path]
        self.config_path = config_path
        with open(config_path, encoding='utf-8') as f:
            text = f.read()
        # identifies the configuration's content in saved results (see save())
        self._config_sha256 = hashlib.sha256(text.encode('utf-8')).hexdigest()
        config = yaml.safe_load(text)
        self._load_config(config)

    @classmethod
    def _from_config(cls, config: dict) -> "FeatureCalculator":
        """A calculator built from an already-parsed configuration (used by parallel workers)."""
        calc = cls.__new__(cls)
        calc.config_path = None
        calc._config_sha256 = None
        calc._load_config(config)
        return calc

    def _load_config(self, config: dict):
        if not isinstance(config, dict) or not config:
            raise ValueError("The configuration is empty: it must map operations modules to their "
                             "master operations (see the configuration section of the documentation).")
        # building consumes the meta params (zscore, abs, ...) of self.config, so keep the
        # parsed configuration for parallel workers to rebuild the features from
        self._parsed_config = copy.deepcopy(config)
        self.config = config
        self._operations_package = "pyhctsa.operations" # abs path
        self.feature_funcs = self._build_feature_funcs()
        # the functions as built from self.config, so extract() can tell whether
        # feature_funcs has since been changed (see _parallel_task)
        self._config_funcs = dict(self.feature_funcs)
        # results of the last extract(): see extract() and save()
        self.quality = None
        self.errors = None
        self.calc_time = None
        logger.info(f"Loaded {len(self.feature_funcs)} master operations.")
    
    def _check_deps(self, module_key, feature_name, config):
        raw_deps = config.get("dependencies", None)
        if not raw_deps:
            return True
        deps_to_check = [raw_deps] if isinstance(raw_deps, str) else raw_deps
        missing = [dep for dep in deps_to_check if not _check_optional_deps(dep)]
        if missing:
            full_name = f"{module_key}.{feature_name}"
            logger.debug(f"Skipping function '{full_name}' - missing optional dependencies: {', '.join(missing)}")
            self._skipped_functions.append((full_name, missing))
            return False
        return True
    
    def _build_feature_funcs(self):
        feature_funcs = {}
        self.min_lengths = {}  # label -> minimum series length (None: no minimum beyond the global one)
        self.field_min_lengths = {}  # label -> _FieldMinLengths of its fields with their own minimum
        self._skipped_functions = []
        for module_key in self.config.keys():

            try:
                module = importlib.import_module(f"{self._operations_package}.{module_key}")
            except ImportError as e:
                # An operations module that cannot be imported would silently drop all of its
                # features, so this is always an error. Genuinely optional dependencies are
                # declared per feature in feature_config.yaml and skipped in _check_deps, never here.
                raise ImportError(_import_failure_message(module_key, e)) from e

            # Process features from this module
            if not isinstance(self.config[module_key], dict) or not self.config[module_key]:
                raise ValueError(f"Module '{module_key}' of the configuration lists no operations.")
            for feature_name, feature_config in self.config[module_key].items():
                where = f"{module_key}.{feature_name}"
                _check_entry(where, feature_config)
                if not self._check_deps(module_key, feature_name, feature_config):
                    continue
                op_func = getattr(module, feature_name, None)
                if not callable(op_func):
                    public = [n for n, f in vars(module).items()
                              if callable(f) and not n.startswith('_') and getattr(f, '__module__', None) == module.__name__]
                    raise ValueError(f"'{where}': the module pyhctsa.operations.{module_key} has no "
                                     f"function '{feature_name}'.{_did_you_mean(feature_name, public)}")
                base_name = feature_config.get("base_name", feature_name)
                ordered_args = feature_config.get("ordered_args", [])
                min_length_spec = feature_config.get("min_length", None)
                field_min_length_spec = feature_config.get("field_min_length", None)
                
                for config_item in feature_config.get("configs", [{}]):
                    # extract and clean meta params
                    do_zscore = config_item.pop('zscore', False)
                    do_absval = config_item.pop('abs', False)
                    preprocess = config_item.pop('preprocess', None)
                    select_features = config_item.pop('select', None)
                    exclude_features = config_item.pop('exclude', None)
                    _check_meta(where, do_zscore, do_absval, select_features, exclude_features)
                    _preprocess_decorator(do_zscore, do_absval, preprocess)  # validates preprocess
                    _check_parameters(where, op_func, config_item)
                    # standardise config_item into a list of combinations
                    # if config_item is empty, product(*) returns [()], allowing us to loop once
                    keys = list(config_item.keys())
                    values = [v if isinstance(v, list) else [v] for v in config_item.values()]
                    
                    for combo_values in product(*values):
                        combo_dict = dict(zip(keys, combo_values))
                        
                        # generate label and apply wrappers
                        label = _build_label(base_name, combo_dict, ordered_args, do_zscore, do_absval, preprocess)
                        if label in feature_funcs:
                            raise ValueError(
                                f"Two configs give the feature label '{label}' (the second is {combo_dict} of "
                                f"'{where}'), so one would replace the other. A label is made of base_name "
                                f"and the values of the parameters in ordered_args: list every parameter "
                                f"that differs between configs in ordered_args, or give the operations "
                                f"different base_names.")
                        min_length = _eval_min_length(min_length_spec, op_func, combo_dict, label)
                        self.min_lengths[label] = min_length
                        field_min_lengths = (None if field_min_length_spec is None else
                                             _FieldMinLengths(field_min_length_spec, op_func, combo_dict, label))
                        if field_min_lengths is not None:
                            self.field_min_lengths[label] = field_min_lengths
                        master_func = _preprocess_decorator(do_zscore, do_absval, preprocess, min_length,
                                                            field_min_lengths)(op_func)

                        final_func = partial(master_func, **combo_dict)
                        # filter out certain features if specified by the user with the select/include keys
                        if select_features:
                            final_func = _apply_selection_wrapper(final_func, filter_keys=select_features,
                                                                  keep=True, label=label)
                        elif exclude_features:
                            final_func = _apply_selection_wrapper(final_func, filter_keys=exclude_features,
                                                                  keep=False, label=label)
                        
                        feature_funcs[label] = final_func
        
        if self._skipped_functions:
            details = ", ".join(f"{name} (needs {', '.join(deps)})" for name, deps in self._skipped_functions)
            missing_all = sorted({d for _, deps in self._skipped_functions for d in deps})
            # stacklevel: the code that constructed the calculator
            warnings.warn(f"Skipped {len(self._skipped_functions)} feature set(s) because optional "
                          f"dependencies are not installed: {details}. "
                          f"Install with: pip install {' '.join(missing_all)}", stacklevel=4)
        return feature_funcs

    def extract(self, data: Union[ArrayLike, list[ArrayLike]],
                labels: Union[ArrayLike, list[ArrayLike], None] = None,
                verbose: bool = False, distributor: Any = None) -> pd.DataFrame:
        """
        Run the configured feature extractor over one or more time series and
        return a single tidy `pandas.DataFrame`.

        Parameters
        ----------
        data: ArrayLike or list[ArrayLike]
            The input time series data. Two forms are accepted:
            
            * **Single series**: a 1-D array, a pandas Series, or a list or tuple of real numbers.
            * **Multiple series**: a 2-D array with one series per row, or a list or tuple of
              series (arrays, pandas Series, lists or tuples), which may differ in length.

            A pandas DataFrame is not accepted, since it does not say whether its rows or its
            columns are the series: pass ``df.to_numpy()`` (rows) or ``df.to_numpy().T`` (columns).
        labels: ArrayLike, list, str, int, or None, optional
            Labels for each time series. The order of labels is assumed to match 
            the order of the time series as passed in the `data` argument.
        verbose: bool, optional
            Whether to print progress and timing information. Default is ``False``.
        distributor: object, optional
            Optional distributor for parallel computation.
        
        Returns
        -------
        pd.DataFrame
            A DataFrame with one row per input series and one column per feature. Every value is
            a float: a real, finite number, or NaN. Why a value is NaN is in
            :attr:`quality`, which this call also sets, with :attr:`errors` and
            :attr:`calc_time`:

            * ``quality``: a ``uint8`` DataFrame of the same shape, one
              :class:`~pyhctsa.quality.Quality` code per value (0 good, 1 error, 2 NaN, 3 Inf,
              4 -Inf, 5 complex, 6 empty, 7 link error, 8 non-scalar, 9 rejected input; see
              :mod:`pyhctsa.quality`).
            * ``errors``: one row per feature function that raised (``instance``, ``feature``,
              ``error_type``, ``message``), and one per series rejected by the input check
              (``feature`` is ``None``). The user's home directory is replaced by ``~`` in
              ``message``.
            * ``calc_time``: seconds per series and feature function.

            A series that fails the input check (too short, constant, or containing NaN or Inf) is not
            computed, and its row is coded ``Quality.REJECTED``. If every series fails it, a
            ``ValueError`` is raised.

            A ``UserWarning`` (one per call) says how many series consist almost entirely of
            repeated values, whose rank-, bin- and symbol-based features can change when the
            series is rescaled or shifted (see "Series with many repeated values" in the usage
            guide). It changes no value.
        """
        # forget the previous extraction, so save() cannot pair new values with old labels
        self.quality = self.errors = self.calc_time = None
        series_list = _standardise_inputs(data)
        # check each time series: an invalid one is not computed and its row is coded
        # Quality.REJECTED; only if every series is invalid is there nothing to return
        problems = [_input_problem(t) for t in series_list]
        invalid = [i for i, p in enumerate(problems) if p is not None]
        if len(invalid) == len(series_list):
            details = "; ".join(f"{i}: {problems[i]}" for i in invalid[:10])
            raise ValueError(f"One or more time series instances are invalid: {np.array(invalid)} "
                             f"({details})")
        n_min = min((len(t) for t, p in zip(series_list, problems) if p is None), default=None)
        if n_min is not None and n_min < SHORT_SERIES_WARNING_LENGTH:
            warnings.warn(f"Time series as short as N = {n_min} samples: features that cannot be computed "
                          f"at a length return NaN, and most others are very noisy estimates below "
                          f"N = {SHORT_SERIES_WARNING_LENGTH}.", stacklevel=2)
        # a diagnostic only: tie-heavy series are computed like any other
        n_tied = sum(1 for t, p in zip(series_list, problems)
                     if p is None and _tied_fraction(t) > TIE_WARNING_FRACTION)
        if n_tied:
            warnings.warn(f"{n_tied} of {len(series_list)} time series consist almost entirely of repeated "
                          f"values (more than {TIE_WARNING_FRACTION:.0%} of their samples share their value "
                          f"with another sample), as counts or coarsely quantised data do. Features that "
                          f"rank, bin or symbolise the data split such ties by rounding, so many of their "
                          f"values can change when the series is rescaled or shifted. See 'Series with "
                          f"many repeated values': https://dynamicsandneuralsystems.github.io/pyhctsa/usage/"
                          f"getting_started.html#repeated-values", stacklevel=2)
        # check labels if provided
        if labels is not None:
            # allow single label for single series, otherwise require one label per series
            if isinstance(labels, (str, int)):
                labels_list = [labels]
            else:
                labels_list = list(labels)

            if len(labels_list) != len(series_list):
                raise ValueError(f"Length of labels ({len(labels_list)}) must equal "
                                 f"the number of series ({len(series_list)}).")
        else:
            # default names
            n = len(series_list)
            labels_list = [f"ts_{i}" for i in range(1, n + 1)]
        # built before computing, so that labels pandas cannot index by fail at once
        index = pd.Index(labels_list, name="instance")

        if invalid:
            warnings.warn(f"{len(invalid)} of {len(series_list)} time series are invalid and were not "
                          f"computed (their rows have quality Quality.REJECTED; reasons in "
                          f"FeatureCalculator.errors).", stacklevel=2)
        valid_series = [t for t, p in zip(series_list, problems) if p is None]

        if verbose:
            print(f"Evaluating {len(self.feature_funcs)} partialed functions. Strap in!...")
        start_time = time.perf_counter()
        if distributor:
            # parallel execution
            task, task_kwargs = self._parallel_task()
            rows = distributor.map(task, valid_series, **task_kwargs)
        else:
            # sequential fallback
            if verbose:
                with Progress(
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(bar_width=None), # 'None' makes it expand to full width
                    TaskProgressColumn(),
                    TimeElapsedColumn(),
                ) as progress:
                    task = progress.add_task("Sequential Extraction", total=len(valid_series))
                    rows = []
                    with _quiet_feature_warnings():
                        for ts in valid_series:
                            rows.append(_extract_features_single_series(ts, self.feature_funcs))
                            progress.advance(task)
            else:
                with _quiet_feature_warnings():
                    rows = [_extract_features_single_series(ts, self.feature_funcs)
                            for ts in valid_series]

        elapsed = time.perf_counter() - start_time
        if verbose:
            print(f"Feature extraction completed in {elapsed:.3f} seconds.")
        if len(rows) != len(problems) - len(invalid):
            raise RuntimeError(f"Expected results for {len(problems) - len(invalid)} series, got {len(rows)}")
        it = iter(rows)
        records = [None if p is not None else next(it) for p in problems]
        df, self.quality, self.errors, self.calc_time = _assemble(records, problems, index)
        self._last_elapsed = elapsed
        if verbose:
            print(f"Quality of the {df.size} values: {quality_summary(self.quality.to_numpy())}")
        return df

    def save(self, path, values: pd.DataFrame, meta: Union[dict, None] = None) -> Path:
        """Write ``values`` (the DataFrame the last :meth:`extract` returned) together with its
        :attr:`quality`, :attr:`errors` and :attr:`calc_time` to ``path``.

        The format follows the suffix: ``.npz`` (no extra dependency) or ``.parquet`` (needs
        pyarrow). Read it back with :func:`pyhctsa.load_results`.

        The file also records which feature set produced the values (``meta`` of
        :func:`~pyhctsa.load_results`): the pyhctsa version, the time of saving, the configuration
        (``config_name``, its file name only, and ``config_sha256``, the SHA-256 of its text, which
        changes with any edit), the number of feature functions, whether :attr:`feature_funcs` was
        changed after the configuration built it (``feature_functions_modified``), and the operations
        skipped for missing optional dependencies (``skipped_operations``, ``missing_dependencies``,
        ``n_skipped_feature_functions``). ``meta`` adds to these, or overrides them.

        A file you share therefore shows the series labels (the index), the configuration's file
        name and hash, the pyhctsa version, when it was saved and which optional packages were
        missing, besides the values, quality codes, errors and timings. pyhctsa records no file
        paths (not even :attr:`config_path`), user names or host names. The ``message`` column of
        :attr:`errors` holds each exception's message, with the user's home directory replaced by
        ``~`` (``/Users/<name>/...`` becomes ``~/...``). A message can still contain a path outside
        the home directory, or other text that the failing package or custom feature function
        chose to include.
        """
        if self.quality is None:
            raise RuntimeError("Nothing to save: call extract() first.")
        if not values.index.equals(self.quality.index) or not values.columns.equals(self.quality.columns):
            raise ValueError("values must be the DataFrame returned by the last extract()")
        info = self._feature_set_record()
        info.update(meta or {})
        return save_results(path, values, self.quality, self.errors, self.calc_time, info)

    def _feature_set_record(self) -> dict:
        """What identifies the feature set this calculator computes, as recorded by :meth:`save`.

        The configuration is identified by its file name and content hash, not its path: a path
        would put the saver's user name and directory layout into files that get shared."""
        path = self.config_path
        parsed = getattr(self, "_parsed_config", None) or {}
        skipped = {}
        for name, deps in getattr(self, "_skipped_functions", []):
            module, op = name.split(".", 1)
            entry = (parsed.get(module) or {}).get(op) or {}
            skipped[name] = {"missing": list(deps), "n_feature_functions": _n_feature_functions(entry)}
        funcs = self.feature_funcs
        built = getattr(self, "_config_funcs", funcs)
        return {
            "config_name": None if path is None else Path(path).name,
            "config_sha256": getattr(self, "_config_sha256", None),
            "n_feature_functions": len(funcs),
            "feature_functions_modified": (list(funcs) != list(built)
                                           or any(built[k] is not f for k, f in funcs.items())),
            "missing_dependencies": sorted({d for s in skipped.values() for d in s["missing"]}),
            "skipped_operations": skipped,
            "n_skipped_feature_functions": sum(s["n_feature_functions"] for s in skipped.values()),
        }

    def _parallel_task(self) -> tuple[Callable, dict]:
        """The chunk function, and its keyword arguments, to hand to a distributor.

        Workers rebuild the feature functions from the parsed configuration rather than receiving
        them pickled: they are closures over their operations modules, which ``dill`` must pickle
        by value, globals and all, and that fails when Python is embedded (e.g. in R through
        reticulate) because the standard library then no longer looks importable to ``dill``. Only
        if ``feature_funcs`` has been changed to hold functions the configuration does not build
        are the functions themselves sent.
        """
        funcs = self.feature_funcs
        if all(self._config_funcs.get(label) is func for label, func in funcs.items()):
            # None: all of them, in configuration order
            labels = None if list(funcs) == list(self._config_funcs) else list(funcs)
            return _compute_config_features_for_chunk, {"config": self._parsed_config, "labels": labels}
        return _compute_features_for_chunk, {"feature_funcs": funcs}
