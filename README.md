<p align="center">
  <picture>
    <source srcset="https://raw.githubusercontent.com/DynamicsAndNeuralSystems/pyhctsa/main/img/pyhctsa_logo_dark.png" media="(prefers-color-scheme: dark)">
    <img src="https://raw.githubusercontent.com/DynamicsAndNeuralSystems/pyhctsa/main/img/pyhctsa_logo.png" alt="pyhctsa logo" height="320"/>
  </picture>
</p>

<h1 align="center"><em>pyhctsa</em></h1>
<p align="center"><strong>Highly comparative time-series analysis in Python</strong></p>

<p align="center">
  <a href="https://pepy.tech/projects/pyhctsa"><img src="https://static.pepy.tech/personalized-badge/pyhctsa?period=total&units=INTERNATIONAL_SYSTEM&left_color=GREY&right_color=GREEN&left_text=downloads" alt="PyPI Downloads"></a>
  <a href="https://pypi.org/project/pyhctsa/"><img src="https://img.shields.io/pypi/v/pyhctsa.svg" alt="PyPI Version"></a>
  <a href="https://pypi.org/project/pyhctsa/"><img src="https://img.shields.io/pypi/pyversions/pyhctsa.svg" alt="Python Version"></a>
  <a href="https://github.com/DynamicsAndNeuralSystems/pyhctsa/actions/workflows/run_unit_tests.yaml"><img src="https://img.shields.io/github/actions/workflow/status/DynamicsAndNeuralSystems/pyhctsa/run_unit_tests.yaml?branch=main&label=CI" alt="CI"></a>
  <a href="https://github.com/DynamicsAndNeuralSystems/pyhctsa/actions/workflows/run_unit_tests.yaml"><img src="https://raw.githubusercontent.com/DynamicsAndNeuralSystems/pyhctsa/coverage-badge/coverage.svg" alt="Coverage"></a>
  <a href="https://www.gnu.org/licenses/gpl-3.0"><img src="https://img.shields.io/badge/License-GPL_v3-orange.svg" alt="License"></a>
  <br>
  <a href="https://doi.org/10.21105/joss.10581"><img src="https://joss.theoj.org/papers/10.21105/joss.10581/status.svg" alt="JOSS"></a>
  <a href="https://github.com/pyOpenSci/software-submission/issues/282"><img src="https://pyopensci.org/badges/peer-reviewed.svg" alt="pyOpenSci Peer-Reviewed"></a>
  <a href="https://doi.org/10.5281/zenodo.24672350"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24672350-blue.svg" alt="Zenodo DOI"></a>
</p>

<p align="center">
  <a href="https://dynamicsandneuralsystems.github.io/pyhctsa/">Documentation</a> &nbsp;·&nbsp;
  <a href="https://dynamicsandneuralsystems.github.io/pyhctsa/usage/getting_started.html">Getting started</a> &nbsp;·&nbsp;
  <a href="https://dynamicsandneuralsystems.github.io/pyhctsa/methods/index.html">Method list</a> &nbsp;·&nbsp;
  <a href="https://dynamicsandneuralsystems.github.io/pyhctsa/api.html">API reference</a> &nbsp;·&nbsp;
  <a href="https://doi.org/10.21105/joss.10581">Paper</a>
</p>

---

The **PY**thon toolkit for **H**ighly **C**omparative **T**ime-**S**eries **A**nalysis (_pyhctsa_) is a living library of time-series analysis methods.
It computes **over 6300 interpretable features** of a univariate time series (6406 in the default set, 240 of them new to _pyhctsa_), spanning distributional shape, autocorrelation, entropy, scaling, stationarity, nonlinear dynamics, spectral properties, model fits and more.
It is the most comprehensive time-series feature set available in native Python.

For interactions between time series, see the sister package [_pyspi_](https://github.com/DynamicsAndNeuralSystems/pyspi), which shares the same design (see [Bryant et al. (2024)](https://doi.org/10.1371/journal.pcbi.1012692) for the two used together).

<p align="center">
  <img src="https://raw.githubusercontent.com/DynamicsAndNeuralSystems/pyhctsa/main/paper/pyhctsa_graphical_abstract.png" alt="Overview of the pyhctsa workflow" width="750"/>
</p>

## Installation

```bash
pip install pyhctsa
```

_pyhctsa_ needs Python 3.10 or newer, and we recommend installing it into a fresh virtual environment.
A few features use optional dependencies (`ripser`, `hmmlearn`), which are installed wherever they publish wheels.
Where one is missing (e.g., `hmmlearn` on Python 3.14), _pyhctsa_ skips those features and warns you, naming the command to add it.
See the [installation guide](https://dynamicsandneuralsystems.github.io/pyhctsa/installation.html) for platform details, including Intel Macs.

## Quickstart

```python
from pyhctsa.calculator import FeatureCalculator
from pyhctsa.utils import get_dataset

calc = FeatureCalculator()          # the default feature set
e1000 = get_dataset()               # Empirical1000: 1000 empirical time series (33 MB, downloaded once)
res = calc.extract(e1000[:10])      # pandas DataFrame: 10 series x 6406 features
```

`extract` takes a single series or a list of series (lists, arrays or pandas Series), which can differ in length.
Precomputed features for Empirical1000 and the 1000×1000 collection can be downloaded with `get_dataset_features`.

## Next steps

- [Getting started](https://dynamicsandneuralsystems.github.io/pyhctsa/usage/getting_started.html): computing features, the example datasets and their precomputed features, individual operations, and parallel computing.
- [Advanced usage](https://dynamicsandneuralsystems.github.io/pyhctsa/usage/advanced_usage.html): custom feature sets and feature filtering.
- [Sampling rate](https://dynamicsandneuralsystems.github.io/pyhctsa/usage/sampling_rate.html) and [trends](https://dynamicsandneuralsystems.github.io/pyhctsa/usage/trends.html): checking your data before extraction.
- [Method list](https://dynamicsandneuralsystems.github.io/pyhctsa/methods/index.html) and [API reference](https://dynamicsandneuralsystems.github.io/pyhctsa/api.html): every operation and its outputs.
- [Tutorials](https://github.com/DynamicsAndNeuralSystems/pyhctsa/tree/main/tutorials): step-by-step notebooks.

## Citation

If you use _pyhctsa_ in your work, please cite the accompanying JOSS paper:

> Moore, J. B., & Fulcher, B. D. (2026). _pyhctsa_: A Python package for highly comparative time-series analysis.
> _Journal of Open Source Software_, 11(123), 10581. https://doi.org/10.21105/joss.10581

Please also cite the papers that introduced highly comparative time-series analysis and _hctsa_: [Fulcher & Jones (2017), _Cell Systems_](https://doi.org/10.1016/j.cels.2017.10.001) and [Fulcher, Little & Jones (2013), _J. R. Soc. Interface_](https://doi.org/10.1098/rsif.2013.0048).

<details>
<summary>BibTeX</summary>

```bibtex
@article{Moore2026pyhctsa,
  author  = {Moore, Joshua B. and Fulcher, Ben D.},
  title   = {pyhctsa: A Python package for highly comparative time-series analysis},
  journal = {Journal of Open Source Software},
  year    = {2026},
  volume  = {11},
  number  = {123},
  pages   = {10581},
  doi     = {10.21105/joss.10581}
}

@article{Fulcher2017hctsa,
  author  = {Fulcher, Ben D. and Jones, Nick S.},
  title   = {hctsa: A computational framework for automated time-series phenotyping using massive feature extraction},
  journal = {Cell Systems},
  year    = {2017},
  volume  = {5},
  number  = {5},
  pages   = {527--531.e3},
  doi     = {10.1016/j.cels.2017.10.001}
}

@article{Fulcher2013hctsa,
  author  = {Fulcher, Ben D. and Little, Max A. and Jones, Nick S.},
  title   = {Highly comparative time-series analysis: the empirical structure of time series and their methods},
  journal = {Journal of the Royal Society Interface},
  year    = {2013},
  volume  = {10},
  number  = {83},
  pages   = {20130048},
  doi     = {10.1098/rsif.2013.0048}
}
```

</details>

Machine-readable metadata is provided in [`CITATION.cff`](https://github.com/DynamicsAndNeuralSystems/pyhctsa/blob/main/CITATION.cff).

## License

_pyhctsa_ is licensed under the [GNU General Public License v3.0 or later](https://github.com/DynamicsAndNeuralSystems/pyhctsa/blob/main/LICENSE).
Some features use bundled third-party code under GPL-compatible licenses ([`THIRD_PARTY_LICENSES.md`](https://github.com/DynamicsAndNeuralSystems/pyhctsa/blob/main/THIRD_PARTY_LICENSES.md)); full credits are on the [Acknowledgements](https://dynamicsandneuralsystems.github.io/pyhctsa/acknowledgements.html) page.

## About version 2

_pyhctsa_ 2.0 (November 2026) lives in a re-created repository with a fresh history, and the 1.x releases have been yanked.
Much of it was written with AI coding assistants (Anthropic's Claude) under the maintainers' direction, and verified against existing implementations or by direct tests rather than line-by-line human review.
See [About version 2](https://dynamicsandneuralsystems.github.io/pyhctsa/index.html#about-version-2) for details.
