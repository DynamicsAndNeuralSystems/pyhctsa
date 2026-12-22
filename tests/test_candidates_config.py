"""The packaged candidates configuration: features not yet in the default set."""
import logging
from pathlib import Path

import numpy as np
import yaml

import pyhctsa
from pyhctsa.calculator import FeatureCalculator

_CONFIGS = Path(pyhctsa.__file__).resolve().parent / "configurations"


def _load(name):
    with open(_CONFIGS / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_named_configs_load_the_packaged_files():
    assert FeatureCalculator("default")._config_sha256 == FeatureCalculator()._config_sha256
    calc = FeatureCalculator("candidates")
    assert Path(calc.config_path) == _CONFIGS / "candidates.yaml"
    assert len(calc.feature_funcs) > 0


def test_candidate_labels_are_new():
    # a candidate's features add columns to the default set's, never replace them
    default = set(FeatureCalculator().feature_funcs)
    assert not default & set(FeatureCalculator("candidates").feature_funcs)


def test_candidates_name_their_hctsa_function_or_the_entry_they_vary():
    default = {name for fns in _load("feature_config.yaml").values() for name in fns}
    candidates = _load("candidates.yaml")
    default_modules = _load("feature_config.yaml")
    for module, fns in candidates.items():
        for name, meta in fns.items():
            assert name not in default_modules.get(module, {}), f"{module}.{name} is already in the default set"
            if not meta.get("legacy_name"):
                assert meta.get("variant_of") in default | set(fns) - {name}, \
                    f"{module}.{name}: variant_of must name another entry"


def test_candidates_compute():
    logging.getLogger("pyhctsa").setLevel(logging.ERROR)
    rng = np.random.default_rng(0)
    y = np.sin(np.arange(2000) / 7) + 0.3 * rng.standard_normal(2000)
    calc = FeatureCalculator("candidates")
    res = calc.extract(y)
    assert res.shape[0] == 1 and res.shape[1] >= len(calc.feature_funcs)
    assert calc.errors.empty
    assert res.notna().all().all()
