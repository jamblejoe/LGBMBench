"""Every installed engine goes through its phases (import, compile, load, predict) on a small regression model
and has to agree with lightgbm. Engines whose package is not installed are skipped."""
import shutil
from importlib.metadata import PackageNotFoundError, version

import lightgbm as lgb
import numpy as np
import pytest

from lgbmbench.engines import ENGINES


def installed(engine):
    try:
        version(engine.package)
        return True
    except PackageNotFoundError:
        return False


@pytest.mark.parametrize("name", sorted(ENGINES))
def test_engine_matches_lightgbm(name, models, X, tmp_path):
    engine = ENGINES[name]
    if not installed(engine):
        pytest.skip(f"{engine.package} is not installed")
    for program in engine.programs:
        if not shutil.which(program):
            pytest.skip(f"needs {program}")
    model = models["regression"]
    engine.import_()
    if engine.compile:
        engine.compile(model, tmp_path)
    handle = engine.load(model, tmp_path, 1)
    got = np.asarray(engine.predict(handle, X, 1)).reshape(-1)
    want = lgb.Booster(model_file=str(model)).predict(X)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)  # some engines predict in float32


def test_engine_registry():
    for name, engine in ENGINES.items():
        assert engine.name == name
        assert engine.package
    assert "lightgbm" in ENGINES  # the reference
