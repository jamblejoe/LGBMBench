"""Shared fixtures: tiny LightGBM models trained on random data, so no test needs the network."""
import lightgbm as lgb
import numpy as np
import pytest


def train(path, objective, n_classes=1, n_features=8, trees=20, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((500, n_features))
    if objective == "multiclass":
        y = rng.integers(0, n_classes, 500)
    elif objective == "binary":
        y = (X[:, 0] + rng.standard_normal(500) > 0).astype(int)
    else:
        y = X @ rng.standard_normal(n_features) + rng.standard_normal(500)
    params = dict(objective=objective, num_leaves=7, min_data_in_leaf=5, verbose=-1, seed=seed, deterministic=True)
    if objective == "multiclass":
        params["num_class"] = n_classes
    lgb.train(params, lgb.Dataset(X, y), num_boost_round=trees).save_model(str(path))
    return path


@pytest.fixture(scope="session")
def models(tmp_path_factory):
    """{objective: path to model.txt}"""
    d = tmp_path_factory.mktemp("models")
    return {"regression": train(d / "regression.txt", "regression"),
            "binary": train(d / "binary.txt", "binary"),
            "multiclass": train(d / "multiclass.txt", "multiclass", n_classes=3)}


@pytest.fixture(scope="session")
def X():
    return np.random.default_rng(1).standard_normal((200, 8))
