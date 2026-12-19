"""The model catalog: committed meta.json files, model description, rows built from a model's splits."""
import numpy as np
import pytest

from lgbmbench import catalog, scenarios

IDS = catalog.all_ids()


def test_catalog_is_not_empty():
    assert len(IDS) > 200


@pytest.mark.parametrize("model_id", IDS)
def test_meta(model_id):
    m = catalog.meta(model_id)
    for key in ("source", "objective", "n_features", "n_trees", "model_sha256", "size_bytes"):
        assert key in m, key
    if not m.get("optional"):  # optional models may still be unpinned (hummingbird/espresso-v1)
        assert len(m["model_sha256"]) == 64
    if "rows" in m:
        assert m.get("data"), "a row pool needs input data"
        assert len(m["rows"]["content_sha256"]) == 64
        assert m["rows"]["n"] == catalog.POOL_ROWS or m["data"]["kind"] == "synth"


def test_unknown_model():
    with pytest.raises(ValueError, match="unknown model"):
        catalog.meta("no/such/model")


def test_describe(models):
    d = catalog.describe(models["multiclass"])
    assert d["objective"] == "multiclass"
    assert d["n_features"] == 8
    assert d["n_classes"] == 3
    assert d["n_trees"] == 20 * 3
    assert d["model_sha256"] == catalog.sha256(models["multiclass"])


def test_synthetic_rows(models):
    X = catalog.synthetic(models["regression"], 1000)
    assert X.shape == (1000, 8)
    assert np.array_equal(X, catalog.synthetic(models["regression"], 1000))  # seeded


def test_rows_sha256_is_about_content():
    rows, index = np.arange(6.0).reshape(3, 2), np.array([0, 2, 2, 1], dtype=np.int32)
    h = catalog.rows_sha256(rows, index)
    assert h == catalog.rows_sha256(rows.copy(order="F"), index.astype(np.int64))  # layout and dtype don't matter
    assert h != catalog.rows_sha256(rows, index[::-1])


def test_scenario_specs():
    assert scenarios.model_id("model:tabarena/MIC/c1,input=synthetic") == "tabarena/MIC/c1"
    assert scenarios.load_name("model:tabarena/MIC/c1") == "model:tabarena/MIC/c1"
    expanded = scenarios.expand("model:tabarena/MIC/*")
    assert expanded == [f"model:tabarena/MIC/{c}" for c in ("c1", "r147", "r184", "r77")]
    assert all(not catalog.meta(scenarios.model_id(s)).get("optional") for s in scenarios.expand("model:*/*"))
    with pytest.raises(ValueError):
        scenarios.expand("model:no/such/*")
