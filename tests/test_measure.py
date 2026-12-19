"""The measurements, run with lightgbm only and tiny budgets."""
import lightgbm as lgb
import numpy as np
import pytest

from lgbmbench import measure

CAMPAIGN = dict(threads=[1], batches=[1, 50], skip_cells=[], min_calls=3, max_calls=20, budget_s=0.01,
                setup_repeats=1, cold_repeats=1, reuse_builds=False, setup_timeout_s=120)


def test_correctness(models, X):
    handles = measure.load("lightgbm", models["binary"], None, [1])
    ref = lgb.Booster(model_file=str(models["binary"])).predict(X)
    row = measure.correctness("lightgbm", handles, X, ref)
    assert row == dict(engine="lightgbm", exact=True, max_abs_err=0.0, max_rel_err=0.0)
    row = measure.correctness("lightgbm", handles, X, ref + 1e-3)
    assert not row["exact"] and row["max_abs_err"] == pytest.approx(1e-3)
    with pytest.raises(ValueError, match="output shape"):
        measure.correctness("lightgbm", handles, X, np.zeros(len(X) + 1))


def test_runtime(models, X):
    handles = {"lightgbm": measure.load("lightgbm", models["regression"], None, [1])}
    rows, failures = measure.runtime(handles, X, CAMPAIGN | dict(skip_cells=[[1, 50]]))
    assert failures == []
    assert [(r["threads"], r["batch"]) for r in rows] == [(1, 1)]
    assert rows[0]["calls"] >= CAMPAIGN["min_calls"]
    assert 0 < rows[0]["min_s"] <= rows[0]["median_s"] <= rows[0]["p99_s"]


def test_setup_in_fresh_process(models, X, tmp_path):
    rows, out = measure.setup("lightgbm", models["regression"], X[:1], CAMPAIGN, tmp_path)
    assert [r["start"] for r in rows] == ["warm"]  # lightgbm has no compile step, so no cold start
    assert set(rows[0]) >= {"import", "load", "first_predict", "second_predict"}
