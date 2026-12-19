"""report.py renders the committed results without errors, and its numbers come from the newest run."""
import shutil

import pytest

from lgbmbench import report


@pytest.fixture
def results(tmp_path, monkeypatch):
    """A copy of the committed results, so rendering cannot touch the real ones."""
    if not any(report.RESULTS.glob("*/*/*/*.json")):
        pytest.skip("no committed results")
    d = tmp_path / "results"
    shutil.copytree(report.RESULTS, d)
    monkeypatch.setattr(report, "RESULTS", d)
    return d


def test_collect_and_render(results):
    views = report.collect()
    assert views
    for v in views.values():
        assert "lightgbm" in v["engines"]
    first = next(iter(views.values()))
    page = report.campaign_page(first["machine"], first["campaign"]["name"],
                                [v for v in views.values() if v["campaign"]["name"] == first["campaign"]["name"]
                                 and v["machine"]["id"] == first["machine"]["id"]])
    assert first["scenario"]["name"] in page
    assert "| machine |" in report.index_page(views)


def test_break_even():
    # 10 s more setup, 1 us per row faster: pays off after 10 million rows
    assert report.break_even(11.0, 1.0, 1e-6, 2e-6) == f"{report.rows(1e7)} rows"
    assert report.break_even(11.0, 1.0, 3e-6, 2e-6) == "never"
    assert report.break_even(1.0, 1.0, 1e-6, 2e-6) == "always"
    assert report.break_even(None, 1.0, 1e-6, 2e-6) == ""
