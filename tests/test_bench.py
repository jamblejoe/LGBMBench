"""Campaign loading and the paths of results files."""
import os
from argparse import Namespace

import pytest

from lgbmbench import bench

CAMPAIGNS = bench.ROOT / "campaigns"


def args(**kw):
    return Namespace(**dict(engines=None, reuse_builds=False) | kw)


def write(tmp_path, text, name="c.toml"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_defaults_and_reference_first(tmp_path):
    p = write(tmp_path, 'scenarios = ["synth:trees=5"]\nengines = ["treelite_gtil", "lightgbm"]\n'
                        'threads = [1, "all"]\nbatches = [1, 100]\n')
    c = bench.load_campaign(p, args())
    assert c["name"] == "c"
    assert c["engines"] == ["lightgbm", "treelite_gtil"]
    assert c["threads"] == [1, os.cpu_count()]
    assert c["cold_repeats"] == c["setup_repeats"] == bench.DEFAULTS["setup_repeats"]
    assert c["budget_s"] == bench.DEFAULTS["budget_s"]


def test_overrides(tmp_path):
    p = write(tmp_path, 'scenarios = []\nengines = ["lleaves"]\nthreads = [1]\nbatches = [1]\n'
                        'setup_repeats = 2\nskip_cells = [["all", 1]]\n')
    c = bench.load_campaign(p, args(engines=["onnxruntime"], reuse_builds=True))
    assert c["engines"] == ["lightgbm", "onnxruntime"]
    assert c["reuse_builds"] is True
    assert c["cold_repeats"] == 2
    assert c["skip_cells"] == [[os.cpu_count(), 1]]


@pytest.mark.parametrize("path", sorted(CAMPAIGNS.glob("*.toml")), ids=lambda p: p.stem)
def test_committed_campaigns_load(path):
    c = bench.load_campaign(path, args())
    assert c["engines"][0] == "lightgbm"
    assert c["scenarios"] and c["threads"] and c["batches"]


def test_results_path():
    p = bench.results_path("intel-6-207-4cpu", "smoke", "model:tabarena/MIC/c1", "2026-12-01T10:20:30+00:00")
    assert p.relative_to(bench.ROOT).as_posix() == "results/intel-6-207-4cpu/smoke/model_tabarena_MIC_c1/20261201-102030.json"
