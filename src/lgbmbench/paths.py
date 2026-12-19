"""Where LGBMBench keeps its files: all in the repository checkout (ROOT), or in LGBMBENCH_ROOT if that is set.

    campaigns/   what to measure (committed)
    models/      meta.json per model (committed); model.txt and rows.npz, fetched on first use (catalog.py)
    results/     one JSON file per run, and the Markdown pages report.py renders from them (committed)
    raw/         downloaded source data (data.py)
    build/       compiled models while a campaign runs, or kept with --reuse-builds
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("LGBMBENCH_ROOT") or Path(__file__).resolve().parents[2])
CAMPAIGNS = ROOT / "campaigns"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
RAW = ROOT / "raw"
BUILD = ROOT / "build"
