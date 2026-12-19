"""Register the Hummingbird web-content-extraction classifier (~106 MB model.txt on Hugging Face).

  uv run scripts/catalog/import_hummingbird.py [--revision <commit>]

Not in the LGBMBench model dataset: meta.json holds `model_url` (a pinned revision) and the model is
downloaded from its own repository (Apache-2.0) into raw/models/ on first use. Marked `optional`: globs such as model:* skip it; name it
explicitly (model:hummingbird/espresso-v1). No public input data: it runs on synthetic rows.
Run it to pin a new revision, sha256 and the model's shape.
"""
import argparse
import json
import urllib.request

from lgbmbench import catalog
from lgbmbench.catalog import write_meta

REPO = "feyninc/hummingbird-espresso-v1"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision", help="commit to pin; default: the repo's current main")
    args = ap.parse_args()
    rev = args.revision
    if not rev:
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}") as r:
            rev = json.load(r)["sha"]
    url = f"https://huggingface.co/{REPO}/resolve/{rev}/model.txt"
    model_id = "hummingbird/espresso-v1"
    dest = catalog.RAW / "models" / model_id / "model.txt"
    catalog.fetch(url, dest)
    write_meta(model_id, dest, source="huggingface", origin=f"https://huggingface.co/{REPO}/tree/{rev}",
               license="Apache-2.0", model_url=url, optional=True, data=None,
               notes="binary classifier, keep/discard per HTML block (WebMainBench + Common Crawl)")
    m = catalog.meta(model_id)
    (catalog.MODELS / model_id / "meta.json").write_text(json.dumps(
        {k: v for k, v in m.items() if k != "id"} | dict(model_sha256=catalog.sha256(dest)), indent=1) + "\n")
