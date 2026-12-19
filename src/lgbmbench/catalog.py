"""Catalog of models: models/<source>/<name>/meta.json, committed, plus two files fetched on first use:

  model.txt   downloaded from the Hugging Face dataset HF_REPO at HF_REVISION, checked against meta.json's model_sha256
  rows.npz    a pool of POOL_ROWS input rows, rebuilt from the model's source data (data.py, downloads into raw/)
              and checked against meta.json's rows.content_sha256

meta.json says where the model came from, describes it (objective, features, trees, ...), and names its
input data. Models without input data get rows from their own split thresholds and category lists
(`synthetic(model, n)`). Nothing here trains a model (scripts/catalog/ does).

  lgbmbench catalog            list every model with its shape and input source
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

from lgbmbench.paths import MODELS, RAW, ROOT

ROWS_FILE = "rows.npz"
POOL_ROWS = 10_000  # rows per rows.npz; a campaign asking for more resamples them
HF_REPO = "jamblejoe/lgbmbench-models"  # model.txt files, same paths as models/
HF_REVISION = "897c38c28efa0ac3d41c14bd78277dc449ade337"  # pinned; bump after uploading new models


def all_ids():
    return sorted(p.parent.relative_to(MODELS).as_posix() for p in MODELS.glob("**/meta.json"))


def meta(model_id):
    path = MODELS / model_id / "meta.json"
    if not path.exists():
        raise ValueError(f"unknown model {model_id!r}; `lgbmbench catalog` lists them")
    return json.loads(path.read_text()) | dict(id=model_id)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest, sha=None):
    """Download url to dest once; check sha256 when given."""
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            urllib.request.urlretrieve(url, tmp)
        except Exception as e:
            raise RuntimeError(f"cannot download {url}: {e}") from e
        tmp.rename(dest)
    if sha and sha256(dest) != sha:
        raise RuntimeError(f"{dest}: sha256 mismatch (expected {sha}); delete it to download again")
    return dest


def hf_download(model_ids):
    """Download the model.txt of these models from HF_REPO into models/, in one call (parallel)."""
    ids = [i for i in model_ids if not (MODELS / i / "model.txt").exists() and "model_url" not in meta(i)]
    if not ids:
        return
    from huggingface_hub import snapshot_download
    print(f"downloading {len(ids)} model(s) from huggingface.co/datasets/{HF_REPO}", file=sys.stderr, flush=True)
    snapshot_download(HF_REPO, repo_type="dataset", revision=HF_REVISION, local_dir=MODELS,
                      allow_patterns=[f"{i}/model.txt" for i in ids])


def prefetch(model_ids):
    """Fetch the models and build the row pools of these models up front, so the benchmark runs undisturbed."""
    ids = sorted(set(model_ids))
    hf_download(ids)
    for i in ids:
        m = meta(i)
        model_path(m)
        if m.get("data") and "rows" in m:
            cached_rows(m)


def model_path(m):
    """Path of model.txt, downloaded on first use and checked against model_sha256. Models with `model_url`
    (not on HF_REPO, e.g. hummingbird) are downloaded from there into raw/models/."""
    if "model_url" in m:
        return fetch(m["model_url"], RAW / "models" / m["id"] / "model.txt", m.get("model_sha256"))
    local = MODELS / m["id"] / "model.txt"
    hf_download([m["id"]])
    if m.get("model_sha256") and sha256(local) != m["model_sha256"]:
        raise RuntimeError(f"{m['id']}: model.txt does not match model_sha256 in meta.json; delete it to download again")
    return local


def write_meta(model_id, model_file, **fields):
    """Write models/<id>/meta.json: the given provenance fields plus the model's shape (describe). For scripts/catalog/."""
    d = MODELS / model_id
    d.mkdir(parents=True, exist_ok=True)
    meta = fields | describe(model_file)
    (d / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{model_id}: {meta['objective']}, {meta['n_features']} features, {meta['n_trees']} trees, "
          f"{meta['size_bytes'] / 1e6:.2f} MB")
    return meta


# ---------------------------------------------------------------- model description

def describe(path):
    """Shape of a LightGBM text model, read from the file (no Booster needed, works on huge models)."""
    head, cat_feats, max_leaves, n_trees, linear = {}, set(), 0, 0, False
    with open(path) as f:
        for line in f:
            if line.startswith("Tree="):
                n_trees += 1
            elif line.startswith("num_leaves="):
                max_leaves = max(max_leaves, int(line[11:]))
            elif line.startswith("is_linear=1"):
                linear = True
            elif line.startswith("end of trees"):
                break
            elif n_trees == 0 and "=" in line:
                k, _, v = line.rstrip("\n").partition("=")
                head[k] = v
    for i, info in enumerate(head["feature_infos"].split()):
        if info != "none" and not info.startswith("["):
            cat_feats.add(i)
    return dict(objective=head["objective"].split()[0], n_features=int(head["max_feature_idx"]) + 1,
                n_classes=int(head.get("num_class", 1)), n_trees=n_trees, max_leaves=max_leaves,
                n_categorical_features=len(cat_feats), linear_tree=linear,
                size_bytes=Path(path).stat().st_size, model_sha256=sha256(path))


# ---------------------------------------------------------------- input rows

def synthetic(model, n, seed=2):
    """Rows built from the model itself. Numerical features: pick one of the intervals between the
    feature's split thresholds (each equally likely), then a uniform value inside it, so every split
    is exercised; 2 % NaN where a split routes NaN explicitly. Categorical features: uniform over the
    categories LightGBM saw in training. Unused features: their training [min, max], or 0."""
    rng = np.random.default_rng(seed)
    info = describe(model)
    nf = info["n_features"]
    thr, nan_feats = [set() for _ in range(nf)], set()
    feature_infos = None
    with open(model) as f:
        for line in f:
            if line.startswith("feature_infos="):
                feature_infos = line[14:].split()
            elif line.startswith("split_feature="):
                feats = [int(x) for x in line[14:].split()]
            elif line.startswith("decision_type="):
                dts = [int(x) for x in line[14:].split()]
            elif line.startswith("threshold="):
                ths = [float(x) for x in line[10:].split()]
            elif line.startswith("left_child="):  # comes after split_feature/decision_type/threshold
                for fe, dt, th in zip(feats, dts, ths):
                    if not dt & 1:
                        thr[fe].add(th)
                    if (dt >> 2) & 3 == 2:
                        nan_feats.add(fe)
            elif line.startswith("end of trees"):
                break
    X = np.zeros((n, nf))
    for j, fi in enumerate(feature_infos):
        if fi == "none":
            continue
        if not fi.startswith("["):
            X[:, j] = rng.choice([float(c) for c in fi.split(":")], n)
            continue
        lo, hi = (float(x) for x in fi[1:-1].split(":"))
        cuts = np.array(sorted(t for t in thr[j] if lo < t < hi))
        edges = np.concatenate([[lo], cuts, [hi]])
        k = rng.integers(0, len(edges) - 1, n)
        X[:, j] = edges[k] + rng.random(n) * (edges[k + 1] - edges[k])
        if j in nan_feats:
            X[rng.random(n) < 0.02, j] = np.nan
    return X


def rows_sha256(rows, index):
    """Hash of a row pool's content (not of the compressed file, which depends on the zlib version)."""
    h = hashlib.sha256(np.ascontiguousarray(rows, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(index, dtype="<i4").tobytes())
    return h.hexdigest()


def cached_rows(m):
    """The model's row pool: models/<id>/rows.npz, built from the source data on first use (data.build_rows)."""
    path = MODELS / m["id"] / ROWS_FILE
    if path.exists():
        with np.load(path) as z:
            rows, index = z["rows"], z["index"]
    else:
        from lgbmbench import data  # pandas, downloads: only when a pool has to be built
        print(f"{m['id']}: building its input rows from {m['data']['kind']} data", file=sys.stderr, flush=True)
        rows, index = data.build_rows(m)
    expected = m.get("rows", {}).get("content_sha256")
    if expected and rows_sha256(rows, index) != expected:
        raise RuntimeError(f"{m['id']}: its rebuilt input rows differ from the ones in meta.json (did the source data "
                           f"change?); delete {path.relative_to(ROOT)} to rebuild")
    return rows[index]


def rows(m, n, input="auto", seed=0):
    """-> (X with n rows, float64 C-contiguous; info dict). `auto`/`real`: the model's row pool (its first n rows,
    or n rows resampled from it with replacement if it has fewer); `synthetic`: rows from the model's splits."""
    model = model_path(m)
    missing = None
    if input == "auto" and m.get("data") and "rows" not in m:  # input data named, but no pool recorded yet
        missing = f"no row pool in meta.json (record one with `lgbmbench rows {m['id']}`)"
        print(f"warning: {m['id']}: {missing}; using rows built from its splits", file=sys.stderr)
    elif input in ("auto", "real") and m.get("data"):
        X = cached_rows(m)
        X = X[:n] if n <= len(X) else X[np.random.default_rng(seed).integers(0, len(X), n)]
        kind = "synthetic" if m["data"]["kind"] == "synth" else "real"
        return np.ascontiguousarray(X), dict(input=kind, data=m["data"])
    if input == "real":
        raise ValueError(f"{m['id']} has no real input data; use input=synthetic")
    return np.ascontiguousarray(synthetic(model, n)), dict(input="synthetic") | (
        dict(real_data_unavailable=missing) if missing else {})


def main(argv=None, prog=None):
    argparse.ArgumentParser(prog=prog, description="List every model with its shape and input source.").parse_args(argv)
    print(f"{'id':42} {'objective':14} {'feat':>5} {'cat':>4} {'trees':>6} {'leaves':>6} {'MB':>7}  input")
    for i in all_ids():
        m = meta(i)
        src = (m["data"]["kind"] if m.get("data") else "from splits") + (
            f" (model from {m['model_url'].split('/')[2]})" if "model_url" in m else "")
        v = lambda k: "?" if m.get(k) is None else m[k]
        print(f"{i:42} {m['objective']:14} {v('n_features'):>5} {v('n_categorical_features'):>4} {v('n_trees'):>6} "
              f"{v('max_leaves'):>6} {m['size_bytes'] / 1e6:7.2f}  {src}" + ("  [optional]" if m.get("optional") else ""))
