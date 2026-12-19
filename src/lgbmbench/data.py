"""Input data for catalog models: download it from its original source, encode it, draw the row pool.

catalog.py calls build_rows() the first time a model's rows are needed and caches them in models/<id>/rows.npz
(not committed: the rows are rebuilt from the source, so the repository redistributes no dataset). The training
scripts in scripts/catalog/ use the same functions. Downloads go to raw/, once.

    lgbmbench rows 'tabarena/heloc/*'    build these models' pools and record their hashes in meta.json
    lgbmbench rows --all                 every model with input data

The pool is catalog.POOL_ROWS rows drawn with replacement from the model's real data, seed 0, or, for synth models,
their Gaussian rows. rows.npz holds the distinct source rows (`rows`, float64) and, per pool row, its index into
them (`index`); the pool is rows[index]. meta.json["rows"]["content_sha256"] is the hash of both arrays
(catalog.rows_sha256), so a rebuilt pool is checked against the one the published results used.

Data kinds (meta["data"]["kind"]):
  openml              OpenML dataset by id, downloaded as parquet into raw/openml/
  lightgbm_example    a file from LightGBM's examples/ at a pinned commit, into raw/lightgbm/<commit>/
  lleaves_benchmark   a file from lleaves' benchmark_data.zip (Backblaze), into raw/lleaves/
  synth               Gaussian rows of a synth model (scripts/catalog/train_synth.py); nothing to download
Downloaded files are verified against sha256 when meta.json pins one.
"""
import argparse
import fnmatch
import io
import json
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from lgbmbench import catalog
from lgbmbench.paths import RAW

LLEAVES_ZIP = "https://f003.backblazeb2.com/file/lleaves-benchmark/benchmark_data.zip"


def openml_frame(data_id):
    url = f"https://www.openml.org/api/v1/json/data/{data_id}"
    with urllib.request.urlopen(url) as r:
        pq = json.load(r)["data_set_description"]["parquet_url"]
    return pd.read_parquet(catalog.fetch(pq, RAW / "openml" / f"{data_id}.pq"))


def is_categorical(s):
    return isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object or pd.api.types.is_string_dtype(s)


def encode(df, how="codes"):
    """All columns to float64. Categorical/string columns: `codes` = pandas category codes (NaN stays NaN),
    `factorize` = codes in order of first appearance (what lleaves used for its airline model).
    Datetimes become seconds since the epoch, booleans 0/1."""
    out = {}
    for c in df.columns:
        s = df[c]
        if is_categorical(s):
            if how == "factorize":
                codes = pd.factorize(s.astype(str))[0]
            else:
                codes = s.astype("category").cat.codes.to_numpy()
            out[c] = np.where(codes < 0, np.nan, codes).astype("float64")
        elif pd.api.types.is_datetime64_any_dtype(s):
            out[c] = (s.astype("int64") / 1e9).where(s.notna()).astype("float64")
        else:
            out[c] = s.astype("float64")
    return pd.DataFrame(out, index=df.index)


def openml_features(d):
    """Feature frame for an `openml` data spec, in the column order the model was trained with."""
    df = openml_frame(d["data_id"])
    df = df.drop(columns=[d["target"], *d.get("drop", [])])
    if "columns" in d:
        df = df[d["columns"]]
    X = encode(df, d.get("categorical", "codes"))
    if d.get("standardize"):  # population std, as sklearn's StandardScaler
        X = (X - X.mean()) / X.std(ddof=0)
    return X


def nyc_features(df):
    """lleaves' NYC-taxi feature engineering (benchmarks/train_NYC_model.py)."""
    lat1, lng1, lat2, lng2 = (np.radians(df[c]) for c in
                              ("pickup_latitude", "pickup_longitude", "dropoff_latitude", "dropoff_longitude"))
    hav = np.sin(lat2 / 2 - lat1 / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(lng2 / 2 - lng1 / 2) ** 2
    t = df["tpep_pickup_datetime"].dt
    return pd.DataFrame({"passenger_count": df["passenger_count"], "dow": t.dayofweek, "hour": t.hour,
                         "minute": t.minute, "haversine": 2 * 6371 * np.arcsin(np.sqrt(hav))}).astype("float64")


def lleaves_features(d):
    z = catalog.fetch(LLEAVES_ZIP, RAW / "lleaves" / "benchmark_data.zip", d.get("zip_sha256"))
    with zipfile.ZipFile(z) as zf:
        name = next(n for n in zf.namelist() if n.rsplit("/", 1)[-1] == d["file"])
        raw = io.BytesIO(zf.read(name))
    df = pd.read_csv(raw) if d["file"].endswith(".csv") else pd.read_parquet(raw)
    return nyc_features(df) if d.get("transform") == "nyc" else df.astype("float64")


def lightgbm_example_features(d, n_features):
    url = f"https://raw.githubusercontent.com/microsoft/LightGBM/{d['commit']}/{d['file']}"
    path = catalog.fetch(url, RAW / "lightgbm" / d["commit"][:12] / d["file"], d.get("sha256"))
    if d["format"] == "svmlight":
        from sklearn.datasets import load_svmlight_file
        X, _ = load_svmlight_file(str(path), n_features=n_features, zero_based=True)
        return pd.DataFrame(X.toarray())
    return pd.read_csv(path, sep="\t", header=None).iloc[:, 1:]  # column 0 is the label


def synth_features(rng, n, features, nan, cat):
    """Rows of a synth model: standard normal; the first `cat` columns are categorical codes 0..19."""
    X = rng.standard_normal((n, features))
    X[:, :cat] = rng.integers(0, 20, (n, cat))
    X[rng.random(X.shape) < nan] = np.nan
    return X


def real_rows(m):
    """All rows of a model's input data, float64 array in the model's feature order."""
    d = m["data"]
    if d["kind"] == "openml":
        X = openml_features(d)
    elif d["kind"] == "lleaves_benchmark":
        X = lleaves_features(d)
    elif d["kind"] == "lightgbm_example":
        X = lightgbm_example_features(d, m["n_features"])
    elif d["kind"] == "synth":
        return synth_features(np.random.default_rng(2), catalog.POOL_ROWS, d["features"], d["nan"], d["cat"])
    else:
        raise ValueError(f"unknown data kind {d['kind']!r}")
    X = X.to_numpy(np.float64)
    if m.get("n_features") and X.shape[1] != m["n_features"]:
        raise ValueError(f"{m['id']}: data has {X.shape[1]} features, model {m['n_features']}")
    return X


def pool(m, seed=0):
    """-> (distinct rows, index): the model's row pool is rows[index]."""
    X = real_rows(m)
    if m["data"]["kind"] == "synth":
        return X, np.arange(len(X), dtype=np.int32)
    pick = np.random.default_rng(seed).integers(0, len(X), catalog.POOL_ROWS)
    used, index = np.unique(pick, return_inverse=True)
    return np.ascontiguousarray(X[used]), index.astype(np.int32)


def build_rows(m):
    """Build the model's row pool from its source data and write models/<id>/rows.npz. -> (rows, index)"""
    rows, index = pool(m)
    buf = io.BytesIO()
    np.savez_compressed(buf, rows=rows, index=index)
    path = catalog.MODELS / m["id"] / catalog.ROWS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(buf.getvalue())
    tmp.replace(path)
    return rows, index


def record_rows(model_id):
    """Build the model's row pool and record its size and content_sha256 in meta.json, which every later
    rebuild (catalog.cached_rows) is checked against. Run it after adding a model or changing its data spec."""
    m = catalog.meta(model_id)
    rows, index = build_rows(m)
    meta_path = catalog.MODELS / model_id / "meta.json"
    stored = json.loads(meta_path.read_text())
    stored["rows"] = dict(n=len(index), distinct=len(rows), content_sha256=catalog.rows_sha256(rows, index))
    meta_path.write_text(json.dumps(stored, indent=1) + "\n")
    print(f"{model_id}: {len(index)} rows ({len(rows)} distinct)", flush=True)


def main(argv=None, prog=None):
    ap = argparse.ArgumentParser(prog=prog, description=record_rows.__doc__)
    ap.add_argument("ids", nargs="*", help="model ids or globs")
    ap.add_argument("--all", action="store_true", help="every model with input data")
    args = ap.parse_args(argv)
    if not (args.ids or args.all):
        ap.error("give model ids/globs or --all")
    ids = [i for i in catalog.all_ids() if catalog.meta(i).get("data")
           and (args.all or any(fnmatch.fnmatchcase(i, p) for p in args.ids))]
    failed = []
    for i in ids:
        try:
            record_rows(i)
        except Exception as e:  # download failed, ...: report, go on with the others
            failed.append(i)
            print(f"{i}: FAILED {type(e).__name__}: {e}", flush=True)
    if failed:
        print(f"{len(failed)} failed: {' '.join(failed)}")
        return 1
