"""Train the models of LightGBM's examples/ (MIT) with their train.conf, into models/lightgbm/.

  uv run scripts/catalog/train_lgbm_examples.py

The configs are what the LightGBM CLI would run; here the Python package trains them (same library),
with the test file as validation set (multiclass uses it for early stopping) and seed=0, deterministic=True.
Benchmark input: the example's .test file. parallel_learning/ is left out: it is the binary example again,
trained feature-parallel.
"""

import lightgbm as lgb

from lgbmbench import catalog
from lgbmbench.catalog import write_meta
from lgbmbench.data import record_rows

COMMIT = "b892602e2ca4cd79dfe5439c7c35fa1b4ab61567"  # microsoft/LightGBM master, 2026-11-19
DROP = {"task", "data", "valid_data", "output_model", "metric_freq", "is_training_metric", "num_machines",
        "local_listen_port", "machine_list_file", "use_two_round_loading", "is_save_binary_file"}
SIDE = (".weight", ".query", ".init")  # LightGBM loads <data><suffix> automatically when it exists

EXAMPLES = {  # name: (example dir, config, train file, test file, test file format)
    "binary_classification": ("binary_classification", "train.conf", "binary.train", "binary.test", "tsv"),
    "binary_classification_linear": ("binary_classification", "train_linear.conf", "binary.train", "binary.test", "tsv"),
    "regression": ("regression", "train.conf", "regression.train", "regression.test", "tsv"),
    "multiclass_classification": ("multiclass_classification", "train.conf", "multiclass.train", "multiclass.test", "tsv"),
    "lambdarank": ("lambdarank", "train.conf", "rank.train", "rank.test", "svmlight"),
    "xendcg": ("xendcg", "train.conf", "rank.train", "rank.test", "svmlight"),
}


def get(path, required=True):
    url = f"https://raw.githubusercontent.com/microsoft/LightGBM/{COMMIT}/{path}"
    try:
        return catalog.fetch(url, catalog.RAW / "lightgbm" / COMMIT[:12] / path)
    except RuntimeError:
        if required:
            raise


def conf(path):
    params = {}
    for line in path.read_text().splitlines():
        k, eq, v = line.split("#")[0].partition("=")
        if eq and k.strip() not in DROP:
            params[k.strip()] = num(v.strip())
    return params


def num(v):
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v, v)


if __name__ == "__main__":
    for name, (ex, cfg, train, test, fmt) in EXAMPLES.items():
        params = conf(get(f"examples/{ex}/{cfg}")) | dict(seed=0, deterministic=True, verbose=-1)
        files = {}
        for f in (train, test):
            files[f] = get(f"examples/{ex}/{f}")
            for s in SIDE:
                get(f"examples/{ex}/{f}{s}", required=False)
        ds = lgb.Dataset(str(files[train]), params=params)
        valid = lgb.Dataset(str(files[test]), reference=ds)
        booster = lgb.train(params, ds, valid_sets=[valid])
        dest = catalog.MODELS / "lightgbm" / name / "model.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        booster.save_model(dest)
        write_meta(f"lightgbm/{name}", dest, source="lightgbm-examples", license="MIT",
                   origin=f"https://github.com/microsoft/LightGBM/tree/{COMMIT}/examples/{ex}/{cfg}",
                   trained_with=f"lightgbm {lgb.__version__}, params from {cfg} + seed=0, deterministic=true",
                   data=dict(kind="lightgbm_example", commit=COMMIT, file=f"examples/{ex}/{test}", format=fmt,
                             sha256=catalog.sha256(files[test])))
        record_rows(f"lightgbm/{name}")
