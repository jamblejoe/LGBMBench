"""Train synthetic models of a chosen shape into models/synth/<name>/ (model.txt, meta.json, rows.npz; upload model.txt to Hugging Face, see README).

  uv run scripts/catalog/train_synth.py synth:trees=50,leaves=15,features=10
  uv run scripts/catalog/train_synth.py synth:trees=500,leaves=255,features=100,obj=binary synth:trees=1000

Each model is trained on 100,000 random rows of that shape (seed 1); its benchmark rows are fresh random
rows of the same shape (seed 2). Parameters and defaults: scenarios.SYNTH_DEFAULTS. A campaign refers to the
model by the same spec (`synth:...`); `lgbmbench run` loads it from models/synth/ and does not train.
"""
import argparse

import lightgbm as lgb
import numpy as np

from lgbmbench import catalog, scenarios
from lgbmbench.catalog import write_meta
from lgbmbench.data import record_rows, synth_features


def train(spec):
    name, p = scenarios.synth_params(spec)
    model_id = scenarios.synth_id(name)
    rng = np.random.default_rng(1)
    trees, leaves, features, nan, cat, obj = (p[k] for k in ("trees", "leaves", "features", "nan", "cat", "obj"))
    X = synth_features(rng, 100_000, features, nan, cat)
    Z = np.nan_to_num(X)
    f = Z[:, cat:] @ rng.standard_normal(features - cat) / np.sqrt(features) + np.sin(Z[:, -1] * Z[:, -2])
    f += (Z[:, :cat] % 3 == 0).sum(1) * 0.3 + 0.3 * rng.standard_normal(len(f))
    y = {"regression": lambda: f, "binary": lambda: f > 0, "poisson": lambda: rng.poisson(np.exp(f / 2)),
         "multiclass": lambda: np.digitize(f, [-0.5, 0.5])}[obj]()
    params = dict(objective=obj, num_leaves=leaves, learning_rate=0.05, min_data_in_leaf=5, max_bin=255,
                  verbose=-1, seed=0, deterministic=True, force_row_wise=True)
    if obj == "multiclass":
        params["num_class"] = 3
    ds = lgb.Dataset(X, y, categorical_feature=list(range(cat)))
    dest = catalog.MODELS / model_id / "model.txt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    lgb.train(params, ds, num_boost_round=trees).save_model(dest)
    write_meta(model_id, dest, source="synthetic", license="ours", notes=name,
               trained_with=dict(lightgbm=lgb.__version__, params=params, num_boost_round=trees),
               data=dict(kind="synth", features=features, nan=nan, cat=cat))
    record_rows(model_id)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("specs", nargs="+", help="synth:trees=...,leaves=...,features=...,nan=...,cat=...,obj=...")
    for spec in ap.parse_args().specs:
        train(spec)
