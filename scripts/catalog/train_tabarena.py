"""Retrain LightGBM models on the TabArena-v0.1 datasets with TabArena's LightGBM configurations.

  uv run scripts/catalog/train_tabarena.py                       # all 51 datasets, configs c1 + 3 picked random ones
  uv run scripts/catalog/train_tabarena.py --datasets diamonds,houses --configs c1,r17

What TabArena does (autogluon/tabarena, models/lightgbm/hpo.py; AutoGluon's LGBModel):
  - c1 is AutoGluon's default (learning_rate 0.05); r1..r200 are drawn from TabArena's search space with
    ConfigSpace, seed 1234 (regenerated here; ConfigSpace 1.2 as TabArena pins >=1.2,<2).
  - up to 10,000 rounds, adaptive early stopping on a validation split, with the task's metric
    (roc_auc / log_loss / rmse).
  - 8-fold bagging: 8 models per config, each trained on 7/8 of the data and early-stopped on the other 1/8.
What we do: one such bag member. Train on 7/8, early-stop on 1/8 (seed 0, stratified for classification),
on all of the dataset's rows (no test split is needed for an inference benchmark). Categorical columns are
pandas category codes with LightGBM's native categorical splits, as AutoGluon passes them.
By default each dataset gets c1 plus the random configs at the 10th, 50th and 90th percentile of
num_leaves among r1..r200, so tree size varies.

Writes models/tabarena/<dataset>/<config>/{model.txt,meta.json,rows.npz}; the task list is cached in
scripts/catalog/tabarena_tasks.csv (from TabArena's TabArena-v0.1_tasks_metadata.csv plus OpenML's dataset ids).
"""
import argparse
import csv
import json
import urllib.request
from pathlib import Path

import lightgbm as lgb
import numpy as np

from lgbmbench import catalog
from lgbmbench.catalog import write_meta
from lgbmbench.data import encode, is_categorical, openml_frame, record_rows

TABARENA_COMMIT = "976575ef23553e6888745c5fb1883977e777a932"
TASKS = Path(__file__).parent / "tabarena_tasks.csv"
METRIC = {"roc_auc": "auc", "log_loss": "multi_logloss", "rmse": "rmse"}
OBJECTIVE = {"binary": "binary", "multiclass": "multiclass", "regression": "regression"}


def search_space_configs(n=200):
    """TabArena's LightGBM search space (models/lightgbm/hpo.py), same seed."""
    from ConfigSpace import Categorical, ConfigurationSpace, Float, Integer
    space = ConfigurationSpace(space=[
        Float("learning_rate", (5e-3, 1e-1), log=True),
        Float("feature_fraction", (0.4, 1.0)),
        Float("bagging_fraction", (0.7, 1.0)),
        Categorical("bagging_freq", [1]),
        Integer("num_leaves", (2, 200), log=True),
        Integer("min_data_in_leaf", (1, 64), log=True),
        Categorical("extra_trees", [False, True]),
        Integer("min_data_per_group", (2, 100), log=True),
        Float("cat_l2", (5e-3, 2), log=True),
        Float("cat_smooth", (1e-3, 100), log=True),
        Integer("max_cat_to_onehot", (8, 100), log=True),
        Float("lambda_l1", (1e-4, 1.0)),
        Float("lambda_l2", (1e-4, 2.0)),
    ], seed=1234)
    to_py = lambda v: v.item() if hasattr(v, "item") else v
    configs = {"c1": {}}
    for i, c in enumerate(space.sample_configuration(n)):
        configs[f"r{i + 1}"] = {k: to_py(v) for k, v in dict(c).items()}
    return configs


def default_picks(configs):
    """r-configs at the 10th, 50th, 90th percentile of num_leaves (ties: lowest index)."""
    rs = sorted((c["num_leaves"], int(k[1:]), k) for k, c in configs.items() if k != "c1")
    return ["c1"] + [rs[int(q * (len(rs) - 1))][2] for q in (0.1, 0.5, 0.9)]


def tasks():
    if not TASKS.exists():
        url = (f"https://raw.githubusercontent.com/autogluon/tabarena/{TABARENA_COMMIT}/packages/tabarena/src/tabarena/"
               "benchmark/task/metadata/sources/data/TabArena-v0.1_tasks_metadata.csv")
        with urllib.request.urlopen(url) as r:
            rows = list(csv.DictReader(r.read().decode().splitlines()))
        seen = {}
        for x in rows:
            if x["dataset_name"] in seen:
                continue
            with urllib.request.urlopen(f"https://www.openml.org/api/v1/json/task/{x['task_id_str']}") as r:
                src = next(i for i in json.load(r)["task"]["input"] if i["name"] == "source_data")["data_set"]
            seen[x["dataset_name"]] = dict(dataset=x["dataset_name"], task_id=x["task_id_str"],
                                           data_id=src["data_set_id"], target=x["target_name"],
                                           problem_type=x["problem_type"], eval_metric=x["eval_metric"])
        with open(TASKS, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(next(iter(seen.values()))))
            w.writeheader()
            w.writerows(seen.values())
    return list(csv.DictReader(open(TASKS)))


class AdaptiveEarlyStopping:
    """AutoGluon's adaptive early stopping: patience = max(min_patience, round(0.3 * best_round + 20)),
    min_patience = max(20, round(300 * min(1, 10000 / n_train)))."""
    order = 30

    def __init__(self, n_train):
        self.min_patience = max(20, round(300 * min(1.0, 10_000 / n_train)))
        self.best, self.best_iter, self.best_list = None, 0, None

    def __call__(self, env):
        _, name, score, higher_better = env.evaluation_result_list[0]
        if self.best is None or (score > self.best if higher_better else score < self.best):
            self.best, self.best_iter, self.best_list = score, env.iteration, env.evaluation_result_list
        elif env.iteration - self.best_iter >= max(self.min_patience, round(0.3 * self.best_iter + 20)):
            raise lgb.callback.EarlyStopException(self.best_iter, self.best_list)


def split(y, classification, seed=0, k=8):
    """Indices of a 1/k validation fold, stratified by class for classification."""
    rng = np.random.default_rng(seed)
    if not classification:
        idx = rng.permutation(len(y))
        return idx[len(y) // k:], idx[:len(y) // k]
    val = np.concatenate([rng.permutation(np.flatnonzero(y == c))[::k] for c in np.unique(y)])
    mask = np.zeros(len(y), bool)
    mask[val] = True
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def train(task, name, hp, threads):
    df = openml_frame(task["data_id"])
    y_raw = df.pop(task["target"])
    X = encode(df)
    cat = [c for c in df.columns if is_categorical(df[c])]
    pt = task["problem_type"]
    if pt == "regression":
        y = y_raw.astype("float64").to_numpy()
    else:
        y = y_raw.astype("category").cat.codes.to_numpy()
    tr, va = split(y, pt != "regression")
    params = dict(objective=OBJECTIVE[pt], metric=METRIC[task["eval_metric"]], learning_rate=0.05, verbose=-1,
                  seed=0, deterministic=True, num_threads=threads) | hp
    if pt == "multiclass":
        params["num_class"] = int(y.max()) + 1
    ds = lgb.Dataset(X.iloc[tr], y[tr], categorical_feature=cat, free_raw_data=False)
    dv = lgb.Dataset(X.iloc[va], y[va], reference=ds)
    es = AdaptiveEarlyStopping(len(tr))
    booster = lgb.train(params, ds, num_boost_round=10_000, valid_sets=[dv], callbacks=[es])
    model_id = f"tabarena/{task['dataset']}/{name}"
    dest = catalog.MODELS / model_id / "model.txt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(dest, num_iteration=booster.best_iteration)
    score = booster.best_score["valid_0"][params["metric"]]
    meta = write_meta(
        model_id, dest, source="tabarena-retrained",
        license="model: ours; data: see the OpenML dataset page",
        origin=f"https://github.com/autogluon/tabarena/blob/{TABARENA_COMMIT}/packages/tabarena/src/tabarena/models/lightgbm/hpo.py",
        notes=f"TabArena-v0.1 task {task['task_id']} ({pt}), LightGBM config {name}; one bag member "
              f"(7/8 train, 1/8 early stopping), best round {booster.best_iteration}, "
              f"validation {params['metric']} {score:.5g}",
        trained_with=dict(lightgbm=lgb.__version__, params=params),
        data=dict(kind="openml", data_id=int(task["data_id"]), target=task["target"]))
    record_rows(model_id)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", type=lambda s: s.split(","), help="default: all 51")
    ap.add_argument("--configs", type=lambda s: s.split(","), help="default: c1 + 3 by num_leaves percentile")
    ap.add_argument("--threads", type=int, default=0, help="LightGBM num_threads, 0 = all cores (the reference models used 0; it is stored in model.txt)")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    configs = search_space_configs()
    picks = args.configs or default_picks(configs)
    print("configs:", {k: configs[k] for k in picks})
    for task in tasks():
        if args.datasets and task["dataset"] not in args.datasets:
            continue
        for name in picks:
            mid = f"tabarena/{task['dataset']}/{name}"
            if args.skip_existing and (catalog.MODELS / mid / "meta.json").exists():
                continue
            try:
                train(task, name, configs[name], args.threads)
            except Exception as e:
                print(f"tabarena/{task['dataset']}/{name}: FAILED {type(e).__name__}: {e}")
