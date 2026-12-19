"""Copy lleaves' test/benchmark models (MIT) into models/lleaves/ at a pinned lleaves commit.

  uv run scripts/catalog/import_lleaves.py

Input data: airline, boston_housing and multiclass (wine, standardized) are the OpenML copies of the
datasets lleaves trained on; we checked they reproduce the models' quality (airline AUC 0.74 on all
539,383 rows, the count the model's root node records; boston R² 0.98, wine accuracy 0.99 on training data).
NYC_taxi and mtpl2 need lleaves' benchmark_data.zip (Backblaze). The five toy models get synthetic rows.
"""
import urllib.request

from lgbmbench import catalog
from lgbmbench.catalog import write_meta
from lgbmbench.data import record_rows

COMMIT = "5e977601aec086833f578d03885ca7e6eb6b3499"  # same commit as the lleaves engine in pyproject.toml
BASE = f"https://raw.githubusercontent.com/siboehm/lleaves/{COMMIT}/tests/models"
WINE = ["Alcohol", "Malic_acid", "Ash", "Alcalinity_of_ash", "Magnesium", "Total_phenols", "Flavanoids",
        "Nonflavanoid_phenols", "Proanthocyanins", "Color_intensity", "Hue", "OD280%2FOD315_of_diluted_wines", "Proline"]

MODELS = {
    "NYC_taxi/model.txt": ("NYC_taxi", dict(kind="lleaves_benchmark", file="yellow_tripdata_2016-01.parquet", transform="nyc"),
                           "NYC yellow taxi fares, January 2016; features: passenger count, pickup weekday/hour/minute, haversine distance"),
    "airline/model.txt": ("airline", dict(kind="openml", data_id=1169, target="Delay", drop=["Flight"], categorical="factorize"),
                          "Airline delay (MOA airlines); Airline, AirportFrom, AirportTo, DayOfWeek are categorical"),
    "mtpl2/model.txt": ("mtpl2", dict(kind="lleaves_benchmark", file="mtpl2.parquet"),
                        "freMTPL2 with one-hot VehBrand, categorical Region and VehGas (lleaves' own encoding)"),
    # mtpl2/model_small.txt is left out: it has 200 trees but its tree_sizes header lists 1,000, and
    # LightGBM 4.7 segfaults loading it (lleaves' parser ignores tree_sizes, so lleaves' tests pass).
    "boston_housing/model.txt": ("boston_housing", dict(kind="openml", data_id=531, target="MEDV"), "Boston housing"),
    "multiclass/model.txt": ("multiclass_wine", dict(kind="openml", data_id=187, target="class", columns=WINE, standardize=True),
                             "UCI wine, 3 classes, standardized features"),
    "leaf_scan/model.txt": ("leaf_scan", None, "toy: one tree"),
    "mixed_categorical/model.txt": ("mixed_categorical", None, "toy: one tree, mixed categorical"),
    "pure_categorical/model.txt": ("pure_categorical", None, "toy: one tree, categorical only"),
    "single_tree/model.txt": ("single_tree", None, "toy: one tree"),
    "tiniest_single_tree/model.txt": ("tiniest_single_tree", None, "toy: one tree, 4 leaves"),
}

if __name__ == "__main__":
    for src, (name, data, notes) in MODELS.items():
        dest = catalog.MODELS / "lleaves" / name / "model.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{BASE}/{src}", dest)
        write_meta(f"lleaves/{name}", dest, source="lleaves", license="MIT",
                   origin=f"https://github.com/siboehm/lleaves/blob/{COMMIT}/tests/models/{src}",
                   notes=notes, data=data)
        if data:
            record_rows(f"lleaves/{name}")
