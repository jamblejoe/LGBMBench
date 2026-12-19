"""Scenarios: a LightGBM model file plus a pool of input rows (float64, C-contiguous), both read from models/.

  synth:trees=500,leaves=63,features=20,nan=0.0,cat=0,obj=regression
                                        synthetic model of a chosen shape; obj in regression|binary|poisson|multiclass.
                                        Trained once with scripts/catalog/train_synth.py into models/synth/.
  model:<id>[,input=auto|real|synthetic]
                                        a catalog model (models/<id>/meta.json, `lgbmbench catalog` lists them),
                                        on its real input rows (catalog.cached_rows) when it has input data (auto), else rows
                                        built from its splits. <id> may be a glob: model:tabarena/*, model:lleaves/*
                                        (skips models marked optional, e.g. the 102 MB hummingbird/espresso-v1)

Nothing here trains a model; that is stage 1 (scripts/catalog/).
"""
import fnmatch

from lgbmbench import catalog

SYNTH_DEFAULTS = dict(trees=500, leaves=63, features=20, nan=0.0, cat=0, obj="regression")


def expand(spec):
    """A scenario spec with a glob in its model id -> one spec per matching catalog model."""
    kind, _, rest = spec.partition(":")
    if kind != "model":
        return [spec]
    mid, _, opts = rest.partition(",")
    if not any(ch in mid for ch in "*?["):
        return [spec]
    ids = [i for i in catalog.all_ids() if fnmatch.fnmatchcase(i, mid) and not catalog.meta(i).get("optional")]
    if not ids:
        raise ValueError(f"no catalog model matches {mid!r}")
    return [f"model:{i}" + (f",{opts}" if opts else "") for i in ids]


def synth_params(spec):
    """synth:... -> (canonical name with every parameter, parameter dict)"""
    p = SYNTH_DEFAULTS | dict(kv.split("=") for kv in spec.partition(":")[2].split(",") if kv)
    p = {k: type(SYNTH_DEFAULTS[k])(v) for k, v in p.items()}
    return "synth:" + ",".join(f"{k}={v}" for k, v in p.items()), p


def synth_id(name):
    return "synth/" + name.partition(":")[2].replace(",", "_")


def model_id(spec):
    """Catalog id of a scenario spec (no glob)."""
    kind, _, args = spec.partition(":")
    if kind == "model":
        return args.partition(",")[0]
    if kind == "synth":
        return synth_id(synth_params(spec)[0])
    raise ValueError(f"unknown scenario {spec!r}")


def load_name(spec):
    """Canonical scenario name, as load() returns it, without loading anything."""
    kind = spec.partition(":")[0]
    return synth_params(spec)[0] if kind == "synth" else f"model:{model_id(spec)}"


def load(spec, n_rows):
    """-> (canonical name, model path, X pool with n_rows rows, info dict for the results)"""
    kind, _, args = spec.partition(":")
    mid = model_id(spec)
    if kind == "synth":
        name, opts = synth_params(spec)[0], {}
        if not (catalog.MODELS / mid / "meta.json").exists():
            raise ValueError(f"{name} is not trained yet: uv run scripts/catalog/train_synth.py {spec}")
    else:
        name = f"model:{mid}"
        opts = dict(kv.split("=") for kv in args.partition(",")[2].split(",") if kv)
    m = catalog.meta(mid)
    X, info = catalog.rows(m, n_rows, input=opts.get("input", "auto"))
    info |= dict(source=m["source"], origin=m.get("origin"), license=m.get("license"))
    return name, catalog.model_path(m), X, info
