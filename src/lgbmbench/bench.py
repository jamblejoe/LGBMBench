"""Benchmark LightGBM inference engines: setup time and run time.

    lgbmbench run campaigns/tabarena.toml
    lgbmbench run campaigns/tabarena.toml --engines lightgbm,fastleaves     # rerun some engines only
    lgbmbench run campaigns/tabarena.toml --resume      # continue an interrupted run

A campaign file (campaigns/*.toml) says what to measure: scenarios x engines x threads x batches.
It never trains a model. Before the first scenario it fetches what the campaign needs (catalog.prefetch):
the model files from Hugging Face and each model's input rows, rebuilt from the source data, both cached in
models/ and checked against the sha256 in meta.json. Then per scenario
  1. loads the model and a pool of input rows (scenarios.py) and lightgbm's prediction as the reference,
  2. per engine: measures setup in fresh processes, loads it here, checks it against the reference,
  3. measures run time of all engines that got this far, cell by cell (measure.py),
  4. writes results/<machine>/<campaign>/<scenario>/<date>.json.

A failing engine is recorded in the results file under "failures" and skipped; the other engines and
scenarios still run. If anything failed, it exits with status 1 after the last scenario.
A failing reference (lightgbm) ends the run, since nothing can be compared without it.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import tomllib
from datetime import datetime
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import lightgbm as lgb

from lgbmbench import catalog, machine, measure, scenarios
from lgbmbench.engines import ENGINES
from lgbmbench.paths import BUILD, RESULTS, ROOT

DEFAULTS = dict(budget_s=1.0, min_calls=3, max_calls=20_000, setup_repeats=3, cold_repeats=None, reuse_builds=False,
                max_batch_mb=2000, skip_cells=[], setup_timeout_s=3600)


def batches_for(spec, campaign):
    """The campaign's batches whose input (rows x features x 8 bytes) fits in max_batch_mb; engines may copy
    their input, so a 1M-row batch of a 1,776-feature model (14 GB) would not fit in memory."""
    nf = catalog.meta(scenarios.model_id(spec)).get("n_features")
    return [b for b in campaign["batches"] if not nf or b * nf * 8 <= campaign["max_batch_mb"] * 1e6]


def run_scenario(spec, campaign, mach):
    batches = batches_for(spec, campaign)
    skipped = [b for b in campaign["batches"] if b not in batches]
    if skipped:
        print(f"{spec}: skipping batches {skipped} (input above max_batch_mb={campaign['max_batch_mb']})", flush=True)
    name, model, X, info = scenarios.load(spec, max(batches))
    sha = hashlib.sha256(model.read_bytes()).hexdigest()
    result = dict(schema=3, campaign=campaign, machine=mach, software=machine.software(),
                  scenario=dict(name=name, model=model.relative_to(ROOT).as_posix(), model_sha256=sha, n_rows_pool=len(X),
                                n_trees=model.read_text().count("\nTree="), n_features=X.shape[1], skipped_batches=skipped, **info),
                  engines={}, setup=[], correctness=[], timings=[], failures=[])
    X_check = X[:measure.CHECK_ROWS]
    reference = lgb.Booster(model_file=str(model)).predict(X_check, num_threads=max(campaign["threads"]))
    tmp = Path(tempfile.mkdtemp(prefix="setup-", dir=BUILD))
    try:
        measure_engines(result, model, X, X_check, reference, campaign, mach, sha, batches, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    out = results_path(mach["id"], campaign["name"], name, result["software"]["date"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"wrote {out.relative_to(ROOT)}", flush=True)
    return result["failures"]


def measure_engines(result, model, X, X_check, reference, campaign, mach, sha, batches, tmp):
    """Setup, load and correctness per engine, then run time of all engines that got that far; fills `result`."""
    handles = {}
    for eng in campaign["engines"]:
        stage = "setup"
        try:
            version = machine.package_version(ENGINES[eng].package)
            result["engines"][eng] = dict(version=version, has_compile=ENGINES[eng].compile is not None)
            setup_rows, compiled = measure.setup(eng, model, X[:1], campaign, build_dir(campaign, mach, sha, eng, version, tmp))
            result["setup"] += setup_rows
            stage = "load"
            handles[eng] = measure.load(eng, model, compiled, campaign["threads"])
            stage = "correctness"
            result["correctness"].append(measure.correctness(eng, handles[eng], X_check, reference))
        except Exception as e:  # missing package, unsupported model feature, wrong output shape, ...
            result["engines"].setdefault(eng, dict(version=None, has_compile=ENGINES[eng].compile is not None))
            result["failures"].append(dict(engine=eng, stage=stage, error=f"{type(e).__name__}: {e}"[:500]))
            handles.pop(eng, None)
        print(eng, result["engines"][eng]["version"], *[f for f in result["failures"] if f["engine"] == eng], flush=True)
    if "lightgbm" not in handles:  # the reference: without it there is nothing to compare against
        raise RuntimeError(f"lightgbm failed: {result['failures'][0]['error']}")
    result["timings"], failures = measure.runtime(handles, X, campaign | dict(batches=batches))
    result["failures"] += failures


def build_dir(campaign, mach, model_sha, eng, version, tmp):
    """Where an engine's compiled model goes: with reuse_builds a directory in build/ keyed by model,
    CPU and engine version, otherwise the scenario's temporary directory."""
    if not campaign["reuse_builds"]:
        return tmp
    cpu = hashlib.sha256(f"{mach['cpu']} {mach['cpu_family_model']} {mach['isa']}".encode()).hexdigest()[:8]
    d = BUILD / f"{model_sha[:16]}-{cpu}" / f"{eng}-{version}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def results_path(machine_id, campaign_name, scenario_name, date):
    slug = re.sub(r"[^A-Za-z0-9.=-]+", "_", scenario_name)
    stamp = datetime.fromisoformat(date).strftime("%Y%m%d-%H%M%S")
    return RESULTS / machine_id / campaign_name / slug / f"{stamp}.json"


def done(spec, campaign, machine_id):
    """True if results/ already has a run of this scenario with exactly this campaign (for --resume)."""
    name = scenarios.load_name(spec)
    d = results_path(machine_id, campaign["name"], name, "2000-01-01").parent
    return any(json.loads(p.read_text(encoding="utf-8"))["campaign"] == campaign for p in d.glob("*.json"))


def check_engines(names):
    """Stop before the first scenario if an engine is unknown or its package is not installed: in a long
    campaign it would otherwise fail, identically, in every scenario."""
    problems = []
    for e in names:
        if e not in ENGINES:
            problems.append(f"unknown engine {e!r}; known: {', '.join(ENGINES)}")
            continue
        try:
            machine.package_version(ENGINES[e].package)
        except PackageNotFoundError:
            problems.append(f"{e}: package {ENGINES[e].package} is not installed; install it with "
                            f"`uv sync --extra {e}`" + (" (Linux only)" if e == "nvforest" else ""))
        problems += [f"{e}: needs {p}, which is not on PATH" for p in ENGINES[e].programs if not shutil.which(p)]
    if problems:
        sys.exit("\n".join(problems) + "\n(or leave the engine out with --engines)")


def load_campaign(path, args):
    """Campaign file + defaults + command-line overrides. The result is stored in every results file."""
    c = DEFAULTS | dict(name=path.stem) | tomllib.loads(path.read_text())
    if args.engines:
        c["engines"] = args.engines
    c["engines"] = ["lightgbm"] + [e for e in c["engines"] if e != "lightgbm"]  # the reference, always first
    c["threads"] = [os.cpu_count() if t == "all" else t for t in c["threads"]]
    c["skip_cells"] = [[os.cpu_count() if t == "all" else t, b] for t, b in c["skip_cells"]]
    c["reuse_builds"] = args.reuse_builds or c["reuse_builds"]
    if c["cold_repeats"] is None:  # cold starts (with compile) default to as many as warm starts
        c["cold_repeats"] = c["setup_repeats"]
    return c


def main(argv=None, prog=None):
    ap = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("campaign", type=Path, help="campaigns/<name>.toml")
    ap.add_argument("--engines", type=lambda s: s.split(","), help="override the campaign's engines: " + ",".join(ENGINES))
    ap.add_argument("--machine", help="override the detected machine id (results/<machine>/...)")
    ap.add_argument("--resume", action="store_true",
                    help="skip scenarios that already have a results file from the same campaign settings")
    ap.add_argument("--reuse-builds", action="store_true",
                    help="keep compiled models in build/ and skip compiling when one exists (no cold start measured)")
    args = ap.parse_args(argv)
    campaign = load_campaign(args.campaign, args)
    mach = machine.machine() | ({"id": args.machine} if args.machine else {})
    machine.code_version()  # fix the commit before the first scenario
    BUILD.mkdir(exist_ok=True)
    check_engines(campaign["engines"])

    specs = [s for spec in campaign["scenarios"] for s in scenarios.expand(spec)]
    if args.resume:
        todo = [s for s in specs if not done(s, campaign, mach["id"])]
        print(f"--resume: {len(specs) - len(todo)} of {len(specs)} scenario(s) already done", flush=True)
        specs = todo
    catalog.prefetch(scenarios.model_id(s) for s in specs)  # models from HF, rows from source data; cached
    failures = []
    for spec in specs:
        failures += [dict(scenario=spec) | f for f in run_scenario(spec, campaign, mach)]

    if failures:
        print(f"\n{len(failures)} failure(s):", *map(json.dumps, failures), sep="\n", file=sys.stderr)
        return 1
