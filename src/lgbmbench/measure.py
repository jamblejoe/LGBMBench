"""The three measurements bench.py makes per scenario. Each returns plain rows (dicts) for the results file.

    setup(...)        setup phases (engines.py: import_/compile/load + first predict), in fresh processes
    correctness(...)  one prediction over the whole row pool, compared with lightgbm.Booster.predict
    runtime(...)      time per predict call, for every (threads, batch) cell
"""
import tempfile
import time
from pathlib import Path

import numpy as np

from lgbmbench import setup_timing
from lgbmbench.engines import ENGINES

ROUNDS = 3  # blocks per engine and cell, in rotating engine order, so slow drift hits all engines alike
# Rows checked against lightgbm. A pool larger than the cached real rows (10,000) is resampled from them, so
# 100,000 rows cover practically all distinct rows; checking a 1M-row pool would cost 10x more for nothing.
CHECK_ROWS = 100_000


def setup(name, model, x1, campaign, build_dir):
    """Cold starts (import, compile into an empty directory, load, first predict) and warm starts
    (import, load the compiled model, first predict), each in a fresh Python process (setup_timing.py):
    campaign["cold_repeats"] cold starts (engines with a compile step only), campaign["setup_repeats"] warm starts.
    A process running longer than campaign["setup_timeout_s"] is killed and the engine fails at setup.

    `build_dir` is where compiled models go. With --reuse-builds it is a persistent directory in build/
    and a cold start is measured only if nothing is compiled there yet. Returns (rows, directory holding
    the compiled model for load()).
    """
    engine, nt, rows, out = ENGINES[name], max(campaign["threads"]), [], build_dir
    timeout = campaign["setup_timeout_s"]
    if engine.compile and campaign["reuse_builds"]:
        if not (out / ".compiled").exists():
            rows.append(dict(engine=name, start="cold") | setup_timing.measure(name, model, out, nt, x1, True, timeout))
            (out / ".compiled").touch()
    elif engine.compile:  # every cold start compiles into a new empty directory; warm starts use the last one
        for _ in range(campaign["cold_repeats"]):
            out = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=build_dir))
            rows.append(dict(engine=name, start="cold") | setup_timing.measure(name, model, out, nt, x1, True, timeout))
    for _ in range(campaign["setup_repeats"]):
        rows.append(dict(engine=name, start="warm") | setup_timing.measure(name, model, out, nt, x1, False, timeout))
    return rows, out


def load(name, model, compiled, threads):
    """Load the engine in this process, once per thread count (not timed again: setup() did that)."""
    engine = ENGINES[name]
    engine.import_()
    return {nt: engine.load(model, compiled, nt) for nt in threads}


def correctness(name, handles, X, reference):
    """Predict X (the pool's first CHECK_ROWS rows) once and compare with lightgbm. A wrong output shape is an error."""
    nt = max(handles)
    p = np.asarray(ENGINES[name].predict(handles[nt], X, nt))
    if p.size != reference.size:
        raise ValueError(f"output shape {p.shape}, expected {reference.shape}")
    p, ref = p.reshape(-1), reference.reshape(-1)
    d = np.abs(p - ref)
    return dict(engine=name, exact=bool(np.array_equal(p, ref)), max_abs_err=float(d.max()),
                max_rel_err=float((d / np.maximum(np.abs(ref), 1e-300)).max()))


def runtime(handles, X, campaign):
    """Median/min/p99 seconds per predict call for every engine and (threads, batch) cell.

    Within a cell each engine runs ROUNDS blocks of back-to-back calls, in rotating engine order, with a
    pause (multi-threaded cells only) and an untimed warm-up call at every switch. (Alternating engines call by call made their
    OpenMP/thread pools interfere: up to 300x slower small multi-threaded batches.) Each call uses a new
    slice of the pool, and the i-th call of every engine uses the same rows. An engine gets at least
    min_calls calls, then more until it has used budget_s seconds or reached max_calls.

    Cells listed in campaign["skip_cells"] as [threads, batch] are not measured.
    An engine whose predict raises is dropped from the remaining cells and reported in `failures`.
    Returns (timing rows, failure rows).
    """
    rows, failures, names = [], [], list(handles)
    for nt in campaign["threads"]:
        for b in campaign["batches"]:
            if [nt, b] in campaign["skip_cells"]:
                continue
            times = {e: [] for e in names}
            for r in range(ROUNDS):
                for e in names[r % len(names):] + names[:r % len(names)]:
                    if e not in times:
                        continue  # failed earlier in this cell
                    try:
                        time_block(ENGINES[e].predict, handles[e][nt], X, nt, b, times[e], r, campaign)
                    except Exception as err:
                        failures.append(dict(engine=e, stage="predict", threads=nt, batch=b,
                                             error=f"{type(err).__name__}: {err}"[:500]))
                        del times[e]
            names = [e for e in names if e in times]
            rows += [dict(engine=e, threads=nt, batch=b, calls=len(t), median_s=float(np.median(t)),
                          min_s=min(t), p99_s=float(np.percentile(t, 99))) for e, t in times.items()]
    return rows, failures


def time_block(predict, handle, X, nt, b, t, r, campaign):
    """One block of round r: append the times of back-to-back predict calls to t (only predict is timed)."""
    if nt > 1:  # let the previous engine's spinning threads go idle (single-threaded cells start none)
        time.sleep(0.3)
    predict(handle, X[:min(b, 10_000)], nt)  # warm-up, not timed
    spent = 0.0
    while len(t) < campaign["min_calls"] * (r + 1) / ROUNDS or (
            spent < campaign["budget_s"] / ROUNDS and len(t) < campaign["max_calls"] * (r + 1) / ROUNDS):
        off = (len(t) * b) % (len(X) - b + 1)  # the i-th call of every engine gets the same rows
        x = X[off:off + b]
        t0 = time.perf_counter()
        predict(handle, x, nt)
        t.append(dt := time.perf_counter() - t0)
        spent += dt
