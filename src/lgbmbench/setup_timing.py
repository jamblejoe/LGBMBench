"""Time an engine's setup phases (see engines.py) in a fresh Python process.

A fresh process for every measurement means nothing is already imported, JIT-compiled or
running a thread pool from an earlier measurement. Only numpy and engines.py are imported
before the clock starts.

    cold start: import -> compile (into an empty directory) -> load -> first predict
    warm start: import -> load (from the compiled directory)  -> first predict

measure.setup() calls measure(); the subprocess runs this module's __main__.
"""
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from lgbmbench.engines import ENGINES


def phases(engine, model, out, n_threads, x1, cold):
    """Run the setup phases in this process and return the seconds each one took."""
    t = {}

    def timed(phase, fn, *args):
        t0 = time.perf_counter()
        result = fn(*args)
        t[phase] = time.perf_counter() - t0
        return result

    timed("import", engine.import_)
    if cold and engine.compile:
        timed("compile", engine.compile, model, out)
    handle = timed("load", engine.load, model, out, n_threads)
    timed("first_predict", engine.predict, handle, x1, n_threads)
    timed("second_predict", engine.predict, handle, x1, n_threads)  # for comparison: no setup left
    return t


def exit_message(code):
    """'exit code 3', or for a child killed by a signal: 'killed by SIGKILL (exit code -9; likely out of memory)'."""
    if code >= 0:
        return f"exit code {code}"
    name = signal.Signals(-code).name if -code in signal.valid_signals() else f"signal {-code}"
    return f"killed by {name} (exit code {code}" + ("; likely out of memory)" if name == "SIGKILL" else ")")


def measure(engine_name, model, out, n_threads, x1, cold, timeout=None):
    """Run phases() in a new Python process. Returns the phase times, or raises with the child's error
    (subprocess.TimeoutExpired after `timeout` seconds; the child is killed)."""
    job = dict(engine=engine_name, model=str(model), out=str(out), n_threads=n_threads, x1=x1.tolist(), cold=cold)
    p = subprocess.run([sys.executable, "-m", "lgbmbench.setup_timing"], input=json.dumps(job), capture_output=True,
                       text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.strip().splitlines()[-1] if p.stderr.strip() else exit_message(p.returncode))
    return json.loads(p.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    job = json.loads(sys.stdin.read())
    times = phases(ENGINES[job["engine"]], Path(job["model"]), Path(job["out"]), job["n_threads"],
                   np.array(job["x1"], dtype=np.float64), job["cold"])
    print(json.dumps(times))
