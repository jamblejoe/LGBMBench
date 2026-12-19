# LGBMBench: CPU inference benchmark for LightGBM models

[![CI](https://github.com/jamblejoe/LGBMBench/actions/workflows/ci.yml/badge.svg)](https://github.com/jamblejoe/LGBMBench/actions/workflows/ci.yml)

LGBMBench measures how fast LightGBM models predict on a CPU with engines other than LightGBM itself: model
compilers (lleaves, tl2cgen, fastleaves, ...), interpreters and runtimes (ONNX Runtime, oneDAL, nvForest, ...).
For each engine it records the **setup time** (import, compile, load), the **run time** of predict calls at
batch sizes from 1 to 1,000,000 rows, and whether its predictions match `lightgbm.Booster.predict`.
Some engines compile for minutes and then predict much faster; the report shows how many rows it takes for that
to pay off.

LGBMBench is written by the author of [fastleaves](https://github.com/jamblejoe/fastleaves), one of the engines;
every engine runs through the same harness and correctness check.

## Results

> [!WARNING]
> **Preliminary.** These results come from a shared 4-vCPU cloud VM: cores not pinned, other tenants on the
> host. Treat differences below about 30% as noise. A few models were not measured; see the
> [notes](results/ccr-intel-6-207-4cpu/tabarena-core/NOTES.md). Results from a dedicated machine are welcome; see
> [contributing results](#contributing-results).

Campaign [`tabarena-core`](campaigns/tabarena-core.toml): 14 models trained on TabArena datasets, chosen to
cover what drives inference speed (tree count and depth, width, categorical splits, multiclass).

Speed-up vs setup time: on a cold start (compiling the model), lleaves, tl2cgen and onnxruntime take 100 to
2,000 times lightgbm's setup time; fastleaves about the same as lightgbm. A warm start loads an already compiled model.

![Prediction speed-up vs setup time, cold and warm start](results/ccr-intel-6-207-4cpu/tabarena-core/figures/pareto.png)

Speed-up by batch size: at one row per call the compilers' advantage shrinks or reverses (with 4 threads,
lleaves is slower than lightgbm); from about 10,000 rows on, fastleaves and lleaves lead.

![Prediction speed-up vs batch size](results/ccr-intel-6-207-4cpu/tabarena-core/figures/speedup_by_batch.png)

Setup times, break-even points and failures, per model:
[results page](results/ccr-intel-6-207-4cpu/tabarena-core/README.md).
All machines and campaigns: [`results/`](results/).

## Run the benchmark yourself

Needs Linux or Windows on x86-64, [uv](https://docs.astral.sh/uv/), and a C compiler for tl2cgen (gcc on Linux;
on Windows, MSVC from Visual Studio or its Build Tools with the C++ workload). m2cgen and timber need gcc.

Every engine except lightgbm is an optional extra named after the engine. `all` installs all of them except
hummingbird (PyTorch, about 1 GB) and nvforest (Linux only, about 2 GB with the CUDA runtime it imports):

```bash
uv sync --extra all
```

```bash
uv sync --extra all --extra hummingbird --extra nvforest
```

Check the pipeline in about a minute:

```bash
uv run lgbmbench run campaigns/smoke.toml
```

Run a campaign, then build the results pages and the plots:

```bash
uv run lgbmbench run campaigns/tabarena-core.toml
```

```bash
uv run lgbmbench report
```

```bash
uv run --extra figures lgbmbench figures tabarena-core <machine id>
```

- **Campaigns** ([`campaigns/`](campaigns/)) list the models, engines, thread counts and batch sizes.
  `tabarena` runs all 204 TabArena models.
- **Results** go to `results/<machine id>/<campaign>/`, one JSON file per model and run. The machine id comes
  from the CPU (e.g. `intel-6-207-4cpu`); `--machine` overrides it.
- **Some engines only**: `--engines lightgbm,fastleaves`. `--resume` continues an interrupted run.
- **Failures** (missing package, unsupported model, wrong output) are recorded in the results file; the run
  continues and exits with status 1.
- **Less noise**: pin cores with `taskset`, use the `performance` governor, keep the machine idle.
- **Adding an engine**: one class in [`engines.py`](src/lgbmbench/engines.py), its packages as an extra in
  `pyproject.toml`, then `uv run pytest tests/test_engines.py`.

### Contributing results

Run `tabarena-core` on a machine of your own, as idle as you can make it, then `lgbmbench report` and
`lgbmbench figures`, and open a pull request with the new `results/<machine id>/` directory. Add a short
`NOTES.md` there if anything about the machine or the run is unusual.

## Models and what is measured

### Models

[`models/`](models/) describes about 220 LightGBM models, one directory each with a `meta.json` (origin,
license, shape, sha256, input data). The model files are in the Hugging Face dataset
[`jamblejoe/lgbmbench-models`](https://huggingface.co/datasets/jamblejoe/lgbmbench-models) and are downloaded
on first use, at a pinned revision, and checked against their sha256.

| directory | models |
| --- | --- |
| `tabarena/` | 204: 51 TabArena datasets (OpenML) × 4 hyperparameter configurations, trained here |
| `lleaves/` | 10 from lleaves' test suite |
| `lightgbm/` | 6 trained from LightGBM's examples |
| `synth/` | trained on random data of a given shape |
| `hummingbird/` | one large third-party model (106 MB), optional |

The input rows are real data: 10,000 rows drawn from each model's source dataset, rebuilt from the original
source (OpenML, LightGBM's repository) on first use. The repository ships no datasets. Models without public
data run on rows generated from their split thresholds.

### Engines

| name | what it is |
| --- | --- |
| `lightgbm` | `Booster.predict`, the reference |
| `lleaves` | LLVM compiler for LightGBM (installed from git master: the PyPI release does not work with current llvmlite) |
| `tl2cgen` | Treelite's C code generator; [archived](https://github.com/dmlc/tl2cgen) since October 2026, pinned at 1.0.0 |
| `treelite_gtil` | Treelite's reference interpreter |
| `onnxruntime` | ONNX Runtime, model converted with `onnxmltools` |
| `daal4py` | Intel oneDAL, from `scikit-learn-intelex` |
| `lignum` | lignum's compiled mode |
| `lgbmjit` | Cranelift JIT |
| `fastleaves` | [fastleaves](https://github.com/jamblejoe/fastleaves): Rust + AVX-512, bit-identical to LightGBM; no multiclass |
| `hummingbird` | [Hummingbird](https://github.com/microsoft/hummingbird): the trees as PyTorch tensor operations, CPU |
| `m2cgen` | [m2cgen](https://github.com/BayesWitnesses/m2cgen): one C function per row, gcc `-O3 -march=native`, single-threaded |
| `nvforest` | [nvForest](https://github.com/rapidsai/nvforest) (NVIDIA RAPIDS, formerly cuML FIL) on CPU; Linux only |
| `timber` | [timber](https://github.com/kossisoroyce/timber): C99 code, float32, single-threaded; lossy passes off |

daal4py, hummingbird and m2cgen reject categorical splits, and timber gives wrong results on them (caught by
the correctness check), so these engines fail on about two thirds of the TabArena models.

### What is measured

- **Setup**, phase by phase in fresh Python processes: `import`, `compile` (cold start only; the result is
  saved to disk), `load` (paid at every process start), and the first predict call, so setup work hidden in
  predict shows up. Cold starts compile into an empty directory; warm starts load the compiled model.
- **Run time**: for each thread count and batch size, every engine predicts on the same float64 array in 3
  blocks of consecutive calls, engines in rotating order, with a warm-up in between. Any conversion an engine
  needs is included in the timing.
- **Break-even**: the number of rows after which an engine's longer setup has paid for itself against
  lightgbm, from the per-row run time at the largest batch.
- **Correctness**: one prediction over up to 100,000 rows, compared with lightgbm (bit-exact or the maximum error).
- **Environment**: CPU, ISA flags, OS, package versions, the commit and the `uv.lock` hash are stored with
  each result.

Each engine is a class in [`engines.py`](src/lgbmbench/engines.py) with one method per phase; to see what an
engine's setup includes, read its class.

## License

MIT. The models' and datasets' licenses are in each `meta.json`.
