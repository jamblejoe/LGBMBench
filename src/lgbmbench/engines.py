"""Engine adapters. Every engine is a class with one method per phase; bench.py times each method as a whole.

    phase     method                          counted as   paid
    import    import_()  (imports `modules`)  setup        once per process
    compile   compile(model, out)             setup, cold  once per model; writes its result to `out`
    load      load(model, out, n_threads)     setup, warm  at every process start; reads `out`, returns a handle
    predict   predict(handle, X, n_threads)   run time     at every call

Rules that keep the split honest:
- `compile` is optional (None = the engine has nothing it can build ahead of time and save to disk).
  Work that cannot be saved, such as an in-memory JIT, belongs in `load`.
- `load` does all one-off work, including anything that depends on n_threads (thread pools, sessions).
- `predict` does only what has to happen on every call, including converting the float64 input
  to whatever the engine needs. bench.py records the first and second call after `load`
  separately, so lazy initialisation hidden in `predict` shows up in the report.

To add an engine: write a class like the ones below and add it to ENGINES.
"""
import importlib
import re
import sys
from pathlib import Path

import numpy as np


class Engine:
    name: str         # name used on the command line and in the results
    package: str      # pip package whose version is reported (plus the git commit when installed from git)
    modules = ()      # imported in the `import` phase
    programs = ()     # executables the engine needs on PATH, e.g. a C compiler
    compile = None    # optional: compile(self, model, out) -> None

    def import_(self):
        for m in self.modules:
            importlib.import_module(m)

    def load(self, model, out, n_threads):
        raise NotImplementedError

    def predict(self, handle, X, n_threads):
        raise NotImplementedError


class LightGBM(Engine):
    name, package, modules = "lightgbm", "lightgbm", ("lightgbm",)

    def load(self, model, out, n_threads):
        import lightgbm as lgb
        return lgb.Booster(model_file=str(model))

    def predict(self, booster, X, n_threads):
        return booster.predict(X, num_threads=n_threads)


class Lleaves(Engine):
    name, package, modules = "lleaves", "lleaves", ("lleaves",)

    def compile(self, model, out):
        import lleaves
        lleaves.Model(str(model)).compile(cache=str(out / "lleaves.o"))

    def load(self, model, out, n_threads):
        import lleaves
        m = lleaves.Model(str(model))
        m.compile(cache=str(out / "lleaves.o"))  # the .o exists, so this only loads and links it
        return m

    def predict(self, m, X, n_threads):
        return m.predict(X, n_jobs=n_threads)


class TL2cgen(Engine):
    """gcc -O3 -march=native on Linux; on Windows MSVC (found via vcvarsall.bat, which tl2cgen locates itself
    or takes from TL2CGEN_VCVARSALL) with /Ox and the widest /arch the CPU supports, MSVC having no -march=native."""
    name, package, modules = "tl2cgen", "tl2cgen", ("tl2cgen", "treelite")
    lib = "tl2cgen.dll" if sys.platform == "win32" else "tl2cgen.so"

    def import_(self):
        if sys.platform == "win32":  # tl2cgen adds <prefix>\Library\bin (exists in conda only) as a DLL directory
            Path(sys.prefix, "Library", "bin").mkdir(parents=True, exist_ok=True)
        super().import_()

    def compile(self, model, out):
        import tl2cgen
        import treelite
        if sys.platform == "win32":
            from numpy._core._multiarray_umath import __cpu_features__ as cpu
            arch = "/arch:AVX512" if cpu.get("AVX512_SKX") else "/arch:AVX2" if cpu.get("AVX2") else None
            # /nologo: tl2cgen decodes cl.exe's output as UTF-8; a localized banner ("für x64") is not
            toolchain, options = "msvc", ["/nologo"] + ([arch] if arch else [])
        else:
            toolchain, options = "gcc", ["-O3", "-march=native"]
        tl2cgen.export_lib(treelite.frontend.load_lightgbm_model(str(model)), toolchain=toolchain,
                           libpath=str(out / self.lib), params={"parallel_comp": 16}, options=options)

    def load(self, model, out, n_threads):
        import tl2cgen
        return tl2cgen.Predictor(str(out / self.lib), nthread=n_threads)

    def predict(self, predictor, X, n_threads):
        import tl2cgen
        return np.asarray(predictor.predict(tl2cgen.DMatrix(X)))


class TreeliteGTIL(Engine):
    name, package, modules = "treelite_gtil", "treelite", ("treelite",)

    def load(self, model, out, n_threads):
        import treelite
        return treelite.frontend.load_lightgbm_model(str(model))

    def predict(self, tm, X, n_threads):
        import treelite
        return treelite.gtil.predict(tm, X, nthread=n_threads)


class OnnxRuntime(Engine):
    name, package, modules = "onnxruntime", "onnxruntime", ("onnxruntime",)

    def compile(self, model, out):
        """Convert to ONNX: float64 input where the converter supports it (regressors), else float32."""
        import lightgbm as lgb
        import onnxmltools
        from onnxmltools.convert.common.data_types import DoubleTensorType, FloatTensorType
        b = lgb.Booster(model_file=str(model))
        for dtype, tensor in [("float64", DoubleTensorType), ("float32", FloatTensorType)]:
            try:
                om = onnxmltools.convert_lightgbm(b, initial_types=[("input", tensor([None, b.num_feature()]))],
                                                  target_opset=15, zipmap=False)
            except RuntimeError:
                continue
            (out / f"{dtype}.onnx").write_bytes(om.SerializeToString())
            return
        raise RuntimeError("onnxmltools could not convert the model")

    def load(self, model, out, n_threads):
        import onnxruntime as ort
        path = next(out.glob("*.onnx"))
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = n_threads, 1
        so.log_severity_level = 3  # classifiers warn about the label output's shape on every call
        return ort.InferenceSession(str(path), so), path.stem

    def predict(self, handle, X, n_threads):
        session, dtype = handle
        p = session.run(None, {"input": X.astype(dtype, copy=False)})[-1]  # classifiers: (label, proba)
        return p[:, 1] if p.ndim == 2 and p.shape[1] == 2 else p


class Daal4py(Engine):
    name, package, modules = "daal4py", "scikit-learn-intelex", ("daal4py", "lightgbm")  # daal4py ships inside it since 2025

    def load(self, model, out, n_threads):  # the converted model cannot be saved, so conversion is load time
        import daal4py
        import lightgbm as lgb
        return daal4py.mb.convert_model(lgb.Booster(model_file=str(model)))

    def predict(self, m, X, n_threads):
        import daal4py
        daal4py.daalinit(n_threads)  # process-wide setting; cheap, but must be reset when the thread count changes
        if m._is_regression:
            return m.predict(X)
        p = m.predict_proba(X)
        return p[:, 1] if p.shape[1] == 2 else p


class Lignum(Engine):
    name, package, modules = "lignum", "pylignum", ("lignum",)

    def compile(self, model, out):
        import lignum
        lignum.load(str(model)).compile(library=out / "lignum")

    def load(self, model, out, n_threads):
        import lignum
        m = lignum.load(str(model))
        m.load_compiled(out / "lignum")
        return m

    def predict(self, m, X, n_threads):
        return m.predict(X, n_jobs=n_threads)


class LgbmJIT(Engine):
    name, package, modules = "lgbmjit", "lgbmjit", ("lgbmjit",)

    def load(self, model, out, n_threads):  # in-memory JIT: nothing to save, so compiling is load time
        import lgbmjit
        return lgbmjit.Model(str(model)).compile()

    def predict(self, m, X, n_threads):
        return m.predict(X, num_threads=n_threads)


class Fastleaves(Engine):
    name, package, modules = "fastleaves", "fastleaves", ("fastleaves",)

    def load(self, model, out, n_threads):
        import fastleaves
        return fastleaves.Booster(model_file=str(model))

    def predict(self, b, X, n_threads):
        return b.predict(X, num_threads=n_threads)


def _sklearn_model(model):
    """lightgbm's scikit-learn wrapper around the Booster in model.txt, for converters (hummingbird, m2cgen) that
    accept LGBMClassifier/LGBMRegressor only. Classifier for binary and multiclass objectives, else regressor."""
    import lightgbm as lgb
    b = lgb.Booster(model_file=str(model))
    objective = b.dump_model()["objective"].split()[0]
    if objective in ("binary", "multiclass", "multiclassova"):
        m = lgb.LGBMClassifier(objective=objective)
        m._n_classes = max(2, b.num_model_per_iteration())
        m._classes = np.arange(m._n_classes)
    else:
        m = lgb.LGBMRegressor(objective=objective)
    m.boosting_type = b.params.get("boosting", "gbdt")
    m._Booster, m._n_features, m._objective, m.fitted_ = b, b.num_feature(), objective, True
    return m


class Hummingbird(Engine):
    """Compiles the trees into PyTorch tensor operations (hummingbird's default `torch` backend), on CPU.
    torch's thread count is process-wide, so predict sets it (cheap) like daal4py."""
    name, package, modules = "hummingbird", "hummingbird-ml", ("hummingbird.ml", "torch")

    def compile(self, model, out):
        import hummingbird.ml
        hummingbird.ml.convert(_sklearn_model(model), "torch", device="cpu").save(str(out / "hummingbird"))

    def load(self, model, out, n_threads):
        import hummingbird.ml
        m = hummingbird.ml.load(str(out / "hummingbird"), override_flag=True)  # our own file: skip the digest check
        return m, hasattr(m, "predict_proba")

    def predict(self, handle, X, n_threads):
        import torch
        m, classifier = handle
        torch.set_num_threads(n_threads)
        if not classifier:
            return m.predict(X)
        p = m.predict_proba(X)
        return p[:, 1] if p.shape[1] == 2 else p


class M2cgen(Engine):
    """m2cgen writes the model as one C function per row (`score`); the batch loop around it is ours, single-threaded
    since m2cgen has none (n_threads is ignored). gcc -O3 -march=native, like tl2cgen; needs gcc (not on Windows)."""
    name, package, modules = "m2cgen", "m2cgen", ("m2cgen", "lightgbm")
    programs = ("gcc",)
    lib = "m2cgen.so"

    def compile(self, model, out):
        import subprocess

        import m2cgen
        sys.setrecursionlimit(100_000)  # m2cgen recurses once per tree level and once per tree
        code = m2cgen.export_to_c(_sklearn_model(model))
        # classifiers write k probabilities into `output` (k = 2 for binary); everything else returns one value
        k = int(re.findall(r"memcpy\(output, .*?(\d+) \* sizeof\(double\)\);", code, re.S)[-1]) \
            if "void score(" in code else 0
        (out / "m2cgen.c").write_text(code + f"""
void predict_batch(double *X, long n, long n_features, double *out) {{
    for (long i = 0; i < n; i++)
        {"out[i] = score(X + i * n_features);" if k == 0 else f"score(X + i * n_features, out + i * {k});"}
}}
""")
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(out / self.lib),
                        str(out / "m2cgen.c"), "-lm"], check=True, capture_output=True)
        (out / "n_outputs").write_text(str(k))

    def load(self, model, out, n_threads):
        import ctypes
        lib = ctypes.CDLL(str(out / self.lib))
        lib.predict_batch.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_long, ctypes.c_void_p]
        lib.predict_batch.restype = None
        return lib, int((out / "n_outputs").read_text())

    def predict(self, handle, X, n_threads):
        lib, k = handle
        X = np.ascontiguousarray(X, dtype=np.float64)
        p = np.empty((X.shape[0], k) if k else X.shape[0])
        lib.predict_batch(X.ctypes.data, X.shape[0], X.shape[1], p.ctypes.data)
        return p[:, 1] if k == 2 else p


class Timber(Engine):
    """timber-compiler: model.txt -> optimized IR -> C99, built by timber itself (gcc -O3). float32 input; its batch
    function is single-threaded, so n_threads is ignored. Needs gcc (not on Windows).
    Its default optimizer drops leaves below 0.001 and quantizes thresholds (errors up to 1.5 on lleaves/boston_housing);
    both are turned off here, the remaining passes are lossless."""
    name, package, modules = "timber", "timber-compiler", ("timber.runtime.predictor",)
    programs = ("gcc",)

    def compile(self, model, out):
        from timber.codegen.c99 import C99Emitter
        from timber.frontends import parse_model
        from timber.optimizer.pipeline import OptimizerPipeline
        from timber.runtime.predictor import TimberPredictor
        ir = OptimizerPipeline(dead_leaf_threshold=0, enable_quantization=False).run(parse_model(str(model), format_hint="lightgbm")).ir
        C99Emitter().emit(ir).write(out / "timber")
        TimberPredictor.from_artifact(out / "timber", build=True)  # builds the shared library next to the C files

    def load(self, model, out, n_threads):
        from timber.runtime.predictor import TimberPredictor
        return TimberPredictor.from_artifact(out / "timber", build=False)

    def predict(self, m, X, n_threads):
        return m.predict(X)  # converts to float32 itself


class NvForest(Engine):
    """NVIDIA's Forest Inference Library (nvforest, formerly cuML FIL) on CPU, double precision as in model.txt.
    It reads n_threads from its own bundled OpenMP runtime (a second copy of libgomp, not the one lightgbm uses),
    so predict sets that runtime's thread count (0.2 us) like daal4py. Linux only."""
    name, package, modules = "nvforest", "nvforest-cu13", ("nvforest",)

    def load(self, model, out, n_threads):  # nothing to save: loading builds the in-memory forest
        import ctypes
        import glob
        import os

        import nvforest
        lib = glob.glob(os.path.join(os.path.dirname(nvforest.__file__), "..", "libnvforest_cu*.libs", "libgomp-*"))
        gomp = ctypes.CDLL(os.path.basename(lib[0]))  # by soname: the copy already loaded, whichever wheel it came from
        m = nvforest.load_model(model, model_type="lightgbm", device="cpu", precision="double")
        return m, gomp

    def predict(self, handle, X, n_threads):
        m, gomp = handle
        gomp.omp_set_num_threads(n_threads)
        if not m.is_classifier:
            return m.predict(X)
        p = m.predict_proba(X)
        return p[:, 1] if p.shape[1] == 2 else p


ENGINES = {e.name: e for e in [LightGBM(), Lleaves(), TL2cgen(), TreeliteGTIL(), OnnxRuntime(), Daal4py(),
                               Lignum(), LgbmJIT(), Fastleaves(), Hummingbird(), M2cgen(), Timber(),
                               NvForest()]}
