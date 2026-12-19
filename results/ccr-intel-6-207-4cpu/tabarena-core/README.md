# tabarena-core on ccr-intel-6-207-4cpu

Intel(R) Xeon(R) Processor @ 2.10GHz (4 CPUs, avx2 avx512f), governor None. Campaign file: [`campaigns/tabarena-core.toml`](../../../campaigns/tabarena-core.toml). Full records, with software versions and commit: the JSON files next to this page.

**Shared cloud host (Claude Code cloud session)**: cores not pinned, other tenants on the host; treat differences below about 30% as noise.

[Notes](NOTES.md) on this run:

- **Preliminary**: a shared 4-vCPU cloud VM (15 GB RAM); most cells at batches of 10,000 rows and more are the
  median of only 3 calls.
- **Incomplete**: lleaves on `houses/r184` and all of `physiochemical_protein/c1` were not measured; lleaves on
  `houses/r147` ran out of memory while compiling (a limit of this VM, not of lleaves).
- **nvforest** ran in a separate run, with its own lightgbm reference: its speed-ups are against that run's lightgbm.
- **Amazon_employee_access and SDSS17** are slower than lightgbm on every engine: their splits test sets of
  about 30 categories, which lightgbm does with one bitset lookup and the other engines with many comparisons.

**Figures** (`lgbmbench figures`): [pareto](figures/pareto.png), [speedup_by_batch](figures/speedup_by_batch.png)

## model:tabarena/Amazon_employee_access/c1

179 trees, 9 features, model sha256 73ee8199aef7, real input; measured 2026-11-28, 2026-11-29

**Setup**: median over fresh processes. Cold start = import + compile + load + first predict call; warm start skips compile (model already compiled). Second call is shown for comparison with the first: a large gap means setup work happens lazily inside predict.

| engine | version | import | compile | load | first call (second) | cold start | warm start | bit-exact | max rel. error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| lightgbm | 4.7.0 | 1.08 s | — | 16.8 ms | 416.8 µs (99.0 µs) | 1.10 s | 1.10 s | yes | 0 |
| tl2cgen | 1.0.0 | 94.0 ms | 20.32 s | 610.3 µs | 1.0 ms (469.6 µs) | 20.41 s | 102.1 ms | yes | 0 |
| lleaves | 1.4.1@5e977601ae | 215.8 ms | 60.54 s | 28.0 ms | 2.1 ms (1.4 ms) | 60.78 s | 263.3 ms | no | 3.1e-15 |
| onnxruntime | 1.32.0 | 23.3 ms | 3.14 s | 69.2 ms | 431.3 µs (158.5 µs) | 3.23 s | 136.3 ms | no | 2.4e-06 |
| nvforest | 26.10.0 | 260.6 ms | — | 60.2 ms | 513.3 µs (83.7 µs) | 345.3 ms | 345.3 ms | no | 2.9e-15 |

**Break-even vs lightgbm**: rows to predict before the engine's longer setup has paid off, with run time per row from batch 1,000,000. Setup here excludes import (paid once per process, not per model). Cold start / warm start.

| engine | 1 thread(s) | 4 thread(s) |
| --- | --- | --- |
| tl2cgen |  | never / only below 349 rows |
| lleaves |  | never / never |
| onnxruntime |  | never / never |
| nvforest |  | never / never |

**1 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 49.1 µs† (1.0×) [131.4 µs] | 2.6 ms† (1.0×) [3.2 ms] | 188.1 ms (1.0×) | 2.16 s (1.0×) |  |
| tl2cgen | 302.7 µs† (0.1×) [472.0 µs] | 19.6 ms (0.1×) [22.5 ms] | 2.01 s (0.1×) | 19.41 s (0.1×) |  |
| lleaves | 144.1 µs† (0.3×) [251.7 µs] | 3.6 ms (0.5×) [3.9 ms] | 372.4 ms† (0.4×) | 3.41 s (0.5×) |  |
| onnxruntime | 202.5 µs† (0.2×) [370.6 µs] | 16.6 ms (0.1×) [18.7 ms] | 1.67 s (0.1×) | 17.03 s (0.1×) |  |
| nvforest | 79.8 µs† (0.6×) [167.6 µs] | 4.8 ms† (0.6×) [5.2 ms] | 393.6 ms (0.5×) | 4.13 s (0.5×) |  |

**4 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 48.4 µs† (1.0×) [119.6 µs] | 829.6 µs† (1.0×) [1.5 ms] | 62.0 ms† (1.0×) | 596.3 ms (1.0×) | 5.32 s (1.0×) |
| tl2cgen | 305.1 µs† (0.1×) [609.3 µs] | 5.9 ms† (0.1×) [8.4 ms] | 529.5 ms (0.1×) | 5.10 s (0.1×) | 50.19 s (0.1×) |
| lleaves | 1.1 ms† (0.0×) [1.9 ms] | 2.7 ms† (0.2×) [3.7 ms] | 88.6 ms (0.6×) | 878.2 ms (0.5×) | 8.57 s (0.5×) |
| onnxruntime | 61.7 µs† (0.7×) [108.9 µs] | 5.5 ms† (0.1×) [7.9 ms] | 482.2 ms (0.1×) | 4.66 s (0.1×) | 46.91 s (0.1×) |
| nvforest | 29.5 µs† (1.6×) [80.7 µs] | 1.5 ms (0.5×) [3.6 ms] | 123.3 ms† (0.5×) | 1.12 s (0.5×) | 11.47 s (0.5×) |

**Failures**

| engine | stage | threads | batch | error |
| --- | --- | --- | --- | --- |
| fastleaves | setup |  |  | RuntimeError: fastleaves.UnsupportedError: not supported: feature 0 has 809 categories in its splits, at most 255 |

## model:tabarena/Bioresponse/c1

517 trees, 1776 features, model sha256 4b5542db418b, real input; measured 2026-11-28, 2026-11-29

**Setup**: median over fresh processes. Cold start = import + compile + load + first predict call; warm start skips compile (model already compiled). Second call is shown for comparison with the first: a large gap means setup work happens lazily inside predict.

| engine | version | import | compile | load | first call (second) | cold start | warm start | bit-exact | max rel. error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| lightgbm | 4.7.0 | 1.08 s | — | 21.8 ms | 459.0 µs (134.6 µs) | 1.10 s | 1.10 s | yes | 0 |
| tl2cgen | 1.0.0 | 94.0 ms | 2.26 s | 261.6 µs | 497.0 µs (169.0 µs) | 2.35 s | 93.1 ms | yes | 0 |
| lleaves | 1.4.1@5e977601ae | 205.4 ms | 280.88 s | 18.8 ms | 566.4 µs (567.8 µs) | 281.10 s | 237.7 ms | no | 1.7e-14 |
| onnxruntime | 1.32.0 | 21.9 ms | 1.35 s | 17.7 ms | 198.2 µs (32.8 µs) | 1.39 s | 45.0 ms | no | 0.027 |
| nvforest | 26.10.0 | 266.8 ms | — | 46.8 ms | 373.9 µs (40.6 µs) | 316.4 ms | 316.4 ms | no | 1.6e-14 |

**Break-even vs lightgbm**: rows to predict before the engine's longer setup has paid off, with run time per row from batch 100,000. Setup here excludes import (paid once per process, not per model). Cold start / warm start.

| engine | 1 thread(s) | 4 thread(s) |
| --- | --- | --- |
| tl2cgen | never / only below 27.4k rows | never / only below 3.95k rows |
| lleaves | 11.9M rows / always | 50.3M rows / always |
| onnxruntime | 101k rows / 73 rows | 8.68M rows / 6.27k rows |
| nvforest | 42.2k rows / 42.2k rows | 32.6k rows / 32.6k rows |

**1 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 |
| --- | ---: | ---: | ---: | ---: |
| lightgbm | 82.0 µs† (1.0×) [189.7 µs] | 5.0 ms (1.0×) [7.2 ms] | 517.0 ms (1.0×) | 5.01 s (1.0×) |
| tl2cgen | 70.3 µs† (0.9×) [196.1 µs] | 3.5 ms† (1.2×) [6.7 ms] | 392.9 ms (1.0×) | 4.05 s (1.0×) |
| lleaves | 19.0 µs† (3.3×) [52.1 µs] | 1.2 ms† (3.4×) [1.8 ms] | 127.5 ms† (3.1×) | 1.61 s (2.5×) |
| onnxruntime | 37.4 µs† (1.7×) [64.1 µs] | 2.5 ms† (1.6×) [3.0 ms] | 262.8 ms (1.5×) | 2.63 s (1.5×) |
| nvforest | 50.5 µs† (1.6×) [96.7 µs] | 4.2 ms† (1.2×) [10.1 ms] | 454.0 ms (1.1×) | 4.95 s (1.0×) |

**4 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 |
| --- | ---: | ---: | ---: | ---: |
| lightgbm | 84.7 µs† (1.0×) [168.6 µs] | 1.6 ms† (1.0×) [3.4 ms] | 145.9 ms (1.0×) | 1.46 s† (1.0×) |
| tl2cgen | 67.6 µs† (1.1×) [126.3 µs] | 1.2 ms† (1.0×) [1.9 ms] | 148.6 ms (0.7×) | 1.55 s (0.6×) |
| lleaves | 136.9 µs† (0.5×) [311.5 µs] | 962.8 µs† (1.1×) [1.2 ms] | 31.5 ms† (3.3×) | 445.4 ms (2.3×) |
| onnxruntime | 22.5 µs† (3.2×) [54.3 µs] | 903.9 µs† (1.2×) [1.2 ms] | 88.6 ms (1.2×) | 988.2 ms (1.0×) |
| nvforest | 31.9 µs† (2.7×) [84.0 µs] | 1.4 ms (1.1×) [3.4 ms] | 175.6 ms (0.8×) | 1.38 s (1.1×) |

**Failures**

| engine | stage | threads | batch | error |
| --- | --- | --- | --- | --- |
| fastleaves | setup |  |  | RuntimeError: fastleaves.UnsupportedError: not supported: 828 features used in splits, at most 256 |

## model:tabarena/MIC/c1

216 trees, 111 features, model sha256 9036ac65ec07, real input; measured 2026-11-28, 2026-11-29

**Setup**: median over fresh processes. Cold start = import + compile + load + first predict call; warm start skips compile (model already compiled). Second call is shown for comparison with the first: a large gap means setup work happens lazily inside predict.

| engine | version | import | compile | load | first call (second) | cold start | warm start | bit-exact | max rel. error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| lightgbm | 4.7.0 | 1.02 s | — | 13.5 ms | 483.3 µs (151.6 µs) | 1.03 s | 1.03 s | yes | 0 |
| tl2cgen | 1.0.0 | 92.4 ms | 1.49 s | 306.1 µs | 428.5 µs (79.9 µs) | 1.59 s | 94.0 ms | yes | 0 |
| lleaves | 1.4.1@5e977601ae | 193.4 ms | 10.34 s | 6.7 ms | 507.3 µs (394.7 µs) | 10.54 s | 203.5 ms | no | 4.9e-15 |
| onnxruntime | 1.32.0 | 21.5 ms | 975.5 ms | 8.9 ms | 183.9 µs (43.5 µs) | 1.01 s | 33.6 ms | no | 1.6e-06 |
| nvforest | 26.10.0 | 298.5 ms | — | 29.8 ms | 434.8 µs (43.3 µs) | 328.6 ms | 328.6 ms | no | 4.6e-15 |

**Break-even vs lightgbm**: rows to predict before the engine's longer setup has paid off, with run time per row from batch 1,000,000. Setup here excludes import (paid once per process, not per model). Cold start / warm start.

| engine | 1 thread(s) | 4 thread(s) |
| --- | --- | --- |
| tl2cgen |  | 625k rows / always |
| lleaves |  | 2.45M rows / always |
| onnxruntime |  | 1.02M rows / always |
| nvforest |  | 112k rows / 112k rows |

**1 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 50.5 µs† (1.0×) [117.2 µs] | 2.4 ms (1.0×) [3.5 ms] | 230.7 ms (1.0×) | 2.51 s (1.0×) |  |
| tl2cgen | 25.6 µs† (1.6×) [66.3 µs] | 769.2 µs† (2.2×) [1.1 ms] | 75.0 ms† (2.4×) | 699.1 ms (2.6×) |  |
| lleaves | 9.8 µs† (4.3×) [32.8 µs] | 253.9 µs† (6.8×) [423.6 µs] | 20.1 ms† (9.1×) | 154.5 ms (11.6×) |  |
| onnxruntime | 23.9 µs† (1.8×) [48.0 µs] | 1.3 ms† (1.3×) [1.6 ms] | 126.3 ms (1.5×) | 1.21 s (1.5×) |  |
| nvforest | 28.2 µs† (1.8×) [53.2 µs] | 2.0 ms† (1.2×) [3.2 ms] | 172.9 ms (1.3×) | 1.77 s (1.4×) |  |

**4 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 53.3 µs† (1.0×) [164.0 µs] | 802.9 µs† (1.0×) [2.4 ms] | 70.9 ms (1.0×) | 683.3 ms† (1.0×) | 6.46 s (1.0×) |
| tl2cgen | 29.1 µs† (1.4×) [77.5 µs] | 244.9 µs† (2.2×) [391.9 µs] | 21.8 ms† (2.1×) | 231.8 ms (2.0×) | 2.28 s (2.0×) |
| lleaves | 125.6 µs† (0.3×) [252.9 µs] | 528.1 µs† (1.0×) [808.0 µs] | 7.0 ms† (6.6×) | 47.6 ms† (9.8×) | 442.5 ms† (10.5×) |
| onnxruntime | 14.0 µs† (3.0×) [36.1 µs] | 370.7 µs† (1.4×) [477.5 µs] | 35.7 ms† (1.3×) | 381.7 ms† (1.2×) | 3.70 s (1.3×) |
| nvforest | 17.9 µs† (3.0×) [48.9 µs] | 671.8 µs† (1.2×) [2.1 ms] | 71.1 ms† (1.0×) | 629.3 ms (1.1×) | 6.32 s (1.0×) |

**Failures**

| engine | stage | threads | batch | error |
| --- | --- | --- | --- | --- |
| fastleaves | setup |  |  | RuntimeError: fastleaves.UnsupportedError: not supported: multiclass models |

## model:tabarena/QSAR-TID-11/c1

889 trees, 1024 features, model sha256 24830d367a64, real input; measured 2026-11-28, 2026-11-29

**Setup**: median over fresh processes. Cold start = import + compile + load + first predict call; warm start skips compile (model already compiled). Second call is shown for comparison with the first: a large gap means setup work happens lazily inside predict.

| engine | version | import | compile | load | first call (second) | cold start | warm start | bit-exact | max rel. error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| lightgbm | 4.7.0 | 1.02 s | — | 20.9 ms | 551.3 µs (250.8 µs) | 1.04 s | 1.04 s | yes | 0 |
| tl2cgen | 1.0.0 | 94.6 ms | 3.97 s | 275.3 µs | 611.8 µs (252.2 µs) | 4.06 s | 93.8 ms | yes | 0 |
| lleaves | 1.4.1@5e977601ae | 207.8 ms | 184.15 s | 18.0 ms | 859.1 µs (401.0 µs) | 184.38 s | 223.3 ms | no | 5.6e-15 |
| onnxruntime | 1.32.0 | 27.9 ms | 1.55 s | 28.2 ms | 279.6 µs (102.9 µs) | 1.61 s | 93.7 ms | no | 9.7e-08 |
| nvforest | 26.10.0 | 256.6 ms | — | 80.6 ms | 455.3 µs (47.1 µs) | 337.4 ms | 337.4 ms | no | 5.6e-15 |

**Break-even vs lightgbm**: rows to predict before the engine's longer setup has paid off, with run time per row from batch 100,000. Setup here excludes import (paid once per process, not per model). Cold start / warm start.

| engine | 1 thread(s) | 4 thread(s) |
| --- | --- | --- |
| tl2cgen | never / only below 266 rows | never / only below 844 rows |
| lleaves | 6.77M rows / always | 28.2M rows / always |
| onnxruntime | 69.3k rows / 1.76k rows | 479k rows / 12.1k rows |
| nvforest | 4.69k rows / 4.69k rows | never / never |

**1 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 |
| --- | ---: | ---: | ---: | ---: |
| lightgbm | 115.7 µs† (1.0×) [259.4 µs] | 6.6 ms (1.0×) [7.7 ms] | 661.8 ms (1.0×) | 7.18 s (1.0×) |
| tl2cgen | 194.4 µs† (0.5×) [393.3 µs] | 12.5 ms† (0.4×) [15.1 ms] | 1.25 s (0.4×) | 12.66 s (0.4×) |
| lleaves | 25.0 µs† (3.6×) [70.1 µs] | 1.3 ms† (3.9×) [1.6 ms] | 137.3 ms (3.5×) | 2.25 s (2.2×) |
| onnxruntime | 53.6 µs† (1.7×) [199.0 µs] | 2.8 ms† (1.9×) [3.2 ms] | 252.2 ms (1.9×) | 2.73 s (1.8×) |
| nvforest | 64.5 µs† (1.8×) [124.6 µs] | 4.4 ms (1.5×) [5.4 ms] | 596.4 ms (1.1×) | 5.91 s (1.2×) |

**4 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 |
| --- | ---: | ---: | ---: | ---: |
| lightgbm | 130.9 µs† (1.0×) [286.0 µs] | 2.1 ms† (1.0×) [2.6 ms] | 187.2 ms† (1.0×) | 1.96 s† (1.0×) |
| tl2cgen | 189.3 µs† (0.5×) [289.8 µs] | 3.4 ms† (0.4×) [4.2 ms] | 364.7 ms (0.3×) | 3.69 s (0.3×) |
| lleaves | 136.4 µs† (0.7×) [328.5 µs] | 1.0 ms† (1.3×) [2.2 ms] | 37.0 ms (3.2×) | 613.7 ms (2.1×) |
| onnxruntime | 21.5 µs† (4.3×) [41.1 µs] | 939.1 µs† (1.4×) [2.1 ms] | 92.8 ms (1.3×) | 941.3 ms (1.3×) |
| nvforest | 29.9 µs† (4.4×) [67.3 µs] | 1.6 ms† (1.3×) [4.8 ms] | 158.6 ms (1.2×) | 2.01 s (1.0×) |

**Failures**

| engine | stage | threads | batch | error |
| --- | --- | --- | --- | --- |
| fastleaves | setup |  |  | RuntimeError: fastleaves.UnsupportedError: not supported: 970 features used in splits, at most 256 |

## model:tabarena/SDSS17/c1

249 trees, 11 features, model sha256 5cff9ea4bc14, real input; measured 2026-11-28, 2026-11-29

**Setup**: median over fresh processes. Cold start = import + compile + load + first predict call; warm start skips compile (model already compiled). Second call is shown for comparison with the first: a large gap means setup work happens lazily inside predict.

| engine | version | import | compile | load | first call (second) | cold start | warm start | bit-exact | max rel. error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| lightgbm | 4.7.0 | 1.18 s | — | 17.5 ms | 475.4 µs (135.4 µs) | 1.19 s | 1.19 s | yes | 0 |
| tl2cgen | 1.0.0 | 93.4 ms | 12.29 s | 355.7 µs | 524.0 µs (194.3 µs) | 12.39 s | 90.7 ms | yes | 0 |
| lleaves | 1.4.1@5e977601ae | 227.0 ms | 25.54 s | 15.2 ms | 1.1 ms (840.7 µs) | 25.78 s | 226.0 ms | no | 5.6e-15 |
| onnxruntime | 1.32.0 | 26.3 ms | 1.93 s | 43.0 ms | 320.8 µs (106.5 µs) | 2.00 s | 107.5 ms | no | 1.2e-06 |
| nvforest | 26.10.0 | 278.9 ms | — | 46.7 ms | 477.9 µs (43.8 µs) | 326.0 ms | 326.0 ms | no | 5.3e-15 |

**Break-even vs lightgbm**: rows to predict before the engine's longer setup has paid off, with run time per row from batch 1,000,000. Setup here excludes import (paid once per process, not per model). Cold start / warm start.

| engine | 1 thread(s) | 4 thread(s) |
| --- | --- | --- |
| tl2cgen |  | never / only below 1.63k rows |
| lleaves |  | never / never |
| onnxruntime |  | never / never |
| nvforest |  | never / never |

**1 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 39.5 µs† (1.0×) [121.4 µs] | 1.7 ms† (1.0×) [2.1 ms] | 110.2 ms (1.0×) | 1.09 s (1.0×) |  |
| tl2cgen | 92.5 µs† (0.4×) [202.0 µs] | 4.9 ms† (0.2×) [6.3 ms] | 493.8 ms (0.2×) | 4.96 s (0.2×) |  |
| lleaves | 29.7 µs† (1.2×) [75.1 µs] | 1.2 ms† (0.8×) [1.6 ms] | 102.0 ms (0.9×) | 1.03 s (0.9×) |  |
| onnxruntime | 82.1 µs† (0.4×) [178.7 µs] | 6.5 ms† (0.1×) [8.4 ms] | 641.2 ms (0.1×) | 6.27 s (0.1×) |  |
| nvforest | 28.3 µs† (1.4×) [69.5 µs] | 2.4 ms† (0.7×) [2.7 ms] | 157.7 ms (0.7×) | 1.57 s (0.7×) |  |

**4 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 47.2 µs† (1.0×) [132.4 µs] | 444.8 µs† (1.0×) [1.4 ms] | 38.5 ms (1.0×) | 330.1 ms (1.0×) | 3.30 s (1.0×) |
| tl2cgen | 96.1 µs† (0.3×) [218.7 µs] | 1.6 ms† (0.2×) [2.9 ms] | 135.1 ms (0.2×) | 1.38 s (0.2×) | 12.84 s (0.2×) |
| lleaves | 500.2 µs† (0.1×) [2.2 ms] | 1.5 ms† (0.2×) [2.0 ms] | 29.0 ms† (0.8×) | 260.0 ms (0.9×) | 2.62 s (0.9×) |
| onnxruntime | 50.4 µs† (0.6×) [91.7 µs] | 3.4 ms† (0.1×) [5.1 ms] | 337.6 ms (0.1×) | 3.29 s (0.1×) | 32.25 s (0.1×) |
| nvforest | 20.0 µs† (2.4×) [58.2 µs] | 740.1 µs† (0.6×) [1.3 ms] | 87.3 ms† (0.4×) | 754.9 ms (0.4×) | 7.49 s (0.4×) |

**Failures**

| engine | stage | threads | batch | error |
| --- | --- | --- | --- | --- |
| fastleaves | setup |  |  | RuntimeError: fastleaves.UnsupportedError: not supported: multiclass models |

## model:tabarena/bank-marketing/c1

102 trees, 13 features, model sha256 afd4a55fec2f, real input; measured 2026-11-28, 2026-11-29

**Setup**: median over fresh processes. Cold start = import + compile + load + first predict call; warm start skips compile (model already compiled). Second call is shown for comparison with the first: a large gap means setup work happens lazily inside predict.

| engine | version | import | compile | load | first call (second) | cold start | warm start | bit-exact | max rel. error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| lightgbm | 4.7.0 | 1.08 s | — | 12.5 ms | 348.9 µs (137.1 µs) | 1.09 s | 1.09 s | yes | 0 |
| tl2cgen | 1.0.0 | 94.2 ms | 804.6 ms | 245.3 µs | 383.4 µs (69.2 µs) | 899.4 ms | 98.8 ms | yes | 0 |
| lleaves | 1.4.1@5e977601ae | 223.4 ms | 4.51 s | 4.5 ms | 604.9 µs (281.5 µs) | 4.74 s | 233.9 ms | no | 2.6e-15 |
| onnxruntime | 1.32.0 | 25.9 ms | 1.04 s | 6.7 ms | 208.4 µs (32.3 µs) | 1.08 s | 40.2 ms | no | 7e-06 |
| fastleaves | 0.6.0 | 522.7 µs | — | 3.1 ms | 107.7 µs (24.5 µs) | 3.7 ms | 3.7 ms | yes | 0 |
| nvforest | 26.10.0 | 262.6 ms | — | 11.1 ms | 230.3 µs (25.2 µs) | 275.6 ms | 275.6 ms | no | 2.6e-15 |

**Break-even vs lightgbm**: rows to predict before the engine's longer setup has paid off, with run time per row from batch 1,000,000. Setup here excludes import (paid once per process, not per model). Cold start / warm start.

| engine | 1 thread(s) | 4 thread(s) |
| --- | --- | --- |
| tl2cgen |  | 883k rows / always |
| lleaves |  | 3.8M rows / always |
| onnxruntime |  | never / never |
| fastleaves |  | always / always |
| nvforest |  | only below 11.2k rows / only below 11.2k rows |

**1 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 33.3 µs† (1.0×) [94.5 µs] | 774.5 µs† (1.0×) [1.5 ms] | 69.4 ms† (1.0×) | 649.0 ms (1.0×) |  |
| tl2cgen | 20.5 µs† (1.3×) [54.6 µs] | 194.8 µs† (3.0×) [408.4 µs] | 16.5 ms (3.3×) | 160.4 ms (3.4×) |  |
| lleaves | 7.8 µs† (3.4×) [25.4 µs] | 90.7 µs† (6.4×) [132.9 µs] | 9.1 ms† (6.0×) | 70.2 ms (7.7×) |  |
| onnxruntime | 13.3 µs† (2.0×) [52.2 µs] | 462.1 µs† (1.3×) [641.1 µs] | 45.8 ms (1.2×) | 456.2 ms (1.2×) |  |
| fastleaves | 19.3 µs† (1.4×) [39.0 µs] | 119.4 µs† (4.9×) [209.5 µs] | 8.0 ms (6.8×) | 89.1 ms† (6.1×) |  |
| nvforest | 12.7 µs† (2.6×) [34.5 µs] | 595.0 µs† (1.3×) [860.0 µs] | 52.0 ms† (1.3×) | 509.0 ms (1.3×) |  |

**4 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 40.2 µs† (1.0×) [95.6 µs] | 238.5 µs† (1.0×) [420.3 µs] | 19.8 ms (1.0×) | 209.3 ms (1.0×) | 1.85 s (1.0×) |
| tl2cgen | 21.8 µs† (1.3×) [103.5 µs] | 74.9 µs† (2.5×) [225.2 µs] | 5.1 ms† (3.0×) | 42.6 ms (3.3×) | 504.7 ms (2.8×) |
| lleaves | 142.8 µs† (0.2×) [398.5 µs] | 517.4 µs† (0.4×) [830.4 µs] | 3.6 ms† (4.2×) | 24.1 ms† (5.9×) | 217.8 ms† (6.4×) |
| onnxruntime | 11.4 µs† (2.5×) [29.8 µs] | 196.6 µs† (1.0×) [318.8 µs] | 15.0 ms† (1.0×) | 168.4 ms† (0.8×) | 1.51 s (0.9×) |
| fastleaves | 19.6 µs† (1.5×) [38.1 µs] | 118.3 µs† (1.6×) [175.0 µs] | 3.4 ms (4.5×) | 22.3 ms† (6.4×) | 209.4 ms (6.7×) |
| nvforest | 15.8 µs† (2.5×) [45.0 µs] | 248.8 µs† (1.0×) [414.6 µs] | 22.2 ms† (0.9×) | 234.9 ms† (0.9×) | 2.02 s† (0.9×) |

## model:tabarena/customer_satisfaction_in_airline/c1

2272 trees, 21 features, model sha256 e2dddf8cd475, real input; measured 2026-11-28, 2026-11-29

**Setup**: median over fresh processes. Cold start = import + compile + load + first predict call; warm start skips compile (model already compiled). Second call is shown for comparison with the first: a large gap means setup work happens lazily inside predict.

| engine | version | import | compile | load | first call (second) | cold start | warm start | bit-exact | max rel. error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| lightgbm | 4.7.0 | 989.6 ms | — | 38.3 ms | 853.7 µs (611.1 µs) | 1.03 s | 1.03 s | yes | 0 |
| tl2cgen | 1.0.0 | 97.6 ms | 26.89 s | 465.1 µs | 842.0 µs (307.4 µs) | 26.99 s | 107.9 ms | yes | 0 |
| lleaves | 1.4.1@5e977601ae | 258.7 ms | 226.69 s | 77.5 ms | 830.0 µs (451.3 µs) | 227.02 s | 304.4 ms | no | 7.6e-14 |
| onnxruntime | 1.32.0 | 22.4 ms | 3.08 s | 96.8 ms | 406.9 µs (126.3 µs) | 3.20 s | 169.6 ms | no | 0.16 |
| fastleaves | 0.6.0 | 553.6 µs | — | 72.4 ms | 383.7 µs (232.0 µs) | 73.3 ms | 73.3 ms | yes | 0 |
| nvforest | 26.10.0 | 302.3 ms | — | 247.9 ms | 481.0 µs (78.2 µs) | 535.8 ms | 535.8 ms | no | 8e-14 |

**Break-even vs lightgbm**: rows to predict before the engine's longer setup has paid off, with run time per row from batch 1,000,000. Setup here excludes import (paid once per process, not per model). Cold start / warm start.

| engine | 1 thread(s) | 4 thread(s) |
| --- | --- | --- |
| tl2cgen |  | 1.22M rows / always |
| lleaves |  | 5.14M rows / 887 rows |
| onnxruntime |  | 115k rows / 3.88k rows |
| fastleaves |  | 744 rows / 744 rows |
| nvforest |  | 6.57k rows / 6.57k rows |

**1 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 372.9 µs† (1.0×) [494.1 µs] | 22.3 ms (1.0×) [28.4 ms] | 2.31 s (1.0×) | 22.95 s (1.0×) |  |
| tl2cgen | 171.1 µs† (1.5×) [292.5 µs] | 10.3 ms (2.0×) [13.8 ms] | 967.3 ms (2.0×) | 9.81 s (2.0×) |  |
| lleaves | 56.8 µs† (4.7×) [161.9 µs] | 2.0 ms† (9.9×) [2.5 ms] | 146.9 ms (13.3×) | 1.25 s (15.6×) |  |
| onnxruntime | 131.7 µs† (2.0×) [243.0 µs] | 6.2 ms (3.3×) [8.9 ms] | 593.6 ms (3.3×) | 5.86 s (3.3×) |  |
| fastleaves | 214.7 µs† (1.2×) [293.1 µs] | 1.7 ms (12.2×) [2.2 ms] | 86.4 ms (22.6×) | 864.1 ms (22.6×) |  |
| nvforest | 145.8 µs† (2.6×) [229.0 µs] | 8.1 ms (2.8×) [9.1 ms] | 610.7 ms (3.8×) | 6.12 s (3.8×) |  |

**4 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 322.9 µs† (1.0×) [565.4 µs] | 6.3 ms† (1.0×) [8.1 ms] | 568.7 ms (1.0×) | 5.58 s (1.0×) | 55.10 s (1.0×) |
| tl2cgen | 172.6 µs† (1.5×) [341.6 µs] | 2.8 ms† (1.9×) [3.8 ms] | 257.1 ms (1.9×) | 2.50 s (2.0×) | 25.26 s (1.9×) |
| lleaves | 260.3 µs† (1.0×) [474.8 µs] | 1.4 ms† (3.9×) [1.8 ms] | 46.0 ms† (10.7×) | 368.8 ms (13.7×) | 3.15 s (15.0×) |
| onnxruntime | 44.7 µs† (5.7×) [81.6 µs] | 2.0 ms† (2.6×) [2.8 ms] | 204.3 ms (2.4×) | 2.03 s (2.5×) | 19.92 s (2.4×) |
| fastleaves | 216.0 µs† (1.2×) [314.9 µs] | 1.7 ms† (3.2×) [3.2 ms] | 34.8 ms (14.1×) | 211.6 ms (23.9×) | 2.13 s (22.2×) |
| nvforest | 50.0 µs† (6.5×) [119.4 µs] | 2.8 ms (2.3×) [5.2 ms] | 220.8 ms (2.6×) | 2.29 s (2.4×) | 23.27 s (2.4×) |

## model:tabarena/diamonds/c1

648 trees, 9 features, model sha256 2650cd16aac5, real input; measured 2026-11-28, 2026-11-29

**Setup**: median over fresh processes. Cold start = import + compile + load + first predict call; warm start skips compile (model already compiled). Second call is shown for comparison with the first: a large gap means setup work happens lazily inside predict.

| engine | version | import | compile | load | first call (second) | cold start | warm start | bit-exact | max rel. error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| lightgbm | 4.7.0 | 1.00 s | — | 17.1 ms | 496.9 µs (181.5 µs) | 1.02 s | 1.02 s | yes | 0 |
| tl2cgen | 1.0.0 | 112.5 ms | 4.96 s | 369.6 µs | 462.8 µs (122.6 µs) | 5.08 s | 90.1 ms | yes | 0 |
| lleaves | 1.4.1@5e977601ae | 200.0 ms | 28.89 s | 21.9 ms | 806.6 µs (299.7 µs) | 29.11 s | 226.1 ms | no | 5e-15 |
| onnxruntime | 1.32.0 | 20.4 ms | 1.41 s | 20.7 ms | 196.1 µs (37.7 µs) | 1.45 s | 80.9 ms | no | 3.4e-07 |
| fastleaves | 0.6.0 | 549.0 µs | — | 17.7 ms | 231.1 µs (123.0 µs) | 18.5 ms | 18.5 ms | yes | 0 |
| nvforest | 26.10.0 | 263.3 ms | — | 86.8 ms | 483.0 µs (54.2 µs) | 350.6 ms | 350.6 ms | no | 4.4e-15 |

**Break-even vs lightgbm**: rows to predict before the engine's longer setup has paid off, with run time per row from batch 1,000,000. Setup here excludes import (paid once per process, not per model). Cold start / warm start.

| engine | 1 thread(s) | 4 thread(s) |
| --- | --- | --- |
| tl2cgen |  | 1.2M rows / always |
| lleaves |  | 4.42M rows / 967 rows |
| onnxruntime |  | 1.59M rows / 44.5k rows |
| fastleaves |  | 58.7 rows / 58.7 rows |
| nvforest |  | 40.5k rows / 40.5k rows |

**1 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 70.2 µs† (1.0×) [184.1 µs] | 3.6 ms (1.0×) [6.8 ms] | 374.4 ms (1.0×) | 3.71 s (1.0×) |  |
| tl2cgen | 39.4 µs† (1.5×) [102.2 µs] | 1.4 ms† (2.2×) [2.4 ms] | 118.2 ms (2.5×) | 1.23 s (2.3×) |  |
| lleaves | 15.0 µs† (3.9×) [48.4 µs] | 503.1 µs† (6.0×) [892.9 µs] | 38.5 ms (7.7×) | 305.2 ms (9.3×) |  |
| onnxruntime | 35.5 µs† (1.6×) [67.9 µs] | 1.8 ms† (1.7×) [2.2 ms] | 165.6 ms (1.8×) | 1.68 s (1.7×) |  |
| fastleaves | 112.8 µs† (0.5×) [146.1 µs] | 632.6 µs† (4.7×) [780.7 µs] | 47.9 ms (6.2×) | 480.9 ms (5.9×) |  |
| nvforest | 45.7 µs† (1.5×) [88.0 µs] | 2.9 ms (1.3×) [3.3 ms] | 238.0 ms (1.6×) | 2.41 s (1.5×) |  |

**4 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 102.1 µs† (1.0×) [296.9 µs] | 1.3 ms† (1.0×) [2.1 ms] | 116.8 ms (1.0×) | 1.08 s† (1.0×) | 9.71 s (1.0×) |
| tl2cgen | 40.5 µs† (1.4×) [102.0 µs] | 449.3 µs† (1.9×) [933.3 µs] | 32.8 ms (2.2×) | 331.2 ms (2.2×) | 3.19 s (2.3×) |
| lleaves | 136.2 µs† (0.4×) [339.5 µs] | 692.7 µs† (1.3×) [965.5 µs] | 11.7 ms (6.2×) | 91.0 ms (8.0×) | 787.9 ms (9.3×) |
| onnxruntime | 18.4 µs† (3.0×) [43.0 µs] | 657.2 µs† (1.3×) [964.7 µs] | 62.0 ms (1.2×) | 622.2 ms (1.2×) | 6.44 s (1.1×) |
| fastleaves | 112.8 µs† (0.5×) [143.2 µs] | 628.4 µs† (1.4×) [736.0 µs] | 19.9 ms† (3.6×) | 128.8 ms (5.7×) | 1.25 s (5.8×) |
| nvforest | 25.2 µs† (4.0×) [64.6 µs] | 1.1 ms† (1.2×) [5.1 ms] | 85.5 ms (1.4×) | 806.9 ms (1.3×) | 7.99 s (1.2×) |

## model:tabarena/heloc/c1

72 trees, 23 features, model sha256 fb0bb194158d, real input; measured 2026-11-28, 2026-11-29

**Setup**: median over fresh processes. Cold start = import + compile + load + first predict call; warm start skips compile (model already compiled). Second call is shown for comparison with the first: a large gap means setup work happens lazily inside predict.

| engine | version | import | compile | load | first call (second) | cold start | warm start | bit-exact | max rel. error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| lightgbm | 4.7.0 | 1.03 s | — | 13.0 ms | 406.4 µs (86.5 µs) | 1.04 s | 1.04 s | yes | 0 |
| tl2cgen | 1.0.0 | 125.5 ms | 1.49 s | 433.5 µs | 860.0 µs (168.4 µs) | 1.62 s | 98.7 ms | yes | 0 |
| lleaves | 1.4.1@5e977601ae | 259.5 ms | 1.53 s | 3.5 ms | 844.5 µs (377.2 µs) | 1.80 s | 223.4 ms | no | 2.1e-15 |
| onnxruntime | 1.32.0 | 36.9 ms | 1.16 s | 5.6 ms | 152.5 µs (25.9 µs) | 1.21 s | 37.9 ms | no | 9e-07 |
| fastleaves | 0.6.0 | 552.1 µs | — | 2.1 ms | 110.1 µs (22.8 µs) | 2.8 ms | 2.8 ms | yes | 0 |
| nvforest | 26.10.0 | 256.3 ms | — | 9.4 ms | 242.9 µs (34.5 µs) | 264.8 ms | 264.8 ms | no | 6.9e-16 |

**Break-even vs lightgbm**: rows to predict before the engine's longer setup has paid off, with run time per row from batch 1,000,000. Setup here excludes import (paid once per process, not per model). Cold start / warm start.

| engine | 1 thread(s) | 4 thread(s) |
| --- | --- | --- |
| tl2cgen |  | 2.68M rows / always |
| lleaves |  | 1.88M rows / always |
| onnxruntime |  | 27.1M rows / 24.1k rows |
| fastleaves |  | always / always |
| nvforest |  | only below 6.4k rows / only below 6.4k rows |

**1 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 28.2 µs† (1.0×) [61.6 µs] | 482.1 µs† (1.0×) [562.5 µs] | 49.8 ms† (1.0×) | 484.1 ms (1.0×) |  |
| tl2cgen | 19.9 µs† (1.2×) [58.1 µs] | 166.5 µs† (2.5×) [319.8 µs] | 12.4 ms (3.4×) | 123.9 ms (3.2×) |  |
| lleaves | 7.2 µs† (3.3×) [21.9 µs] | 83.4 µs† (4.9×) [138.1 µs] | 8.7 ms† (4.9×) | 64.9 ms (6.0×) |  |
| onnxruntime | 10.2 µs† (2.4×) [24.9 µs] | 285.8 µs† (1.4×) [460.1 µs] | 27.4 ms (1.6×) | 282.6 ms (1.4×) |  |
| fastleaves | 15.3 µs† (1.6×) [29.8 µs] | 90.2 µs† (4.5×) [168.3 µs] | 6.3 ms (6.7×) | 63.4 ms (6.2×) |  |
| nvforest | 10.5 µs† (2.7×) [25.1 µs] | 401.2 µs† (1.2×) [570.1 µs] | 42.9 ms† (1.2×) | 372.8 ms (1.3×) |  |

**4 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 42.1 µs† (1.0×) [101.9 µs] | 172.7 µs† (1.0×) [911.5 µs] | 14.0 ms (1.0×) | 135.7 ms (1.0×) | 1.35 s (1.0×) |
| tl2cgen | 22.3 µs† (1.1×) [85.5 µs] | 62.6 µs† (2.2×) [160.2 µs] | 3.6 ms† (3.1×) | 33.3 ms (3.0×) | 424.8 ms (2.3×) |
| lleaves | 153.0 µs† (0.2×) [330.2 µs] | 507.0 µs† (0.3×) [2.4 ms] | 2.9 ms† (4.0×) | 20.1 ms† (5.0×) | 167.3 ms (5.8×) |
| onnxruntime | 10.3 µs† (2.4×) [27.4 µs] | 112.6 µs† (1.2×) [184.1 µs] | 8.3 ms (1.4×) | 86.8 ms (1.2×) | 935.8 ms (1.0×) |
| fastleaves | 15.2 µs† (1.6×) [32.0 µs] | 89.7 µs (1.5×) [125.1 µs] | 2.9 ms (3.9×) | 18.6 ms (5.4×) | 171.2 ms (5.7×) |
| nvforest | 11.9 µs† (3.5×) [41.4 µs] | 257.9 µs† (0.7×) [465.9 µs] | 21.4 ms† (0.7×) | 190.9 ms (0.7×) | 1.95 s (0.7×) |

## model:tabarena/houses/c1

1519 trees, 8 features, model sha256 b7cdcd25a5c9, real input; measured 2026-11-28, 2026-11-29

**Setup**: median over fresh processes. Cold start = import + compile + load + first predict call; warm start skips compile (model already compiled). Second call is shown for comparison with the first: a large gap means setup work happens lazily inside predict.

| engine | version | import | compile | load | first call (second) | cold start | warm start | bit-exact | max rel. error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| lightgbm | 4.7.0 | 976.8 ms | — | 28.9 ms | 693.5 µs (344.2 µs) | 1.01 s | 1.01 s | yes | 0 |
| tl2cgen | 1.0.0 | 86.8 ms | 8.51 s | 279.3 µs | 595.8 µs (155.1 µs) | 8.59 s | 97.1 ms | yes | 0 |
| lleaves | 1.4.1@5e977601ae | 203.2 ms | 75.79 s | 54.3 ms | 787.6 µs (444.2 µs) | 76.04 s | 262.9 ms | no | 4.6e-15 |
| onnxruntime | 1.32.0 | 22.7 ms | 2.09 s | 45.4 ms | 287.7 µs (74.3 µs) | 2.16 s | 122.1 ms | no | 8.2e-08 |
| fastleaves | 0.6.0 | 501.8 µs | — | 39.3 ms | 317.8 µs (186.9 µs) | 40.1 ms | 40.1 ms | yes | 0 |
| nvforest | 26.10.0 | 278.6 ms | — | 169.1 ms | 1.1 ms (68.1 µs) | 474.9 ms | 474.9 ms | no | 4.4e-15 |

**Break-even vs lightgbm**: rows to predict before the engine's longer setup has paid off, with run time per row from batch 1,000,000. Setup here excludes import (paid once per process, not per model). Cold start / warm start.

| engine | 1 thread(s) | 4 thread(s) |
| --- | --- | --- |
| tl2cgen |  | 425k rows / always |
| lleaves |  | 2.97M rows / 1.1k rows |
| onnxruntime |  | 126k rows / 3.87k rows |
| fastleaves |  | 394 rows / 394 rows |
| nvforest |  | 9.76k rows / 9.76k rows |

**1 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 207.6 µs† (1.0×) [363.6 µs] | 13.0 ms (1.0×) [17.5 ms] | 1.43 s (1.0×) | 13.57 s (1.0×) |  |
| tl2cgen | 64.9 µs† (2.7×) [138.3 µs] | 3.1 ms† (3.6×) [5.1 ms] | 274.9 ms (3.9×) | 2.88 s (3.9×) |  |
| lleaves | 38.8 µs† (4.6×) [100.9 µs] | 1.4 ms† (7.7×) [1.6 ms] | 99.9 ms (10.7×) | 808.4 ms (13.8×) |  |
| onnxruntime | 62.7 µs† (2.8×) [104.5 µs] | 3.1 ms† (3.6×) [3.7 ms] | 297.0 ms (3.6×) | 3.01 s (3.7×) |  |
| fastleaves | 177.7 µs† (1.0×) [235.3 µs] | 1.3 ms† (8.3×) [3.2 ms] | 76.7 ms (14.0×) | 730.8 ms (15.3×) |  |
| nvforest | 90.2 µs† (2.3×) [142.1 µs] | 6.1 ms† (2.1×) [7.2 ms] | 456.7 ms (3.1×) | 4.45 s (3.0×) |  |

**4 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 214.3 µs† (1.0×) [392.6 µs] | 4.0 ms† (1.0×) [6.5 ms] | 367.4 ms† (1.0×) | 3.53 s (1.0×) | 31.92 s (1.0×) |
| tl2cgen | 65.9 µs† (2.5×) [142.0 µs] | 906.7 µs† (3.3×) [1.7 ms] | 93.3 ms† (3.1×) | 807.4 ms (3.5×) | 7.65 s (3.6×) |
| lleaves | 219.0 µs† (0.7×) [435.7 µs] | 1.2 ms† (2.5×) [2.1 ms] | 28.5 ms (10.3×) | 253.3 ms (11.1×) | 2.09 s (13.2×) |
| onnxruntime | 25.5 µs† (6.4×) [46.4 µs] | 1.1 ms† (2.7×) [3.0 ms] | 104.9 ms (2.8×) | 1.09 s (2.6×) | 10.85 s (2.5×) |
| fastleaves | 174.7 µs† (0.9×) [215.7 µs] | 1.3 ms† (2.2×) [1.5 ms] | 33.0 ms (8.9×) | 220.7 ms (12.7×) | 2.06 s (13.4×) |
| nvforest | 36.5 µs† (5.9×) [77.4 µs] | 2.1 ms† (1.9×) [5.3 ms] | 181.6 ms (2.0×) | 1.79 s (2.0×) | 17.52 s (1.8×) |

## model:tabarena/houses/r147

10000 trees, 8 features, model sha256 c9afa6288274, real input; measured 2026-11-29

**Setup**: median over fresh processes. Cold start = import + compile + load + first predict call; warm start skips compile (model already compiled). Second call is shown for comparison with the first: a large gap means setup work happens lazily inside predict.

| engine | version | import | compile | load | first call (second) | cold start | warm start | bit-exact | max rel. error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| lightgbm | 4.7.0 | 1.01 s | — | 105.8 ms | 1.9 ms (1.6 ms) | 1.11 s | 1.11 s | yes | 0 |
| tl2cgen | 1.0.0 | 103.5 ms | 56.09 s | 482.0 µs | 2.0 ms (717.5 µs) | 56.20 s | 101.1 ms | yes | 0 |
| onnxruntime | 1.32.0 | 44.4 ms | 7.50 s | 249.3 ms | 1.3 ms (387.3 µs) | 7.79 s | 306.2 ms | no | 1.3e-05 |
| fastleaves | 0.6.0 | 847.1 µs | — | 258.1 ms | 1.5 ms (1.3 ms) | 261.1 ms | 261.1 ms | yes | 0 |
| nvforest | 26.10.0 | 285.5 ms | — | 973.2 ms | 955.3 µs (363.4 µs) | 1.32 s | 1.32 s | no | 1.4e-14 |

**Break-even vs lightgbm**: rows to predict before the engine's longer setup has paid off, with run time per row from batch 1,000,000. Setup here excludes import (paid once per process, not per model). Cold start / warm start.

| engine | 1 thread(s) | 4 thread(s) |
| --- | --- | --- |
| tl2cgen |  | 2.3M rows / always |
| onnxruntime |  | 75.4k rows / 1.7k rows |
| fastleaves |  | 947 rows / 947 rows |
| nvforest |  | 9.65k rows / 9.65k rows |

**1 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 1.1 ms† (1.0×) [1.3 ms] | 96.3 ms† (1.0×) [104.0 ms] | 9.06 s (1.0×) | 85.24 s (1.0×) |  |
| tl2cgen | 730.8 µs† (1.2×) [1.1 ms] | 63.0 ms (1.3×) [65.4 ms] | 5.96 s (1.3×) | 58.47 s (1.3×) |  |
| onnxruntime | 600.3 µs† (1.5×) [982.2 µs] | 22.0 ms (3.7×) [24.9 ms] | 2.05 s (3.7×) | 19.65 s (3.8×) |  |
| fastleaves | 1.3 ms† (0.7×) [2.0 ms] | 9.5 ms† (8.6×) [11.0 ms] | 404.3 ms (18.6×) | 4.06 s (18.2×) |  |
| nvforest | 713.7 µs† (1.5×) [981.9 µs] | 43.3 ms (2.2×) [46.5 ms] | 2.91 s (3.1×) | 27.12 s (3.1×) |  |

**4 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 874.7 µs† (1.0×) [1.3 ms] | 21.8 ms† (1.0×) [23.8 ms] | 2.00 s (1.0×) | 19.69 s (1.0×) | 198.42 s (1.0×) |
| tl2cgen | 685.8 µs† (1.1×) [2.9 ms] | 16.3 ms† (1.2×) [18.9 ms] | 1.47 s (1.2×) | 14.69 s (1.2×) | 146.63 s (1.2×) |
| onnxruntime | 162.0 µs† (4.8×) [381.2 µs] | 6.9 ms (2.9×) [8.9 ms] | 663.1 ms (2.6×) | 7.04 s (2.5×) | 69.68 s (2.5×) |
| fastleaves | 1.1 ms (0.7×) [1.3 ms] | 8.7 ms† (2.3×) [11.0 ms] | 177.2 ms (9.6×) | 1.18 s (14.7×) | 11.10 s (15.4×) |
| nvforest | 188.2 µs† (4.6×) [397.6 µs] | 12.8 ms (1.7×) [17.9 ms] | 1.04 s (1.9×) | 10.82 s (1.8×) | 108.70 s (1.8×) |

**Failures**

| engine | stage | threads | batch | error |
| --- | --- | --- | --- | --- |
| lleaves | setup |  |  | RuntimeError: killed by SIGKILL (exit code -9; likely out of memory) |

## model:tabarena/houses/r184

10000 trees, 8 features, model sha256 28e2a7a712d3, real input; measured 2026-11-29

**Setup**: median over fresh processes. Cold start = import + compile + load + first predict call; warm start skips compile (model already compiled). Second call is shown for comparison with the first: a large gap means setup work happens lazily inside predict.

| engine | version | import | compile | load | first call (second) | cold start | warm start | bit-exact | max rel. error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| lightgbm | 4.7.0 | 1.46 s | — | 39.5 ms | 1.2 ms (830.3 µs) | 1.50 s | 1.50 s | yes | 0 |
| nvforest | 26.10.0 | 269.9 ms | — | 205.7 ms | 3.8 ms (197.1 µs) | 474.7 ms | 474.7 ms | no | 8.1e-15 |

**Break-even vs lightgbm**: rows to predict before the engine's longer setup has paid off, with run time per row from batch 1,000,000. Setup here excludes import (paid once per process, not per model). Cold start / warm start.

| engine | 1 thread(s) | 4 thread(s) |
| --- | --- | --- |
| nvforest |  | 2.42k rows / 2.42k rows |

**1 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 410.9 µs† (1.0×) [621.8 µs] | 39.6 ms (1.0×) [41.4 ms] | 3.17 s (1.0×) | 32.29 s (1.0×) |  |
| nvforest | 144.2 µs† (2.8×) [241.5 µs] | 10.7 ms† (3.7×) [11.8 ms] | 520.7 ms (6.1×) | 6.14 s (5.3×) |  |

**4 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 484.8 µs† (1.0×) [727.1 µs] | 9.3 ms (1.0×) [10.8 ms] | 932.3 ms (1.0×) | 8.81 s (1.0×) | 86.52 s (1.0×) |
| nvforest | 54.9 µs† (8.8×) [150.3 µs] | 2.8 ms† (3.3×) [6.6 ms] | 196.2 ms (4.8×) | 1.75 s (5.0×) | 16.65 s (5.2×) |

## model:tabarena/houses/r77

947 trees, 8 features, model sha256 be3e5ba15a85, real input; measured 2026-11-28, 2026-11-29

**Setup**: median over fresh processes. Cold start = import + compile + load + first predict call; warm start skips compile (model already compiled). Second call is shown for comparison with the first: a large gap means setup work happens lazily inside predict.

| engine | version | import | compile | load | first call (second) | cold start | warm start | bit-exact | max rel. error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| lightgbm | 4.7.0 | 1.05 s | — | 40.0 ms | 786.9 µs (465.2 µs) | 1.09 s | 1.09 s | yes | 0 |
| tl2cgen | 1.0.0 | 99.2 ms | 22.16 s | 423.5 µs | 849.5 µs (223.3 µs) | 22.26 s | 94.8 ms | yes | 0 |
| lleaves | 1.4.1@5e977601ae | 217.4 ms | 333.53 s | 112.6 ms | 826.8 µs (589.3 µs) | 333.86 s | 366.4 ms | no | 4.5e-15 |
| onnxruntime | 1.32.0 | 24.8 ms | 4.62 s | 128.2 ms | 407.6 µs (99.3 µs) | 4.77 s | 187.4 ms | no | 0.00014 |
| fastleaves | 0.6.0 | 576.3 µs | — | 81.7 ms | 647.3 µs (243.3 µs) | 83.0 ms | 83.0 ms | yes | 0 |
| nvforest | 26.10.0 | 263.9 ms | — | 276.2 ms | 495.5 µs (55.1 µs) | 529.2 ms | 529.2 ms | no | 4.5e-15 |

**Break-even vs lightgbm**: rows to predict before the engine's longer setup has paid off, with run time per row from batch 1,000,000. Setup here excludes import (paid once per process, not per model). Cold start / warm start.

| engine | 1 thread(s) | 4 thread(s) |
| --- | --- | --- |
| tl2cgen |  | 1.19M rows / always |
| lleaves |  | 9.17M rows / 2.25k rows |
| onnxruntime |  | 162k rows / 4.32k rows |
| fastleaves |  | 1.04k rows / 1.04k rows |
| nvforest |  | 11.7k rows / 11.7k rows |

**1 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 268.5 µs† (1.0×) [432.1 µs] | 18.4 ms (1.0×) [20.1 ms] | 1.98 s (1.0×) | 18.54 s (1.0×) |  |
| tl2cgen | 148.7 µs† (1.6×) [310.5 µs] | 9.3 ms (1.9×) [12.2 ms] | 918.3 ms (1.8×) | 9.36 s (1.8×) |  |
| lleaves | 100.3 µs† (2.4×) [168.9 µs] | 3.3 ms (5.4×) [9.3 ms] | 248.8 ms (6.6×) | 2.42 s (7.0×) |  |
| onnxruntime | 118.9 µs† (2.0×) [180.5 µs] | 4.8 ms (3.6×) [5.6 ms] | 457.4 ms (3.6×) | 4.80 s (3.5×) |  |
| fastleaves | 239.8 µs† (1.0×) [317.5 µs] | 1.6 ms (10.9×) [2.4 ms] | 96.9 ms (17.1×) | 1.01 s (16.7×) |  |
| nvforest | 161.7 µs† (1.7×) [335.5 µs] | 10.3 ms (1.8×) [11.4 ms] | 962.3 ms (2.1×) | 10.07 s (1.8×) |  |

**4 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 299.9 µs† (1.0×) [543.8 µs] | 5.3 ms† (1.0×) [6.5 ms] | 468.8 ms (1.0×) | 4.74 s (1.0×) | 47.04 s (1.0×) |
| tl2cgen | 152.8 µs† (1.6×) [531.4 µs] | 3.2 ms† (1.4×) [6.1 ms] | 279.5 ms (1.6×) | 2.42 s (1.8×) | 24.01 s (1.8×) |
| lleaves | 339.5 µs† (0.7×) [694.4 µs] | 1.9 ms (2.4×) [3.8 ms] | 73.7 ms† (5.9×) | 644.9 ms (6.7×) | 6.29 s (6.8×) |
| onnxruntime | 31.2 µs† (7.9×) [78.0 µs] | 1.3 ms (3.4×) [3.0 ms] | 137.2 ms (3.2×) | 1.38 s (3.1×) | 13.58 s (3.1×) |
| fastleaves | 288.0 µs† (0.9×) [462.3 µs] | 1.6 ms (2.8×) [2.0 ms] | 41.9 ms (10.4×) | 291.2 ms (14.8×) | 2.78 s (15.3×) |
| nvforest | 44.8 µs† (6.7×) [144.9 µs] | 3.1 ms (1.7×) [4.2 ms] | 281.1 ms (1.7×) | 2.70 s (1.8×) | 26.96 s (1.7×) |

## model:tabarena/physiochemical_protein/c1

10000 trees, 9 features, model sha256 2181275f0b78, real input; measured 2026-11-29

**Setup**: median over fresh processes. Cold start = import + compile + load + first predict call; warm start skips compile (model already compiled). Second call is shown for comparison with the first: a large gap means setup work happens lazily inside predict.

| engine | version | import | compile | load | first call (second) | cold start | warm start | bit-exact | max rel. error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| lightgbm | 4.7.0 | 1.02 s | — | 128.2 ms | 2.1 ms (1.7 ms) | 1.14 s | 1.14 s | yes | 0 |
| nvforest | 26.10.0 | 332.1 ms | — | 1.32 s | 922.7 µs (371.7 µs) | 1.67 s | 1.67 s | no | 3.9e-13 |

**Break-even vs lightgbm**: rows to predict before the engine's longer setup has paid off, with run time per row from batch 1,000,000. Setup here excludes import (paid once per process, not per model). Cold start / warm start.

| engine | 1 thread(s) | 4 thread(s) |
| --- | --- | --- |
| nvforest |  | 7.09k rows / 7.09k rows |

**1 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 1.1 ms† (1.0×) [1.6 ms] | 97.6 ms (1.0×) [100.8 ms] | 9.53 s (1.0×) | 94.64 s (1.0×) |  |
| nvforest | 753.2 µs† (1.5×) [1.4 ms] | 26.1 ms† (3.7×) [30.3 ms] | 1.53 s (6.2×) | 16.33 s (5.8×) |  |

**4 thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; † median more than 10% above the fastest call (noisy)

| engine | batch 1 | batch 100 | batch 10,000 | batch 100,000 | batch 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightgbm | 1.0 ms† (1.0×) [2.1 ms] | 22.8 ms (1.0×) [34.9 ms] | 2.21 s (1.0×) | 21.53 s (1.0×) | 215.96 s (1.0×) |
| nvforest | 168.4 µs† (6.0×) [353.9 µs] | 6.7 ms (3.4×) [11.2 ms] | 480.4 ms (4.6×) | 4.98 s (4.3×) | 48.57 s (4.4×) |

