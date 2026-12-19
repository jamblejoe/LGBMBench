- **Preliminary**: a shared 4-vCPU cloud VM (15 GB RAM); most cells at batches of 10,000 rows and more are the
  median of only 3 calls.
- **Incomplete**: lleaves on `houses/r184` and all of `physiochemical_protein/c1` were not measured; lleaves on
  `houses/r147` ran out of memory while compiling (a limit of this VM, not of lleaves).
- **nvforest** ran in a separate run, with its own lightgbm reference: its speed-ups are against that run's lightgbm.
- **Amazon_employee_access and SDSS17** are slower than lightgbm on every engine: their splits test sets of
  about 30 categories, which lightgbm does with one bitset lookup and the other engines with many comparisons.
