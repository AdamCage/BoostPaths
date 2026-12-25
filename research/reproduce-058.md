# Reproducing study 058

[Research draft](../output/pdf/BoostPaths-058.pdf) · [LaTeX source](BoostPaths-058.tex) · [Protocol](protocols/058.md) · [Configuration](../experiments/058.json) · [Release](https://github.com/AdamCage/BoostPaths/releases/tag/v0.39.0)

The estimand is the expected log loss of **one randomly selected stump**, conditional on a constructed training sample. Study 058 generates all feature profiles, labels and noise locally. There are no downloads of observations, credential requirements or private data. A full checkout of the tagged source includes the previous experiments. The smaller attached study archive contains the numerical materials needed here.

## A minimal example

With Python and NumPy, run `python research/example_058.py`. The script has no file dependencies. It constructs two near copies and a competitor on 512 rows. The exact chance of a family win is 0.5398931. With 100,000 new noise draws we obtained 0.5410500. Counting both copies as independent gives 0.6666667. For two alternative test laws, sharing noise instead of randomizing independently changes the loss by −0.000033113 and +0.000032078. The third law gives zero change. These additional draws use a different seed and do not enter the paper tables.

## Full calculation

Use the repository root as the working directory. We checked these commands on Windows with PowerShell, uv, CPython 3.13.1 and a single BLAS thread per worker. The lockfile uses the stock LightGBM distribution. No custom build is required for 058. Package installation may require network access.

```powershell
uv sync --project env/regularization --frozen --python 3.13
$py = 'env/regularization/.venv/Scripts/python.exe'
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMBA_NUM_THREADS = '1'
& $py -m boostpaths.clone_analysis verify
& $py -m pytest -q tests/test_root_replica.py tests/test_clone_probability.py tests/test_clone_analysis.py
& $py -m boostpaths.clone_study refit --jobs 6
& $py research/crosscheck_058.py
```

On POSIX systems use `env/regularization/.venv/bin/python` and set the same environment variables with `export`. Paths in the input manifest are relative to the project root. For a minimal independent check of the raw counts and tables, `research/crosscheck_058.py` requires only NumPy 2 and SciPy. It imports no project modules.

* `verify` reconstructs the two tables, checks the study thresholds and compares archived SHA-256 digests. Its exact byte checks are meant for the pinned environment. Other floating-point stacks may differ in the last digits.
* The 32 tests cover root semantics, duplicates, probability boundaries, special cases, numerical integration, risk signs and intentionally corrupted blocks.
* `refit` generates all 2,359,296 paired choices and compares the decompressed CSV byte for byte. It checks all choices against direct projections and 9,216 individual winners against the binned search kernel first used in study 056.
* The independent script reconstructs the profiles by bit parity, checks six integer counts per block, uses uniform integration grids with nominal spacings 0.025 and 0.0125, and checks risks. It does not replace the quadratic probability by the linear one for large shifts. Its largest discrepancy in probability was below 2.12 × 10⁻¹⁴. These are implementation checks within the project. No independent laboratory has replicated the study.

For a separate run use `& $py -m boostpaths.clone_study run --out outputs/new058 --jobs 6` with a fresh destination. To regenerate all published artifacts in a disposable copy, start without `results/058/blocks.csv.gz`, run `boostpaths.clone_study run` at the default destination, then `boostpaths.clone_analysis export`, `research/figure_058.py` and `boostpaths.clone_analysis seal`. Use `& $py -m` for module names and `& $py` for scripts. Sealing creates a new manifest. Keep the original for comparison. Regenerating a manifest alone is no evidence of replication.

## Reading the evidence

| File | Records | Main fields |
|---|---:|---|
| [blocks.csv.gz](../results/058/blocks.csv.gz) | 4,608 | A block has 512 draws. `shared` and `quadratic` count family wins. `both` counts joint family wins, `different` counts changes of split index, and `*_first` counts first-column wins. Loss fields are block means. |
| [selection.csv](../results/058/selection.csv) | 72 | Each row is an n, r, m and strength combination. Pairwise disagreement is r/(2n). `shared` is the linear score. `family_disagreement` counts a switch between A and B as a proportion. `paired_se` uses paired indicator differences. |
| [risk.csv](../results/058/risk.csv) | 432 | For each rule and test law, `excess` is theoretical risk minus the analytic independent reference. `observed_excess` uses the observed winner counts. `block_se` measures Monte Carlo error from the 64 block means. |
| [manifest.json](../results/058/manifest.json) | 1 | Threshold diagnostics and content digests for the numerical calculation. The archive has a separate checksum. |

Keep `null` as a string when reading target labels. The nine n,r combinations use separate streams. Within each one the same 32,768 draws are used for both signal strengths and all four family sizes. The 72 cells are dependent. A zero empirical standard error at high signal means the paired choice did not change in these draws.

## Earlier evidence and the paper

Use the **full source archive** for the earlier experiments. After the same environment setup, the following commands validate the previously published tables and audit records without retraining the full ensembles.

```powershell
& $py -m boostpaths.budget_analysis verify
& $py -m boostpaths.mechanism_verify
& $py -m boostpaths.risk_verify
& $py -m boostpaths.adaptive_analysis verify
```

The reports for [054](054.md), [055](055.md), [056](056.md) and [057](057.md) give the distinct native and data requirements for new fits. The original clean checkout test used commit [637114e](https://github.com/AdamCage/BoostPaths/commit/637114e). All five record validations passed. A separate refit matched the 4,096 archived stump paths in 055 and all 4,608 blocks in 058. The clean suite passed 901 tests and skipped 70 requiring special builds, data caches or an adjacent project. In the full workspace, 970 passed using the instrumented build. The one stock-only check passed in the stock environment. The numerical files are unchanged after adding the independent check and formatting the code. No claim is made that the entire historical repository can be trained from the public data alone.

Build the draft with `tectonic --outdir output/pdf research/BoostPaths-058.tex` from the repository root with `output/pdf` present. Tectonic 0.17 was used. The first compilation may download TeX packages. The PDF has no dependency on the private data of past studies.

The software citation describes the research release. The manuscript is a draft with no journal submission or assigned DOI. Project-wide reuse terms have not been set. Upstream packages retain their own licenses. The archive contains no individual credit records or third-party library binaries.
