# Repeating measurements or exploring new locations

When is another reading worth giving up a new candidate location? This [report](report/main.pdf) compares Bayesian optimisation (BO) and CMA-ES under a fixed measurement budget.

## Setup

From the repository root, use uv to create the Python 3.13.15 environment. Dependencies are specified in [pyproject.toml](pyproject.toml) and pinned in [uv.lock](uv.lock).

```sh
uv sync --locked
uv run --locked python --version
```

In VS Code, select the project's `.venv` Python interpreter as the notebook kernel.

| Directory | What it contains |
| --- | --- |
| [src/](src/) | Benchmark functions, noisy measurements, both optimisers and the run file format |
| [scripts/](scripts/) | Experiment runner and GP sensitivity checks |
| [results/](results/) | Saved settings and numerical histories for individual runs |
| [notebooks/](notebooks/) | Exploratory checks, full analysis and final report plots |
| [report/](report/) | LaTeX source, bibliography, figure PDFs and compiled report |

## Data

All data are simulated. The [benchmark functions](src/benchmarks.py) give the true losses on the shifted sphere and six-hump camel. At each candidate, the [measurement code](src/measurements.py) generates the individual readings and returns their mean to the optimiser. Each benchmark has a noise-free control and low and high noise under Gaussian and variance-matched Student’s t errors (5 degrees of freedom).

Each run saves its configuration, starting conditions and seeds in `settings.json`. Its `history.npz` records the sampled points, raw readings, candidate means and three recommendations at each completed update. For example, [this CMA-ES run](results/budget_720/six_hump_camel/gaussian_high/cma_es_r12/seed_001/) used 12 readings per candidate. Main BO runs use the same layout under `results/bo_cap_100/`. BO runs directly under `results/budget_*/` use cap 20.

## Experiment

The [runner](scripts/run_comparison.py) generates both benchmarks with 20 seeds per setting. Within each method and noise condition, allocations share the six initial locations and their first readings. To regenerate the main experiment at BO cap 100 and all five noise conditions, run:

```sh
uv run --locked python scripts/run_comparison.py --all-noise --budget 720 --repeats 1 2 3 4 5 6 8 10 12
```

The main analysis uses the 360-measurement checkpoint. The budget extension follows the same searches to 720. The comparison at 360 omits eight readings per candidate because that checkpoint falls halfway through a CMA-ES generation.

The first command below reproduces the high-Gaussian pilot used for Table 1. The second supplies the additional cap-20 searches used in the final notebook. The runner checks existing runs for matching settings and generates missing runs.

```sh
uv run --locked python scripts/run_comparison.py --budget 180 --repeats 1 2 3 5
uv run --locked python scripts/run_comparison.py --budget 720
```

## How to reproduce results

With the saved runs, **run all cells in [final_plots.ipynb](notebooks/final_plots.ipynb) in order**. The notebook displays the Methods tables, then follows report Sections 3.1–3.5. The statistics sit beside their figures, including the paired comparisons and the bootstrap interval in Figure 6. Section 5 regenerates Table 1 by comparing three final GP fits on the same pilot observations. With `export_figures = True`, it writes all eight PDFs to [report/figures/](report/figures/).

For the analyses behind the report, [rough_run_comparison.ipynb](notebooks/rough_run_comparison.ipynb) checks the saved runs, noise tails, GP bounds and CMA-ES rankings. [full_analysis.ipynb](notebooks/full_analysis.ipynb) develops the allocation, recommendation-rule and search-history comparisons. Both can be read independently of the report plotting notebook.

To build the [report PDF](report/main.pdf) from the [LaTeX source](report/main.tex), [bibliography](report/references.bib) and figure PDFs, run this from the repository root with pdfLaTeX, BibTeX and `latexmk` installed:

```sh
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error report/main.tex
```
