# DSA4212_Final_Assignment
Comparing Bayesian optimisation and CMA-ES under a fixed budget of noisy evaluations: when is it better to repeat measurements or explore new points?

## Python environment

From the repository root, use `uv` to install the locked dependencies for Python 3.13.15:

```sh
uv sync --locked
uv run --locked python --version
```

For notebooks in VS Code, select the Python interpreter in the project's `.venv` as the kernel.

## Reproduce the cap comparison

The budget-180 high-Gaussian experiments use both 2D benchmarks, repeat counts 1, 2, 3 and 5, and 20 matched seeds. Each completed run has its settings and seeds in `settings.json` and its numerical history in `history.npz`. The original cap-20 BO and CMA-ES histories are under `results/budget_180/`. The full cap-100 BO searches are under `results/bo_cap_100/budget_180/`.

From the repository root, reproduce the table of final whole-domain GP recommendations on the same saved camel observations:

```sh
uv run --locked python scripts/compare_final_caps.py
```

This analysis reads 80 cap-100 histories for the six-hump camel with high Gaussian noise (single-reading SD 0.919131). It uses the saved cap-100 recommendation and refits caps 20 and 400 on each run’s final data using the same local-search starts. Each table entry is the median of the 20 noise-free regrets at one repeat count. A full search under cap 20 can visit different points and therefore gives a different cap-20 column. No full cap-400 searches are used.

To reproduce the budget-180 searches themselves, use:

```sh
uv run --locked python scripts/run_comparison.py --budget 180 --repeats 1 2 3 5
```

The runner verifies and reuses existing results. To regenerate from scratch, use a separate checkout with the two budget-180 result directories moved aside. In [the analysis notebook](notebooks/run_comparison.ipynb), select `six_hump_camel` and `gaussian_high` in Section 0 and run all cells. Section 5 compares the full cap-20 and cap-100 searches, then displays the fixed-history refit table. Numerical optimizers can give small platform-dependent differences when rerunning searches.

For the larger high-Gaussian experiment, we chose 100 as the preferred cap for both benchmarks and kept 20 as a matched comparator. The camel full-search comparison favoured 100 for both GP-based rules at every tested repeat count. On the same final data, the reduction in median whole-domain regret was smaller from 100 to 400 than from 20 to 100 at every repeat count. This supports a working cap of 100; the fixed-history analysis cannot establish how BO would search under cap 400.

The default [comparison script](scripts/run_comparison.py) configures the 720-measurement campaign. Section 6 scores its saved recommendations at both 360 and 720 as complete matched replicates become available.

## Build the report

Use a TeX installation with `latexmk`, pdfLaTeX, BibTeX, and the packages listed in `report/main.tex`. From the repository root, run:

```sh
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error report/main.tex
```

The output is `report/main.pdf`. The current source is the course's starter template.
