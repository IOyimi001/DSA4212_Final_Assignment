# DSA4212_Final_Assignment
Comparing Bayesian optimisation and CMA-ES under a fixed budget of noisy evaluations: when is it better to repeat measurements or explore new points?

## Python environment

From the repository root, use `uv` to install the locked dependencies for Python 3.13.15:

```sh
uv sync --locked
uv run --locked python --version
```

For notebooks in VS Code, select the Python interpreter in the project's `.venv` as the kernel.

## Build the report

Use a TeX installation with `latexmk`, pdfLaTeX, BibTeX, and the packages listed in `report/main.tex`. From the repository root, run:

```sh
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error report/main.tex
```

The output is `report/main.pdf`. The current source is the course's starter template.
