# Oil prices and inflation across four countries

Does a larger oil-price rise last month go with higher consumer inflation this month in the United States,
China, Japan and Canada, after adjusting for prior global activity? Monthly data, January 2000–October 2026:
322 months per country, 1,288 rows, 1,286 observed inflation values (two US months are missing because
October 2025 CPI was not published).

## Start here

- [`notebooks/final_project.ipynb`](notebooks/final_project.ipynb): the complete project. All code is in the
  notebook: data preparation, exploratory analysis, causal model (DAG), priors and prior predictive check,
  simulation check, PyMC model fits, PSIS-LOO comparison, posterior predictive check and findings.
- [`data/README.md`](data/README.md): sources and the column dictionary.
- [Submission PDF](notebooks/final_project.pdf) and [notebook slides](notebooks/final_project.slides.html).
- [Screencast transcript](screencast/transcript.md) and [printable transcript](screencast/transcript.pdf).
- [`results/`](results/): figures and tables written by the notebook.

## Model

Separately for each country, a Bayesian AR(1) regression with index-encoded calendar-month intercepts:

Y_t = alpha[month_idx_t] + beta·T_t + gamma·C_t + u_t, u_t = phi·u_(t−1) + e_t, e_t ~ Student-t(5, sigma)

T is the previous-month Brent change (/10), Y monthly CPI inflation, C global activity (IGREA) two months
earlier (/100). It is fit with and without C, and with Gaussian errors for comparison, in PyMC (NUTS) and
checked with ArviZ (R-hat < 1.01, ESS > 400). The two missing US values are unknown parameters in the model.

## Reproduce

Python 3.11. From the repository root:

```powershell
.\scripts\setup_notebook.ps1      # create .venv, install requirements, register the Jupyter kernel
.\scripts\start_jupyter.ps1       # open the notebook in JupyterLab
```

On macOS or Linux:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m ipykernel install --user --name oil-inflation --display-name "Python (Oil Inflation Project)"
.venv/bin/jupyter lab notebooks/final_project.ipynb
```

Choose the **Python (Oil Inflation Project)** kernel and run all cells (about 15 minutes; PyMC runs faster
with a C++ compiler installed). The notebook reads only the saved, hash-checked files in `data/raw/latest/`.

`scripts/download_latest.py` deliberately fetches newer data releases.

## Sources

- CPI: [OECD Data Explorer](https://data-explorer.oecd.org/), monthly national all-items unadjusted indices
  (US/China COICOP 1999; Japan/Canada COICOP 2018).
- Brent: [EIA via FRED, MCOILBRENTEU](https://fred.stlouisfed.org/series/MCOILBRENTEU).
- Global activity: [Dallas Fed via FRED, IGREA](https://fred.stlouisfed.org/series/IGREA).

URLs, retrieval times and SHA-256 hashes are in `data/raw/latest/manifest.json`. Source data keep their
providers' terms.
