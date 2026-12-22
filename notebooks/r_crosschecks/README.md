# R cross-checks

<div align="justify">

Notebooks written in R that recompute the key results of the Python notebooks with independent R packages, starting again from the
official data, and compare the two implementations number by number. They also add analyses that are standard in R.

| Notebook | Question | Data |
| :--- | :--- | :--- |
| [`lee_carter_gnm_r.ipynb`](lee_carter_gnm_r.ipynb) | Does an independent R fit (gnm) reproduce the mortality basis, and how much does the choice of the trend model matter? | Eurostat `demo_magec`, `demo_pjan` |

## Requirements

- R 4.2 or later (developed with R 4.3.3) and the packages listed in [`install_packages.R`](install_packages.R): `IRkernel`, `jsonlite`, `ggplot2`, `gnm`, `forecast`.
- For the comparison with the Python results, the Python environment of the repository (see the main README). The notebook runs the
  interpreter in the `PYTHON` environment variable, or `.venv` in the repository root, or `python3` on the `PATH`; if none has the
  package installed, the comparison cells are skipped and the R results are still shown.

## Run

```bash
Rscript notebooks/r_crosschecks/install_packages.R      # once: packages and the Jupyter kernel "R"
```

Then open the notebook in Visual Studio Code (extension *Jupyter*) or Jupyter and select the kernel **R**. Downloads are cached in
`data/raw/r/` (ignored by Git). The notebook is published with the outputs of the December 2026 run on official data.

</div>
