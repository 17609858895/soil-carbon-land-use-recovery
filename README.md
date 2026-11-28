# Soil carbon recovery after land-use conversion

This repository contains the core analysis code for the GSOCS-LULCC synthesis. It fits the tempo–magnitude network, compares predictions across validation designs, estimates transition half-times and cultivation repayment scenarios, and evaluates updates using local observations.

## Data and layout

Download `GSOCS-LULCC-V2.2.csv` from [the original authors’ release](https://doi.org/10.5281/zenodo.20774640). Place the CSV in a working directory, clone this repository as its `scripts` subdirectory, and create an empty `results` directory beside `scripts`. Use a Python environment with the dependencies listed in `requirements.txt`. All commands below are run from `scripts`. The archive specifies the source data licence and attribution. [Dataset article](https://doi.org/10.1038/s41597-026-07749-4)

## Analysis sequence

The following commands use a POSIX shell. The same Python entry points run individually in PowerShell. Full repeated fits and study bootstraps are computationally intensive. Bootstrap chunks must start at the listed indices to reproduce the random streams used in the analysis.

```sh
python -m pip install -r requirements.txt
python 01_leakage_reproduction.py
for scheme in random block group; do python 02_benchmark20.py --scheme "$scheme" --jobs 2; done
python 06_survival_interval.py
python 10_best_models.py
for seed in 0 1 2 3 4; do python 12_repeated_cv.py --seed "$seed"; done
for start in 0 25 50 75; do python 13_boot_tm.py --mode exp --start "$start" --n 25; done
for start in 0 20; do python 13_boot_tm.py --mode weib --start "$start" --n 20; done
python 14_aggregate.py
python 15_budget_anchor.py
python 15b_budget_repeats.py
python 17_survival_extra.py
python anchor_order_sensitivity.py
```

`common.py` defines input preparation, study groups and predictors. `kin.py` implements the exponential and Weibull models. Repeated comparisons use three network members per fold. The single-split anchoring and milestone analyses use the Weibull model and its equal-weight CatBoost blend. Milestone probabilities in step 17 use reciprocal thresholds (stock ratios of 1.20 and 1/1.20). The auxiliary loss classifiers in step 6 use a stock ratio of 0.80. Loss scores from these two thresholds require separate interpretation. The order sensitivity reuses the existing shrinkage factors and predictions on a common set of targets strictly beyond the last possible anchor. It writes `25_anchor_order_sensitivity.csv` into `results`.

