# Travelling Salesman Problem: Simulated Annealing vs Genetic Algorithm

**UWE Bristol | AI for Search and Optimisation (UFCEL1-15-M)**

This Python portfolio compares a single-solution **Simulated Annealing (SA)** algorithm with a population-based **Genetic Algorithm (GA)** for the Travelling Salesman Problem (TSP). Both methods use the same route representation, distance calculation and objective-function evaluation budget.

## Problem and approach

The supplied `data/cities.csv` contains 50 cities with two-dimensional `X` and `Y` coordinates. The objective is to minimise the **Euclidean length of a closed tour** that visits each city exactly once and returns to its starting city. Distances are in *coordinate units*, not kilometres. `City_1` is the fixed start; the experiments use the first 10, 20, 30, 40 or 50 records from the dataset.

| Algorithm | Search design | Final settings |
|---|---|---|
| **SA** | One candidate route; 2-opt neighbours and probabilistic acceptance | Initial temperature 80; final temperature 0.05 |
| **GA** | Population of valid city permutations; tournament selection, Order Crossover, inversion mutation and elitism | Population 40; tournament 5; elites 2; crossover 0.90; mutation 0.65 |

Both algorithms use **12,000 complete-route evaluations per run**. After separate hyperparameter tuning, the final evaluation used **30 new independent runs per algorithm at each of five sizes** (300 runs in total), with recorded seeds and frozen configurations. The complete experimental protocol is documented in `notebooks/04_hyperparameter_tuning.ipynb`, `notebooks/05_final_comparative_evaluation.ipynb` and `results/final/RESULTS_README.md`.

## Final results

Mean best-tour length ± sample standard deviation across 30 held-out runs (**lower is better**):

| Cities | Simulated Annealing | Genetic Algorithm | Holm-adjusted *p* |
|---:|---:|---:|---:|
| 10 | 290.31 ± 0.00 | 290.31 ± 0.00 | 1.0000 |
| 20 | 386.49 ± 0.09 | 386.50 ± 0.10 | 1.0000 |
| 30 | 462.13 ± 9.53 | 468.75 ± 18.89 | 0.2803 |
| 40 | 502.80 ± 13.48 | 523.92 ± 24.98 | 0.000742 |
| 50 | 596.60 ± 17.29 | 620.82 ± 21.29 | 0.0000538 |

The comparison uses independent, two-sided Welch tests with Holm correction across five city sizes. At 10 cities, both groups had identical constant results (*p* = 1 is a descriptive convention rather than a computed t-statistic). **SA had statistically lower mean route lengths at 40 and 50 cities** under this test setup. At 50 cities, mean runtime was approximately **0.223 s for SA** and **0.802 s for GA** on the experimental machine. Runtime is hardware-dependent; equal objective-call budgets do not imply equal CPU time.

![Mean best-tour length across TSP instance sizes, with sample-standard-deviation error bars](figures/final_quality_scalability.png)

The **10-city optimum** was independently verified using Held–Karp dynamic programming (290.3068 units). No global-optimum claim is made for 20–50 cities. See [detailed results and statistical interpretation](results/final/RESULTS_README.md).

## Installation and verification

Use **Python 3.10 or later**. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m pip install pycodestyle
python -m pycodestyle src tests
```

Open the executed notebooks with Jupyter, for example:

```bash
jupyter notebook notebooks/05_final_comparative_evaluation.ipynb
```

All five notebooks contain code, explanations and saved outputs. To recreate the final charts **from the archived results, without rerunning optimisation**:

```bash
python -m src.final_plots
```

A full rerun (`python -m src.final_evaluation`) performs all 300 trials and **replaces the saved final experiment outputs**; run it only when intentionally repeating the study. Recorded seeds, dataset checksum and frozen configurations are in `results/final/final_manifest.json` and `results/tuning/selected_configs.json`.

## Repository structure

| Path | Contents |
|---|---|
| `data/` | Original 50-city CSV data |
| `src/` | Shared TSP utilities, SA, GA, experiment runners and analysis scripts |
| `notebooks/` | Five Jupyter Notebooks covering representation, SA, GA, tuning and final comparison |
| `tests/` | Automated validation and reproducibility tests |
| `results/` | Preliminary, tuning and final run records; route exports and statistical results |
| `figures/` | Route visualisations, convergence curves and comparative plots |
| `requirements.txt` | Python dependencies |

## Scope and responsible use

Results concern **one supplied coordinate dataset with nested city subsets**; they do not establish universal superiority of either algorithm. The university-provided dataset should not be redistributed publicly unless permission or its licence permits it. Any academic submission must use appropriate citations and disclose AI assistance according to the module's guidance.

**Foundational references:** Kirkpatrick, Gelatt and Vecchi (1983), [“Optimization by simulated annealing”](https://doi.org/10.1126/science.220.4598.671); Goldberg (1989), *Genetic Algorithms in Search, Optimization, and Machine Learning*.
