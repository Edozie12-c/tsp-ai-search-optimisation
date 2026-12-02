# Step 5: Final comparative evidence (held-out evaluation)

This is a **reproducible record of actual output**, not a proposal for future
runs and not results from the earlier preliminary or tuning experiments.

## Methodological contract

- Original unchanged `data/cities.csv` (50 two-dimensional points).
- Five **nested first-N** instances N = 10, 20, 30, 40, 50.
- Objective: symmetric Euclidean closed-tour length using shared `src.tsp.tour_length`.
- Algorithms: Simulated Annealing with 2-opt, Genetic Algorithm with OX,
  inversion mutation, tournament selection and elitism.
- Configurations **locked** by the Step 4 `selected_configs.json` before
  the final outcomes were generated.
- 30 independent trials for each algorithm-size pair = **300 final trials**.
- **12,000 complete-route objective evaluations per trial** = **3,600,000**
  objective evaluations across the final experiment.
- SA seed base 760000000; GA seed offset 2000000; new seeds do not
  overlap the tuning stage. Recorded in `final_runs.csv`.
- Solver execution order randomized by seeded shuffle within size/run blocks;
  74 SA-first and 76 GA-first blocks.

## Route-quality evidence (lower is better)

| Cities | SA best | SA mean ± SD | GA best | GA mean ± SD | GA–SA mean | Holm p |
|:--:|--:|--:|--:|--:|--:|--:|
| 10 | 290.3068 | 290.3068 ± 0.0000 | 290.3068 | 290.3068 ± 0.0000 | +0.0000 | 1 |
| 20 | 386.4297 | 386.4888 ± 0.0918 | 386.4297 | 386.5019 ± 0.0965 | +0.0131 | 1 |
| 30 | 451.7670 | 462.1277 ± 9.5269 | 451.7670 | 468.7537 ± 18.8865 | +6.6259 | 0.280341 |
| 40 | 489.7316 | 502.7991 ± 13.4809 | 491.6337 | 523.9244 ± 24.9761 | +21.1253 | 0.00074208 |
| 50 | 570.7056 | 596.5972 ± 17.2894 | 579.3047 | 620.8241 ± 21.2876 | +24.2269 | 5.37649e-05 |

Best = minimum among 30 run outcomes; mean and sample SD summarize run-best
lengths. Units are **coordinate units**, not kilometres.

## Statistical interpretation

**Pre-specified primary hypothesis:** Equal population-mean best route length
for the two stochastic methods after 12,000 shared objective evaluations,
considered separately at each city count. Independent two-sided Welch t-tests
allow unequal variances. Holm family-wise p-value correction is applied across
all five city sizes (α=0.05). At 10 cities, outcomes are exactly identical
constants: the t-statistic is undefined and p=1 is a no-difference convention.

- 20 cities: Δ mean = +0.013 units, Holm-adjusted p=1.000: not significant.
- 30 cities: Δ mean = +6.626 units, Holm-adjusted p=0.280: not significant.
- 40 cities: Δ mean = +21.125 units, Holm-adjusted p=0.000742: SA better in these conditions.
- 50 cities: Δ mean = +24.227 units, Holm-adjusted p=0.0000538: SA better in these conditions.

**50-city estimated mean difference:** GA − SA = **24.23**
coordinate units, individual (not simultaneous) 95% Welch CI
**[14.20, 34.26]**.
The 50-city Mann–Whitney sensitivity result was p=0.00004639
(unadjusted), with Cliff's delta -0.613; a negative Cliff's delta
indicates that an SA run tends to return shorter tours than a GA run. At
some smaller sizes, results have many ties and non-normal distributions;
tests should be interpreted alongside descriptive distributions and plots.

## Runtime and scalability

Average 50-city SA runtime was **0.223 s** per trial,
compared with GA **0.802 s** (GA/SA ratio approximately
**3.59×** on this computer). Equality of
fitness-call budgets does not equate wall-clock time. Selection, OX,
mutation and population management have overhead not shared by SA.

Across the nested city subsets, route length increases as more cities are
required in each tour, and both methods require greater runtime. Those
trends do not prove universal generalization to arbitrary TSP distributions.

## Convergence and robustness

The recorded 36,300 convergence observations permit direct comparison at
identical evaluation checkpoints (1, 100, 200, ..., 12,000). The plotted
lines depict means of 30 best-so-far paths; shaded regions ± one sample SD.
The distribution figures show increasing variability on some larger instances.
At 50 cities, SA's sample SD was 17.29 units and GA's was
21.29 units. Both methods are stochastic, so single-run results
would be insufficient evidence.

## Exactness and limitations

- 10-city Held–Karp dynamic programming verified an exact optimum of
  **290.3067737918128** units, achieved by both methods in every final trial.
- No global optimum has been established for 20, 30, 40 or 50 cities.
- Only one fixed coordinate dataset and one nested subset rule were tested.
- Each algorithm's hyperparameters were chosen after development-only tuning
  on 30/50-city instances with separate random seeds; selection bias across
  different datasets and hyperparameter search uncertainty remain possible.
- Asymptotic complexity and scalability on much larger city counts should
  not be inferred solely from five fixed-budget runtime measurements.
- Findings reflect these particular implementation choices, compute budget,
  input data, software and hardware. They are not universal SA-vs-GA claims.
- Welch's t-tests at n=30 have robustness properties, but route distributions
  (especially at smaller city counts) can be non-normal; the Mann–Whitney
  comparison is presented as a sensitivity check, not a substitute for an
  identical estimand or a uniformly valid parametric assumption.

## Primary evidence files

- `final_runs.csv`: all 300 run-level outcomes and recorded seeds.
- `final_summary.csv`: mean, SD, quartiles, best and timings for all 10 groups.
- `final_statistics.csv`: Welch, Holm, CI, Mann–Whitney, Cliff's delta.
- `final_convergence.csv`: 36,300 checkpoint observations.
- `best_route_sa_*.csv`, `best_route_ga_*.csv`: all 10 exported closed routes.
- `final_manifest.json`: locked configs, dataset SHA-256, run seed/order rules,
  exact 10-city result, environment, assumptions and caveats.
- `../../notebooks/05_final_comparative_evaluation.ipynb`: executed, illustrated
  notebook with explanatory methodology and data-driven interpretation.
- `../../figures/final_*.png`: all report-quality comparison figures.

Reproduce the statistics and saved routes without rerunning all 300 trials:
`python -m src.final_postprocess`; regenerate figures with
`python -m src.final_plots`.
