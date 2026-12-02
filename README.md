# Travelling Salesman Problem (TSP): Search and Evolutionary Optimisation

**UWE Bristol · AI for Search and Optimisation · UFCEL1-15-M**

**Stages implemented:**

1. Shared 50-city TSP representation, distance matrix, closed-tour validation,
   objective and route export.
2. Single-solution Simulated Annealing (SA) with a 2-opt neighbourhood and
   reproducible preliminary experiments.
3. Population-based Genetic Algorithm (GA) using tournament selection, Order
   Crossover (OX), permutation-safe mutation and elitism, with reproducible
   preliminary experiments.
4. Two-stage development-only hyperparameter tuning for both algorithms on
   30- and 50-city problems, with disjoint screening and confirmation seeds.
5. **Final held-out comparative evaluation:** 30 independent new-seed runs for
   each algorithm at 10, 20, 30, 40 and 50 cities (300 runs; 3.6 million
   objective evaluations), with frozen Step 4 settings. Reported results cover
   solution quality, runtime, convergence, robustness, exact 10-city optimum,
   independent-sample Welch tests, Holm correction, confidence intervals,
   Mann–Whitney sensitivity checks and Cliff's delta.

**Still pending for the full assessed portfolio:** the student's 1,500-word
technical report, ten-minute video, citation/AI-use declarations, and final
GitHub/Blackboard submission.

**GitHub publishing:** see [GITHUB_SUBMISSION_CHECKLIST.md](GITHUB_SUBMISSION_CHECKLIST.md)
for repository creation, data permissions, authentic Git history and assessor access.

The code, notebooks and included results are **educational implementation
artifacts**. They should be reviewed, understood and adapted by the student;
acknowledge AI assistance according to the brief.

## Install and validate

From the extracted folder using Python 3.10 or newer:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
jupyter notebook notebooks/01_tsp_representation_and_distances.ipynb
jupyter notebook notebooks/02_simulated_annealing.ipynb
jupyter notebook notebooks/03_genetic_algorithm.ipynb
jupyter notebook notebooks/04_hyperparameter_tuning.ipynb
jupyter notebook notebooks/05_final_comparative_evaluation.ipynb
```

All five notebooks have been executed and retain useful saved outputs. Run
the **53 passing automated tests** to verify the shared representation, the
two algorithms, the tuning protocol and final comparison utilities. Testing includes more than 20,000
permutation-preserving genetic-operator examples.

## Repository layout

```text
data/cities.csv                           Original CSV, unchanged bytes
src/tsp.py                                Shared objective, route utilities
src/simulated_annealing.py                Step 2 algorithm
src/sa_experiments.py                     Seeded SA experiments
src/genetic_algorithm.py                  Step 3 algorithm and operators
src/ga_experiments.py                     Seeded GA experiments
src/tuning_experiments.py                 Two-stage SA/GA parameter tuning
src/final_evaluation.py                   New-seed 300-run held-out experiment
src/final_postprocess.py                  Rebuild final analysis from archived trials
src/final_plots.py                        Final comparative figures
notebooks/01_tsp_representation_and_distances.ipynb
notebooks/02_simulated_annealing.ipynb
notebooks/03_genetic_algorithm.ipynb
notebooks/04_hyperparameter_tuning.ipynb
notebooks/05_final_comparative_evaluation.ipynb
tests/test_tsp.py
tests/test_simulated_annealing.py
tests/test_genetic_algorithm.py
tests/test_tuning_experiments.py
tests/test_final_evaluation.py
results/baseline_route.csv
results/sa_preliminary/                  150 independent SA observations
results/ga_preliminary/                  150 independent GA observations
results/tuning/                          Tuning-only records and selected configs
results/final/                           300 final records, traces, tests, best routes, manifest
figures/                                 SA, GA and tuning visualisations
requirements.txt
README.md
```

## One TSP model for both algorithms

- The dataset supplies unique `City`, `X`, `Y` coordinates for 50 cities.
- The original filename `cities 2.csv` was normalized to `data/cities.csv`;
  the bytes are **identical**. SHA-256:
  `d79d9184e7cac9cd7191fef4b3675b6685a15a1d252cc126a94a1d9df705ea66`.
- Distance between cities is Euclidean, in **coordinate units**, not
  kilometres or travel time.
- Every candidate is a Python tuple such as `(0, 3, 1, 2)` containing all
  indices exactly once. The fixed first city `0` is `City_1`.
- `src.tsp.tour_length` measures the route **plus the closing edge** back to
  city 0. `src.tsp.close_route` and exported CSV files explicitly repeat the
  start at the end; the population chromosome itself does not.
- The unoptimised 50-city original-order baseline length is **2663.9638**.
  It is **not** a known global optimum.

## Genetic Algorithm: technical design

`src.genetic_algorithm.GeneticConfig` supplies parameters. By default:

| Setting | Value | Reason for initial choice |
| --- | --- | --- |
| `max_evaluations` | 12,000 | Match preliminary SA full-route fitness budget |
| `population_size` | 100 | Initial population of diverse candidate permutations |
| `tournament_size` | 3 | Moderate fitness-based selection pressure |
| `elite_count` | 2 | Preserve best individuals in each generation |
| `crossover_rate` | 0.90 | Prioritise recombination/exploration |
| `mutation_rate` | 0.25 | Maintain diversity via route perturbations |
| `mutation_operator` | `inversion` | Reverse an inclusive segment (swap alternative) |
| `trace_interval` | 100 | Record best-so-far every 100 evaluations |

### Initialisation and selection

Each candidate has `0` fixed and the remaining `N-1` city indices randomly
shuffled. Every candidate receives a **full** `src.tsp.tour_length` evaluation.
For each offspring, a tournament of three randomly sampled individuals is
conducted; the shortest candidate is selected. With probability 0.9, a second
parent is selected and OX combines their routes. Otherwise, the first parent
is copied (and may still be mutated).

### Order Crossover (OX)

1. Exclude fixed start city 0 from both parent permutations.
2. Randomly choose two distinct positions and copy the inclusive slice from
   the first parent.
3. Starting immediately after the slice, scan the second parent cyclically;
   fill remaining child slots in that cyclic order with **unused** cities.
4. Reattach city 0. Validate with the shared Step 1 `validate_route`.

This is a *permutation-preserving* crossover: offspring keep all cities exactly
once and always start at city 0. The parents are never modified in-place.

### Mutation and replacement

With probability 0.25, invert a randomly selected contiguous segment among
positions 1..N-1. The alternative `swap` mode exchanges two non-starting
cities. Neither mutation inserts or deletes cities. The best two members of a
generation are copied unchanged into the next, and the remaining positions
are filled with newly evaluated offspring. A last partial generation is
allowed to meet the **exact fitness evaluation budget**.

The solver returns the shortest tour ever encountered, not necessarily the
shortest individual in its final population. It is a **heuristic** and does
not guarantee a globally optimal tour.

## Reproduce the genetic experiments

From the project root:

```bash
python -m src.ga_experiments \
  --sizes 10,20,30,40,50 --runs 30 --evaluations 12000 \
  --population 100 --tournament 3 --elites 2 \
  --crossover 0.90 --mutation 0.25 --mutation-operator inversion \
  --seed-base 20261202 --output results/ga_preliminary
```

CLI supports additional parameters through `--help`. Each size uses the **first
N records** from the original dataset, exactly as the existing SA experiments
used. Each stochastic run uses:

`seed = 20261202 + 1000 * city_count + run_number` (1-based run index).

Both algorithms perform exactly **12,000 calls to the same route objective per
run**, including their initial candidate evaluations. However, additional
selection/crossover/mutation costs mean CPU time per evaluation can differ.
Elapsed runtime is measured rather than assumed equal. Shared numerical seeds
do **not** mean paired or identically initialised stochastic search paths.

### Actual preliminary GA results (30 runs per size, untuned)

| Cities | Best length | Mean length | Sample SD | Mean runtime (s) |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 290.3068 | 290.3068 | 0.0000 | 0.2850 |
| 20 | 386.4297 | 391.0280 | 17.2463 | 0.4231 |
| 30 | 451.7670 | 499.8050 | 22.5277 | 0.4666 |
| 40 | 515.9667 | 642.6892 | 69.3373 | 0.6680 |
| 50 | **721.9672** | **873.8702** | **64.7534** | 0.7428 |

The **best 50-city GA seed** was **20311213**, and its route is saved as
`results/ga_preliminary/ga_best_route_50.csv` (51 rows, including the return
city). The route length was independently recomputed with the shared `tsp.py`
function. Individual observations, traces and full settings are in:

- `ga_runs.csv`: 150 run-level records, evaluation counts, operator counts,
  durations, algorithm settings and seeds.
- `ga_summary.csv`: best, mean, median, sample standard deviation and runtime
  statistics for each problem size.
- `ga_best_route_{size}.csv`: best closed tour for each size.
- `ga_best_trace_{size}.csv`: best-so-far values at recorded evaluation counts.
- `ga_manifest.json`: parameters, Python version and dataset checksum.

The GA preliminary results are weaker than SA's previous preliminary results
on some larger instances. Do **not** treat these untuned outcomes as a final
comparative experiment. We must systematically explore mutation, population
size, tournament pressure and other settings, and freeze those parameters
before running the final comparison with statistically appropriate methods.

## Existing SA experiment

```bash
python -m src.sa_experiments --sizes 10,20,30,40,50 --runs 30 \
  --evaluations 12000 --initial-temperature 80 --final-temperature 0.05 \
  --neighbourhood 2opt --seed-base 20261202 \
  --output results/sa_preliminary
```

Step 2 documentation, traces, previous plots and initial results are preserved.

## Academic evidence and limitations

- Goldberg, D.E. (1989) *Genetic Algorithms in Search, Optimization,
  and Machine Learning*. Reading, MA: Addison-Wesley.
- Oliver, I.M., Smith, D.J. and Holland, J.R.C. (1987) 'A study of
  permutation crossover operators on the traveling salesman problem', in
  *Proceedings of the Second International Conference on Genetic Algorithms*,
  pp. 224–230. Verify bibliography through your university library before use.
- Kirkpatrick, S., Gelatt, C.D. and Vecchi, M.P. (1983) 'Optimization by
  simulated annealing', *Science*, 220(4598), pp. 671–680.
  https://doi.org/10.1126/science.220.4598.671

**Academic integrity, licensing and publishing:** do not redistribute the
university-provided dataset publicly without checking its licence or written
permission. Final academic arguments and report wording must be the student's
own; verify all bibliographic details and acknowledge generative AI assistance
where required. The final assessment also requires discussion of legal,
ethical and practical limitations.

## Step 4: two-stage hyperparameter tuning

Run from the project directory:

```bash
python -m src.tuning_experiments \
  --evaluations 12000 --screen-runs 3 --confirm-runs 8 \
  --shortlist-size 3 --output results/tuning
jupyter notebook notebooks/04_hyperparameter_tuning.ipynb
```

The tuning study uses the original dataset and the same full-route fitness
function for both search methods. Each candidate always receives **12,000
actual calls** to `src.tsp.tour_length`. The first 30 and first 50 cities are
used for development. This is intentional: we need to **reserve fresh runs**
for the final assessment, and tuning on just two sizes reduces unnecessary
repeated optimization on all five. The final test will cover all five.

**Stage 1 — prespecified screening:** explore 15 SA settings (temperatures,
cooling endpoints, 2-opt vs swap) and 23 GA settings (population sizes,
tournament pressure, crossover, mutation, elitism and mutation operator).
Evaluate every setting with **3 independent runs** on each of 30 and 50 cities.

**Stage 2 — confirmation:** retain the top 3 screened settings plus the
baseline for each algorithm. Retest each with **8 fresh independent runs** on
each size. Confirmation uses an entirely separate seed range from screening.
Select the lowest equal-size-weighted average ratio of mean route distance
to the same-stage, same-algorithm baseline. The mean route distance is the
*primary* selection metric; sample standard deviation and wall-clock runtime
are reported as important additional diagnostics. This procedure is a bounded
hyperparameter search, not an exhaustive global optimum.

The outputs provide `all_tuning_runs.csv`, `tuning_summary.csv`,
`screening_rankings.csv`, `confirmation_rankings.csv`,
`tuning_manifest.json`, `selected_configs.json`, best 50-city routes and
best-run convergence traces. Every run includes a recorded seed, configuration,
fitness-evaluation count, best distance and elapsed wall-clock time. The raw
results and charts support the interpretation in Notebook 04.

**Tuning data are not a valid final unbiased head-to-head.** Confirmation
settings are selected based on these observed results, which creates selection
bias. Before writing final performance conclusions, freeze the selected
configurations, run **at least 30 genuinely new independent seeds for each
algorithm and each of 10, 20, 30, 40 and 50 cities**, then analyze uncertainty,
solution quality, speed, robustness and scalability. Use new random seeds
entirely disjoint from these tuning stages and the previous preliminary runs.

A fixed full-route evaluation budget ensures equal objective-call counts, not
equal CPU times: genetic crossover and selection incur additional overhead.
Likewise shared seed labels across SA and GA do not make their random search
trajectories equivalent or statistically paired.

### Completed tuning results (development only)

The complete experiment involved **356 independent algorithm runs** (228
screening and 128 confirmation), each with **12,000 full-tour objective calls**:
**4,272,000 measured full-route evaluations** in total. All 356 run records
are stored in `results/tuning/all_tuning_runs.csv`.

Selection after the **eight fresh confirmation seeds per configuration and
size** was:

- **Simulated Annealing:** retain the existing baseline, initial temperature
  80, final temperature 0.05, 2-opt neighbourhood. Lower-temperature SA
  settings initially screened well but did not confirm better mean performance
  across both held-in development sizes.
- **Genetic Algorithm:** population 40, tournament 5, elites 2, crossover
  probability 0.90, inversion mutation probability 0.65. GA's mean tuned
  result at **30 cities was 469.193 vs baseline 511.731** (8.31% lower),
  and at **50 cities 622.393 vs baseline 893.093** (30.31% lower).

Confirmation-time sample standard deviations at 50 cities were **23.425**
(tuned GA) and **41.638** (baseline GA). The tuned GA took approximately
**0.847 s** per 50-city confirmation run compared with **0.823 s** for the
baseline, illustrating that quality improvements need not improve runtime.
Reported times are environment-dependent and are not hardware-normalized.

**Interpretation:** the selected GA settings improved sampled solution quality
under the tuning protocol. SA parameter changes were not reliably beneficial.
No globally optimal route or independent final algorithm winner is claimed.
The next independent 30-run-per-size evaluation must be carried out with new
seeds and the frozen configurations in `selected_configs.json`.


## Step 5: Frozen-parameter, held-out algorithm comparison

**The final evidence is in `results/final/`, not the preliminary or tuning
folders.** Main readable summary:
`results/final/RESULTS_README.md`. The executed notebook is
`notebooks/05_final_comparative_evaluation.ipynb`.

| Cities | Mean SA best length ± SD | Mean GA best length ± SD | Holm-adjusted quality p |
|---|---:|---:|---:|
| 10 | 290.31 ± 0.00 | 290.31 ± 0.00 | 1.0000 (identical constants) |
| 20 | 386.49 ± 0.09 | 386.50 ± 0.10 | 1.0000 |
| 30 | 462.13 ± 9.53 | 468.75 ± 18.89 | 0.2803 |
| 40 | 502.80 ± 13.48 | 523.92 ± 24.98 | 0.000742 |
| 50 | 596.60 ± 17.29 | 620.82 ± 21.29 | 0.0000538 |

At 40 and 50 cities SA has a statistically supported lower mean route length
under this exact experimental design. The best 50-city SA and GA routes are
570.7056 and 579.3047 units, respectively. **Neither is known to be globally
optimal.** The exact 10-city optimal route length is 290.3067738 units.

### Reproducibility and regeneration

From the project root using the frozen JSON config file:

```bash
# Optional full rerun of the final experiment (~300 sequential runs):
python -m src.final_evaluation

# Faster reanalysis from an existing final_runs.csv and final_convergence.csv:
python -m src.final_postprocess

# Rebuild charts from the resulting CSV files:
python -m src.final_plots

# Reopen the already executed analysis notebook:
jupyter notebook notebooks/05_final_comparative_evaluation.ipynb
```

- Every final experiment uses exactly 12,000 complete-route `tour_length`
  evaluations per solver invocation, measured on nested first-N city subsets.
- The final random seeds begin at 760,000,000 and are disjoint from the
  development/tuning seeds. A distinct offset is used for GA.
- Solver execution order is randomized across run blocks to reduce runtime
  ordering bias; the manifest reports 74 SA-first and 76 GA-first blocks.
- Results include 36,300 best-so-far trace points and all 10 best closed tours.
- Mean route comparisons use 30 independent stochastic runs per solver and
  problem size. Welch two-sided p-values receive Holm's five-test correction.
  At 10 cities both groups are constant and identical; the recorded p=1 is a
  descriptive no-difference convention, not a meaningful t-statistic.
- Exact optimality is established only for 10 cities (Held–Karp dynamic
  programming). No optimum claims are made for 20–50 cities.
- Welch's 95% confidence intervals are **not simultaneously adjusted**.
  Mann–Whitney U serves as a separate, unadjusted sensitivity check.
- Different algorithmic overhead makes wall-clock times unequal despite
  matching complete-route evaluation counts. Timings are device-dependent.
- One coordinate dataset with nested subsets does not establish general
  performance on other geographic datasets, city selections or hardware.
