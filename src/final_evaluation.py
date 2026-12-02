"""Held-out, fixed-budget comparison of SA and GA on five Euclidean TSP sizes.

No hyperparameter search occurs here: both configurations load *unaltered*
from results/tuning/selected_configs.json. The original first-N city subsets,
shared objective, fixed starting city, full-tour evaluation budget and
independent
seeds establish a reproducible comparison. Wall-clock times are environment-
specific and reported as measured (not as machine-independent properties).

Usage from project root:
    python -m src.final_evaluation
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import statistics
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import stats

from src.genetic_algorithm import GeneticConfig, genetic_algorithm
from src.simulated_annealing import AnnealingConfig, simulated_annealing
from src.tsp import (
    City,
    build_distance_matrix,
    close_route,
    export_route_csv,
    load_cities,
    tour_length,
    validate_closed_route,
)

SIZES = (10, 20, 30, 40, 50)
FINAL_SEED_BASE = 760_000_000
GA_SEED_OFFSET = 2_000_000
RUN_COUNT = 30
ALPHA = 0.05


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Save a nonempty collection of consistently keyed records."""
    if not rows:
        raise ValueError("Cannot export an empty set of records")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_configs(path: Path) -> tuple[AnnealingConfig, GeneticConfig, dict]:
    """Read frozen configs, excluding the metadata identifiers."""
    frozen = json.loads(path.read_text(encoding="utf-8"))
    sa_values = {key: value for key, value in frozen["SA"].items()
                 if key != "config_id"}
    ga_values = {key: value for key, value in frozen["GA"].items()
                 if key != "config_id"}
    sa = AnnealingConfig(**sa_values)
    ga = GeneticConfig(**ga_values)
    if sa.max_evaluations != ga.max_evaluations:
        raise ValueError("Both algorithms must use equal fitness budgets")
    if sa.trace_interval != ga.trace_interval:
        raise ValueError("Convergence trace intervals must agree")
    return sa, ga, frozen


def exact_tsp_held_karp(distances: Sequence[Sequence[float]]) -> float:
    """Return the optimal fixed-start Hamiltonian-cycle length for <=15 cities.

    Dynamic programming has O(n^2 2^n) time and O(n 2^n) space complexity,
    so it is deliberately restricted to small benchmarking cases.
    """
    n = len(distances)
    if not 2 <= n <= 15:
        raise ValueError(
            "Exact dynamic programming is limited to 2..15 cities"
        )
    # Mask encodes only cities 1..n-1; city 0 is the fixed start.
    states: dict[tuple[int, int], float] = {}
    for j in range(1, n):
        states[(1 << (j - 1), j)] = distances[0][j]
    for mask in range(1, 1 << (n - 1)):
        if mask & (mask - 1) == 0:
            continue
        for j in range(1, n):
            bit = 1 << (j - 1)
            if not mask & bit:
                continue
            before = mask ^ bit
            states[(mask, j)] = min(
                states[(before, k)] + distances[k][j]
                for k in range(1, n)
                if before & (1 << (k - 1))
            )
    full = (1 << (n - 1)) - 1
    return min(states[(full, j)] + distances[j][0] for j in range(1, n))


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm family-wise adjusted p-values in their original order."""
    values = [float(p) for p in p_values]
    if any(not math.isfinite(p) or p < 0 or p > 1 for p in values):
        raise ValueError("p-values must be finite in [0, 1]")
    adjusted = [1.0] * len(values)
    previous = 0.0
    for order, idx in enumerate(
        sorted(range(len(values)), key=values.__getitem__)
    ):
        previous = max(previous, (len(values) - order) * values[idx])
        adjusted[idx] = min(1.0, previous)
    return adjusted


def cliffs_delta(
    sa_values: Sequence[float], ga_values: Sequence[float]
) -> float:
    """P(SA > GA) minus P(SA < GA); positive means GA usually shorter."""
    n_a, n_b = len(sa_values), len(ga_values)
    if not n_a or not n_b:
        raise ValueError("Both comparison groups must be nonempty")
    greater = sum(a > b for a in sa_values for b in ga_values)
    lesser = sum(a < b for a in sa_values for b in ga_values)
    return (greater - lesser) / (n_a * n_b)


def welch_ci_difference(
    sa_values: Sequence[float],
    ga_values: Sequence[float],
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Welch 95% CI for (mean GA minus mean SA); positive favours SA."""
    a = np.asarray(sa_values, dtype=float)
    b = np.asarray(ga_values, dtype=float)
    if min(len(a), len(b)) < 2:
        raise ValueError("At least two observations per algorithm are needed")
    diff = float(b.mean() - a.mean())
    va = float(a.var(ddof=1) / len(a))
    vb = float(b.var(ddof=1) / len(b))
    error = math.sqrt(va + vb)
    if math.isclose(error, 0.0, abs_tol=1e-11):
        return diff, diff, diff
    denominator = va * va / (len(a) - 1) + vb * vb / (len(b) - 1)
    dof = ((va + vb) ** 2 / denominator) if denominator else math.inf
    margin = float(stats.t.ppf((1 + confidence) / 2, dof) * error)
    return diff, diff - margin, diff + margin


def distribution_stats(values: Sequence[float]) -> dict[str, float]:
    """Calculate robust and conventional descriptive statistics."""
    x = np.asarray(values, dtype=float)
    if x.size < 2:
        raise ValueError("Sample statistics require at least two values")
    return {
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)),
        "median": float(np.median(x)),
        "q1": float(np.percentile(x, 25)),
        "q3": float(np.percentile(x, 75)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


def analyze(run_rows: Sequence[dict]) -> tuple[list[dict], list[dict]]:
    """Produce size x algorithm summaries and independent-sample tests.

    The prespecified primary inferential outcome is best route distance under
    12,000 objective evaluations. Five per-size Welch tests receive Holm
    adjustment. Mann-Whitney and Cliff's delta are descriptive sensitivity
    checks; no significance is inferred from the secondary runtime tests.
    """
    summaries: list[dict] = []
    comparisons: list[dict] = []
    by_size: dict[int, dict[str, list[dict]]] = {
        size: {"SA": [], "GA": []} for size in SIZES
    }
    for row in run_rows:
        by_size[int(row["city_count"])][row["algorithm"]].append(row)

    for size in SIZES:
        groups = by_size[size]
        if any(len(groups[key]) < 2 for key in ("SA", "GA")):
            raise ValueError("Insufficient runs to compare algorithms")
        for algorithm in ("SA", "GA"):
            entries = groups[algorithm]
            lengths = [float(r["best_distance"]) for r in entries]
            times = [float(r["elapsed_seconds"]) for r in entries]
            distances = distribution_stats(lengths)
            runtimes = distribution_stats(times)
            summaries.append({
                "city_count": size,
                "algorithm": algorithm,
                "n_runs": len(entries),
                "best_route": distances["min"],
                "mean_route": distances["mean"],
                "std_route": distances["sd"],
                "median_route": distances["median"],
                "q1_route": distances["q1"],
                "q3_route": distances["q3"],
                "worst_route": distances["max"],
                "mean_runtime_s": runtimes["mean"],
                "std_runtime_s": runtimes["sd"],
                "median_runtime_s": runtimes["median"],
                "min_runtime_s": runtimes["min"],
                "max_runtime_s": runtimes["max"],
                "evaluations_per_run": int(entries[0]["evaluations"]),
            })

        sa_lengths = [float(r["best_distance"]) for r in groups["SA"]]
        ga_lengths = [float(r["best_distance"]) for r in groups["GA"]]
        sa_times = [float(r["elapsed_seconds"]) for r in groups["SA"]]
        ga_times = [float(r["elapsed_seconds"]) for r in groups["GA"]]
        difference, ci_low, ci_high = welch_ci_difference(
            sa_lengths, ga_lengths
        )
        # A mathematically constant, identical outcome is not a valid t-test
        # case (division by zero). Report equality with p=1 instead.
        constant_sa = max(sa_lengths) - min(sa_lengths) < 1e-10
        constant_ga = max(ga_lengths) - min(ga_lengths) < 1e-10
        identical_constant = (
            constant_sa and constant_ga
            and abs(statistics.mean(sa_lengths)
                    - statistics.mean(ga_lengths)) < 1e-10
        )
        if identical_constant:
            welch_t, welch_p, levene_p = 0.0, 1.0, 1.0
            mann_u, mann_p = len(sa_lengths) * len(ga_lengths) / 2, 1.0
        else:
            welch = stats.ttest_ind(
                sa_lengths, ga_lengths, equal_var=False
            )
            mann = stats.mannwhitneyu(
                sa_lengths, ga_lengths,
                alternative="two-sided", method="asymptotic"
            )
            levene = stats.levene(sa_lengths, ga_lengths, center="median")
            welch_t, welch_p = float(welch.statistic), float(welch.pvalue)
            mann_u, mann_p = float(mann.statistic), float(mann.pvalue)
            levene_p = float(levene.pvalue)
        # Runtime ratios are observational and environment dependent.
        sa_mean = statistics.mean(sa_lengths)
        ga_mean = statistics.mean(ga_lengths)
        comparisons.append({
            "city_count": size,
            "difference_ga_minus_sa": difference,
            "welch_ci95_low": ci_low,
            "welch_ci95_high": ci_high,
            "ga_mean_increase_over_sa_pct": 100 * (ga_mean / sa_mean - 1),
            "welch_t": welch_t,
            "welch_p": welch_p,
            "holm_p": float("nan"),
            "mann_whitney_u": mann_u,
            "mann_whitney_p": mann_p,
            "cliffs_delta": cliffs_delta(sa_lengths, ga_lengths),
            "levene_p": levene_p,
            "sa_mean_runtime_s": statistics.mean(sa_times),
            "ga_mean_runtime_s": statistics.mean(ga_times),
            "ga_over_sa_runtime_ratio": (
                statistics.mean(ga_times) / statistics.mean(sa_times)
            ),
        })
    for item, p in zip(
        comparisons, holm_adjust([r["welch_p"] for r in comparisons])
    ):
        item["holm_p"] = p
        item["significant_holm_05"] = (p < ALPHA)
    return summaries, comparisons


def run_final(
    project_root: Path,
    output_dir: Path,
    runs: int = RUN_COUNT,
    seed_base: int = FINAL_SEED_BASE,
    sizes: Sequence[int] = SIZES,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Run seeded trials with frozen configurations and valid tours."""
    if runs < 2 or not set(sizes).issubset(set(SIZES)) or not sizes:
        raise ValueError("Specify >=2 runs and sizes from 10,20,30,40,50")
    dataset = project_root / "data" / "cities.csv"
    config_path = project_root / "results" / "tuning" / "selected_configs.json"
    sa_cfg, ga_cfg, config_json = load_configs(config_path)
    cities = load_cities(dataset)
    dataset_digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    trace_rows: list[dict] = []
    best_by_case: dict[tuple[int, str], tuple[float, tuple[int, ...]]] = {}
    orders = {"SA_first": 0, "GA_first": 0}

    for size in sizes:
        subset = cities[:size]
        matrix = build_distance_matrix(subset)
        for run_number in range(1, runs + 1):
            order_seed = seed_base + 3_000_000 + size * 1000 + run_number
            order_rng = random.Random(order_seed)
            order = ["SA", "GA"]
            order_rng.shuffle(order)
            orders[f"{order[0]}_first"] += 1
            for algorithm in order:
                seed = (seed_base + size * 1000 + run_number
                        + (GA_SEED_OFFSET if algorithm == "GA" else 0))
                if algorithm == "SA":
                    result = simulated_annealing(matrix, sa_cfg, seed)
                else:
                    result = genetic_algorithm(matrix, ga_cfg, seed)
                validate_closed_route(
                    close_route(result.best_route, size), size
                )
                actual = tour_length(result.best_route, matrix)
                if not math.isclose(
                    actual, result.best_distance, abs_tol=1e-8
                ):
                    raise AssertionError("Inconsistent best objective value")
                if result.evaluations != sa_cfg.max_evaluations:
                    raise AssertionError("Unmatched evaluation budget")
                if (
                    len(result.history) < 2
                    or result.history[-1].evaluations != result.evaluations
                ):
                    raise AssertionError("Incomplete convergence history")
                if any(
                    now.best_distance > prev.best_distance + 1e-8
                    for prev, now in zip(result.history, result.history[1:])
                ):
                    raise AssertionError(
                        "Best-so-far trace unexpectedly increased"
                    )

                rows.append({
                    "city_count": size,
                    "algorithm": algorithm,
                    "run_number": run_number,
                    "seed": seed,
                    "execution_order": 1 if order[0] == algorithm else 2,
                    "best_distance": result.best_distance,
                    "elapsed_seconds": result.elapsed_seconds,
                    "evaluations": result.evaluations,
                    "initial_best_distance": (
                        result.initial_distance if algorithm == "SA"
                        else result.initial_best_distance
                    ),
                    "generations": (
                        result.generations if algorithm == "GA" else ""
                    ),
                    "acceptance_rate": (
                        result.acceptance_rate if algorithm == "SA" else ""
                    ),
                    "crossover_events": (
                        result.crossover_events if algorithm == "GA" else ""
                    ),
                    "mutation_events": (
                        result.mutation_events if algorithm == "GA" else ""
                    ),
                    "config_id": config_json[algorithm]["config_id"],
                })
                for item in result.history:
                    trace_rows.append({
                        "city_count": size,
                        "algorithm": algorithm,
                        "run_number": run_number,
                        "seed": seed,
                        "evaluations": item.evaluations,
                        "best_distance": item.best_distance,
                    })

                key = (size, algorithm)
                if (
                    key not in best_by_case
                    or result.best_distance < best_by_case[key][0]
                ):
                    best_by_case[key] = (
                        result.best_distance, tuple(result.best_route)
                    )
                print(
                    f"size={size:2} run={run_number:2} alg={algorithm:2} "
                    f"best={result.best_distance:10.4f} "
                    f"elapsed={result.elapsed_seconds:.3f}s",
                    flush=True,
                )

    run_rows = sorted(
        rows,
        key=lambda r: (
            r["city_count"], r["algorithm"], r["run_number"]
        ),
    )
    traces = sorted(trace_rows, key=lambda r: (
        r["city_count"], r["algorithm"], r["run_number"], r["evaluations"]
    ))
    write_csv(output_dir / "final_runs.csv", run_rows)
    write_csv(output_dir / "final_convergence.csv", traces)
    summary, comparisons = (
        analyze(run_rows) if tuple(sorted(sizes)) == SIZES else ([], [])
    )
    if summary:
        write_csv(output_dir / "final_summary.csv", summary)
        write_csv(output_dir / "final_statistics.csv", comparisons)
    for (size, algorithm), (distance, best_route) in best_by_case.items():
        route_file = output_dir / f"best_route_{algorithm.lower()}_{size}.csv"
        export_route_csv(best_route, cities[:size], route_file)
        assert math.isclose(
            tour_length(
                best_route, build_distance_matrix(cities[:size])
            ),
            distance, abs_tol=1e-8
        )

    exact_ten = exact_tsp_held_karp(build_distance_matrix(cities[:10]))
    settings = {
        "purpose": (
            "Held-out 30-run per-algorithm, per-size comparison"
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "data/cities.csv",
        "dataset_sha256": dataset_digest,
        "objective": "src.tsp.tour_length; symmetric Euclidean closed tour",
        "subset_method": "First N original rows; N=10,20,30,40,50",
        "fixed_start": "City_1 (city index 0)",
        "frozen_config_file": "results/tuning/selected_configs.json",
        "frozen_config_sha256": hashlib.sha256(
            config_path.read_bytes()
        ).hexdigest(),
        "configurations": config_json,
        "runs_per_algorithm_size": runs,
        "sizes": list(sizes),
        "evaluation_budget_per_run": sa_cfg.max_evaluations,
        "final_seed_base": seed_base,
        "ga_seed_offset": GA_SEED_OFFSET,
        "seed_rule": (
            "base + 1000*N + run_number + (0 SA; 2000000 GA)"
        ),
        "order_randomization": (
            "Deterministic shuffle: base + 3000000 + 1000*N + run_number"
        ),
        "execution_order_tallies": orders,
        "primary_endpoint": (
            "Best closed-tour length after 12000 objective calls"
        ),
        "primary_test": (
            "Independent two-sided Welch t-tests; Holm across five sizes"
        ),
        "sensitivity_check": (
            "Mann-Whitney U; Cliff's delta (positive means GA wins)"
        ),
        "confidence_intervals": (
            "Individual Welch 95% CI on GA minus SA mean"
        ),
        "precision": "Float64; rounded only for display",
        "exact_10_city_optimum": exact_ten,
        "exact_solver": "Held-Karp dynamic programming at 10 cities only",
        "python_version": sys.version,
        "platform": platform.platform(),
        "scipy_version": __import__("scipy").__version__,
        "numpy_version": np.__version__,
        "caveats": [
            "No exact optimum established for 20, 30, 40 or 50 cities",
            ("Evaluation counts match; compute overhead and "
             "initialisation are not equivalent"),
            ("Runtime includes different algorithm overheads "
             "and is device dependent"),
            "One coordinate dataset; nested first-N subsets",
            ("SA/GA seeds are disjoint; run indices "
             "are not paired observations"),
            ("Individual CIs are unadjusted; Holm p-values "
             "correct five prespecified tests"),
            ("Tuning/final seeds do not overlap; "
             "no final-set tuning occurs"),
        ],
    }
    (output_dir / "final_manifest.json").write_text(
        json.dumps(settings, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        f"Saved {len(run_rows)} final run rows and "
        f"{len(traces)} convergence points",
        flush=True,
    )
    return run_rows, summary, comparisons


def main() -> None:
    """CLI entrypoint for complete held-out evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=RUN_COUNT)
    parser.add_argument("--seed-base", type=int, default=FINAL_SEED_BASE)
    parser.add_argument("--sizes", type=str, default="10,20,30,40,50")
    parser.add_argument("--output", type=Path, default=Path("results/final"))
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[1]
    requested_sizes = tuple(
        sorted(int(s.strip()) for s in args.sizes.split(","))
    )
    run_final(project_root, project_root / args.output, args.runs,
              args.seed_base, requested_sizes)


if __name__ == "__main__":
    main()
