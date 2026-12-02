"""Repeatable Genetic Algorithm experiments on shared TSP instance subsets.

Example from the project root::

    python -m src.ga_experiments --sizes 10,20,30,40,50 \
        --runs 30 --evaluations 12000 --output results/ga_preliminary

Every city subset is the first N cities from the original CSV. The default
seeds match the Simulated Annealing experiment's seed rule, but their random
operations and starting populations are not paired across algorithms.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from src.genetic_algorithm import (
    GeneticConfig,
    GeneticResult,
    genetic_algorithm,
)
from src.tsp import (
    City,
    build_distance_matrix,
    close_route,
    export_route_csv,
    load_cities,
    tour_length,
    validate_closed_route,
)


DEFAULT_SEED_BASE = 20261202


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    """Write reproducible CSV outputs with a stable column ordering."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(
    cities: Sequence[City],
    sizes: Sequence[int],
    runs: int,
    config: GeneticConfig,
    output_dir: str | Path,
    seed_base: int = DEFAULT_SEED_BASE,
    dataset_path: str | Path | None = None,
) -> tuple[list[dict], list[dict]]:
    """Run independent seeded GA experiments and export statistics and tours.

    Returns:
        Two records collections: individual runs and per-size summary.
    """
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise ValueError("runs must be a positive integer")
    if isinstance(seed_base, bool) or not isinstance(seed_base, int):
        raise ValueError("seed_base must be an integer")
    if not sizes or len(set(sizes)) != len(sizes):
        raise ValueError("sizes must be nonempty and unique")
    if any(
        isinstance(size, bool)
        or not isinstance(size, int)
        or not 3 <= size <= len(cities)
        for size in sizes
    ):
        raise ValueError("each size must be between 3 and the dataset size")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    run_rows: list[dict] = []
    summary_rows: list[dict] = []
    checksum = None
    if dataset_path is not None:
        checksum = hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest()

    for size in sizes:
        city_subset = list(cities[:size])
        distance_matrix = build_distance_matrix(city_subset)
        outcomes: list[GeneticResult] = []
        for run_index in range(1, runs + 1):
            seed = seed_base + 1000 * size + run_index
            result = genetic_algorithm(distance_matrix, config, seed)
            validate_closed_route(
                close_route(result.best_route, size), size
            )
            if abs(
                tour_length(result.best_route, distance_matrix)
                - result.best_distance
            ) > 1e-8:
                raise RuntimeError("Fitness mismatch in recorded GA result")
            if result.evaluations != config.max_evaluations:
                raise RuntimeError("GA evaluation count did not match budget")
            outcomes.append(result)
            run_rows.append(
                {
                    "city_count": size,
                    "run_number": run_index,
                    "seed": seed,
                    "initial_best_distance": result.initial_best_distance,
                    "best_distance": result.best_distance,
                    "elapsed_seconds": result.elapsed_seconds,
                    "evaluations": result.evaluations,
                    "generations": result.generations,
                    "crossover_events": result.crossover_events,
                    "mutation_events": result.mutation_events,
                    "population_size": config.population_size,
                    "tournament_size": config.tournament_size,
                    "elite_count": config.elite_count,
                    "crossover_rate": config.crossover_rate,
                    "mutation_rate": config.mutation_rate,
                    "mutation_operator": config.mutation_operator,
                }
            )

        best = min(outcomes, key=lambda result: result.best_distance)
        lengths = [result.best_distance for result in outcomes]
        runtimes = [result.elapsed_seconds for result in outcomes]
        summary_rows.append(
            {
                "city_count": size,
                "runs": runs,
                "evaluations_per_run": config.max_evaluations,
                "best_distance": min(lengths),
                "mean_best_distance": statistics.mean(lengths),
                "std_best_distance": (
                    statistics.stdev(lengths) if runs > 1 else 0.0
                ),
                "median_best_distance": statistics.median(lengths),
                "mean_runtime_seconds": statistics.mean(runtimes),
                "std_runtime_seconds": (
                    statistics.stdev(runtimes) if runs > 1 else 0.0
                ),
                "best_seed": best.seed,
            }
        )
        export_route_csv(
            best.best_route,
            city_subset,
            destination / f"ga_best_route_{size}.csv",
        )
        _write_csv(
            destination / f"ga_best_trace_{size}.csv",
            [asdict(point) for point in best.history],
            ["evaluations", "best_distance"],
        )

    _write_csv(
        destination / "ga_runs.csv",
        run_rows,
        [
            "city_count", "run_number", "seed", "initial_best_distance",
            "best_distance", "elapsed_seconds", "evaluations",
            "generations", "crossover_events", "mutation_events",
            "population_size", "tournament_size", "elite_count",
            "crossover_rate", "mutation_rate", "mutation_operator",
        ],
    )
    _write_csv(
        destination / "ga_summary.csv",
        summary_rows,
        [
            "city_count", "runs", "evaluations_per_run", "best_distance",
            "mean_best_distance", "std_best_distance", "median_best_distance",
            "mean_runtime_seconds", "std_runtime_seconds", "best_seed",
        ],
    )
    manifest = {
        "algorithm": "Genetic Algorithm",
        "dataset": (
            str(dataset_path) if dataset_path is not None else "passed cities"
        ),
        "dataset_sha256": checksum,
        "distance_function": "Euclidean; src.tsp.tour_length",
        "subset_rule": "First N records in original CSV order",
        "seed_rule": "seed_base + 1000 * city_count + run_number (1-based)",
        "seed_base": seed_base,
        "runs_per_size": runs,
        "sizes": list(sizes),
        "configuration": asdict(config),
        "python_version": sys.version.split()[0],
        "fitness_budget_note": (
            "One evaluation = one fresh call to src.tsp.tour_length. "
            "Elites carry their stored fitness without a new evaluation."
        ),
        "comparison_caveat": (
            "Initial untuned GA experiments. Same city subsets and evaluation "
            "budget as SA, but wall-clock cost and starting populations may "
            "differ. These are not matched or paired random trajectories; "
            "do not claim final algorithm superiority before tuning."
        ),
    }
    (destination / "ga_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return run_rows, summary_rows


def main() -> None:
    """Command-line entry point for reproducible GA experiments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/cities.csv")
    parser.add_argument("--sizes", default="10,20,30,40,50")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--evaluations", type=int, default=12_000)
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--tournament", type=int, default=3)
    parser.add_argument("--elites", type=int, default=2)
    parser.add_argument("--crossover", type=float, default=0.9)
    parser.add_argument("--mutation", type=float, default=0.25)
    parser.add_argument(
        "--mutation-operator", choices=("inversion", "swap"),
        default="inversion",
    )
    parser.add_argument("--trace-interval", type=int, default=100)
    parser.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE)
    parser.add_argument("--output", default="results/ga_preliminary")
    arguments = parser.parse_args()

    config = GeneticConfig(
        max_evaluations=arguments.evaluations,
        population_size=arguments.population,
        tournament_size=arguments.tournament,
        elite_count=arguments.elites,
        crossover_rate=arguments.crossover,
        mutation_rate=arguments.mutation,
        mutation_operator=arguments.mutation_operator,
        trace_interval=arguments.trace_interval,
    )
    city_data = load_cities(arguments.data)
    sizes = [int(size.strip()) for size in arguments.sizes.split(",")]
    _, summaries = run_experiment(
        city_data, sizes, arguments.runs, config, arguments.output,
        arguments.seed_base, arguments.data,
    )
    for row in summaries:
        print(
            f"Cities {row['city_count']:2d} | "
            f"best {row['best_distance']:.4f} | "
            f"mean {row['mean_best_distance']:.4f} | "
            f"SD {row['std_best_distance']:.4f} | "
            f"mean runtime {row['mean_runtime_seconds']:.4f}s"
        )
    print(f"Exports saved to {Path(arguments.output).resolve()}")


if __name__ == "__main__":
    main()
