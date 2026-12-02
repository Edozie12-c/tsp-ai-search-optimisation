"""Repeatable Simulated Annealing experiments and plain-CSV result exports.

Run from the project root, for example::

    python -m src.sa_experiments --sizes 50 --runs 30 --evaluations 12000

The input dataset is never modified. Each problem size reuses the first N
cities, and all seeds, budgets, settings and resulting routes are recorded.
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

from src.simulated_annealing import (
    AnnealingConfig,
    AnnealingResult,
    simulated_annealing,
)
from src.tsp import (
    City,
    build_distance_matrix,
    export_route_csv,
    load_cities,
    tour_length,
    validate_closed_route,
    close_route,
)


DEFAULT_SEED_BASE = 20261202


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    """Save dictionary records with fixed, documented column ordering."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(
    cities: Sequence[City],
    sizes: Sequence[int],
    runs: int,
    config: AnnealingConfig,
    output_dir: str | Path,
    seed_base: int = DEFAULT_SEED_BASE,
    dataset_path: str | Path | None = None,
) -> tuple[list[dict], list[dict]]:
    """Execute independent SA trials for each requested nested city subset.

    Each run gets seed = seed_base + 1000 * size + run_index (1-based).
    Reports include all run-level outcomes and a per-size summary. The
    chosen best closed route and its best-so-far trace are also exported.

    Returns:
        (run_rows, summary_rows), suitable for further statistical analysis.
    """
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise ValueError("runs must be a positive integer")
    if isinstance(seed_base, bool) or not isinstance(seed_base, int):
        raise ValueError("seed_base must be an integer")
    if not sizes or len(set(sizes)) != len(sizes):
        raise ValueError("sizes must be nonempty and contain no duplicates")
    if any(
        isinstance(size, bool)
        or not isinstance(size, int)
        or not 3 <= size <= len(cities)
        for size in sizes
    ):
        raise ValueError("each city size must be between 3 and dataset size")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    run_rows: list[dict] = []
    summary_rows: list[dict] = []
    input_sha256 = None
    if dataset_path is not None:
        dataset_bytes = Path(dataset_path).read_bytes()
        input_sha256 = hashlib.sha256(dataset_bytes).hexdigest()

    for size in sizes:
        subset = list(cities[:size])
        matrix = build_distance_matrix(subset)
        outcomes: list[AnnealingResult] = []
        for run_index in range(1, runs + 1):
            seed = seed_base + 1000 * size + run_index
            outcome = simulated_annealing(matrix, config, seed)
            # Check the original fitness function and closed TSP validity.
            validate_closed_route(close_route(outcome.best_route, size), size)
            recalculated = tour_length(outcome.best_route, matrix)
            if abs(outcome.best_distance - recalculated) > 1e-8:
                raise RuntimeError("SA reported an inconsistent best distance")
            outcomes.append(outcome)
            run_rows.append(
                {
                    "city_count": size,
                    "run_number": run_index,
                    "seed": seed,
                    "initial_distance": outcome.initial_distance,
                    "best_distance": outcome.best_distance,
                    "final_distance": outcome.final_distance,
                    "elapsed_seconds": outcome.elapsed_seconds,
                    "evaluations": outcome.evaluations,
                    "accepted_moves": outcome.proposals_accepted,
                    "accepted_uphill_moves": outcome.uphill_moves_accepted,
                    "acceptance_rate": outcome.acceptance_rate,
                    "neighbourhood": config.neighbourhood,
                    "initial_temperature": config.initial_temperature,
                    "final_temperature": config.final_temperature,
                }
            )

        best_outcome = min(outcomes, key=lambda run: run.best_distance)
        lengths = [outcome.best_distance for outcome in outcomes]
        seconds = [outcome.elapsed_seconds for outcome in outcomes]
        summary_rows.append(
            {
                "city_count": size,
                "runs": runs,
                "evaluations_per_run": config.max_evaluations,
                "best_distance": min(lengths),
                "mean_best_distance": statistics.mean(lengths),
                "std_best_distance": statistics.stdev(lengths)
                if runs > 1 else 0.0,
                "median_best_distance": statistics.median(lengths),
                "mean_runtime_seconds": statistics.mean(seconds),
                "std_runtime_seconds": statistics.stdev(seconds)
                if runs > 1 else 0.0,
                "mean_acceptance_rate": statistics.mean(
                    outcome.acceptance_rate for outcome in outcomes
                ),
                "best_seed": best_outcome.seed,
            }
        )
        export_route_csv(
            best_outcome.best_route,
            subset,
            destination / f"sa_best_route_{size}.csv",
        )
        _write_csv(
            destination / f"sa_best_trace_{size}.csv",
            [asdict(point) for point in best_outcome.history],
            [
                "evaluations", "temperature", "current_distance",
                "best_distance",
            ],
        )

    _write_csv(
        destination / "sa_runs.csv",
        run_rows,
        [
            "city_count", "run_number", "seed", "initial_distance",
            "best_distance", "final_distance", "elapsed_seconds",
            "evaluations", "accepted_moves", "accepted_uphill_moves",
            "acceptance_rate", "neighbourhood", "initial_temperature",
            "final_temperature",
        ],
    )
    _write_csv(
        destination / "sa_summary.csv",
        summary_rows,
        [
            "city_count", "runs", "evaluations_per_run", "best_distance",
            "mean_best_distance", "std_best_distance", "median_best_distance",
            "mean_runtime_seconds", "std_runtime_seconds",
            "mean_acceptance_rate", "best_seed",
        ],
    )
    manifest = {
        "algorithm": "Simulated Annealing",
        "dataset": (
            str(dataset_path) if dataset_path is not None else "passed cities"
        ),
        "dataset_sha256": input_sha256,
        "subset_rule": "First N city records in original CSV order",
        "seed_rule": "seed_base + 1000 * city_count + run_number (1-based)",
        "seed_base": seed_base,
        "runs_per_size": runs,
        "sizes": list(sizes),
        "configuration": asdict(config),
        "cooling_factor": config.cooling_factor,
        "python_version": sys.version.split()[0],
        "note": (
            "This is an initial SA run, not a tuned SA-vs-GA "
            "final comparison. "
            "Euclidean distances are in coordinate units."
        ),
    }
    (destination / "sa_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return run_rows, summary_rows


def main() -> None:
    """Expose a reproducible terminal command for repeated SA trials."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/cities.csv")
    parser.add_argument("--sizes", default="50", help="e.g. 10,20,30,40,50")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--evaluations", type=int, default=12_000)
    parser.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE)
    parser.add_argument("--initial-temperature", type=float, default=80.0)
    parser.add_argument("--final-temperature", type=float, default=0.05)
    parser.add_argument(
        "--neighbourhood", choices=("2opt", "swap"), default="2opt"
    )
    parser.add_argument("--trace-interval", type=int, default=100)
    parser.add_argument("--output", default="results/sa_pilot")
    arguments = parser.parse_args()

    config = AnnealingConfig(
        max_evaluations=arguments.evaluations,
        initial_temperature=arguments.initial_temperature,
        final_temperature=arguments.final_temperature,
        neighbourhood=arguments.neighbourhood,
        trace_interval=arguments.trace_interval,
    )
    cities = load_cities(arguments.data)
    sizes = [int(size.strip()) for size in arguments.sizes.split(",")]
    _, summaries = run_experiment(
        cities, sizes, arguments.runs, config, arguments.output,
        arguments.seed_base, arguments.data,
    )
    for summary in summaries:
        print(
            f"Cities: {summary['city_count']:2d} | "
            f"Best: {summary['best_distance']:.4f} | "
            f"Mean: {summary['mean_best_distance']:.4f} | "
            f"SD: {summary['std_best_distance']:.4f} | "
            f"Mean runtime: {summary['mean_runtime_seconds']:.4f}s"
        )
    output_path = Path(arguments.output).resolve()
    print(f"Run-level CSVs and route files saved to: {output_path}")


if __name__ == "__main__":
    main()
