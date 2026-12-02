"""Two-stage, reproducible hyperparameter tuning for TSP SA and GA.

The original full-tour fitness (src.tsp.tour_length), first-N city subsets,
12,000-evaluation budget and fixed-start permutation are retained unchanged.

Stage 1 screens a documented, intentionally bounded set of parameters over
30- and 50-city subsets with common numeric seeds within each size.
Stage 2 confirms top screening candidates plus the original baseline using a
*disjoint* seed set. All stage-2 runs are still development/tuning data;
independent final experiments must use completely new random seeds.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from src.genetic_algorithm import GeneticConfig, genetic_algorithm
from src.simulated_annealing import AnnealingConfig, simulated_annealing
from src.tsp import (
    build_distance_matrix,
    close_route,
    export_route_csv,
    load_cities,
    tour_length,
    validate_closed_route,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "cities.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "tuning"
SIZES = (30, 50)
SEED_BASE_SCREEN = 320260001
SEED_BASE_CONFIRM = 920260001


def candidate_configs(budget: int) -> dict[str, dict[str, Any]]:
    """Return labelled, prespecified candidates (including each baseline).

    Dictionary key is an algorithm. Values map a stable experiment ID to the
    corresponding validated dataclass config; the set is finite and audited.
    """
    sa = AnnealingConfig(max_evaluations=budget)
    ga = GeneticConfig(max_evaluations=budget)
    sa_changes = {
        "SA_baseline": {},
        "SA_T10": {"initial_temperature": 10.0},
        "SA_T30": {"initial_temperature": 30.0},
        "SA_T160": {"initial_temperature": 160.0},
        "SA_end_0p005": {"final_temperature": 0.005},
        "SA_end_0p5": {"final_temperature": 0.5},
        "SA_T10_end_0p005": {
            "initial_temperature": 10.0, "final_temperature": 0.005,
        },
        "SA_T30_end_0p005": {
            "initial_temperature": 30.0, "final_temperature": 0.005,
        },
        "SA_T30_end_0p5": {
            "initial_temperature": 30.0, "final_temperature": 0.5,
        },
        "SA_T160_end_0p5": {
            "initial_temperature": 160.0, "final_temperature": 0.5,
        },
        "SA_swap_baseline": {"neighbourhood": "swap"},
        "SA_swap_T30": {"neighbourhood": "swap", "initial_temperature": 30.0},
        "SA_T5_end_0p002": {
            "initial_temperature": 5.0, "final_temperature": 0.002,
        },
        "SA_T50_end_0p001": {
            "initial_temperature": 50.0, "final_temperature": 0.001,
        },
        "SA_T15_end_0p005": {
            "initial_temperature": 15.0, "final_temperature": 0.005,
        },
    }
    ga_changes = {
        "GA_baseline": {},
        "GA_pop40": {"population_size": 40},
        "GA_pop60": {"population_size": 60},
        "GA_pop160": {"population_size": 160},
        "GA_tourn2": {"tournament_size": 2},
        "GA_tourn5": {"tournament_size": 5},
        "GA_mut0p10": {"mutation_rate": 0.10},
        "GA_mut0p50": {"mutation_rate": 0.50},
        "GA_mut0p75": {"mutation_rate": 0.75},
        "GA_mut0p90": {"mutation_rate": 0.90},
        "GA_cross0p70": {"crossover_rate": 0.70},
        "GA_cross1p0": {"crossover_rate": 1.0},
        "GA_elite0": {"elite_count": 0},
        "GA_elite5": {"elite_count": 5},
        "GA_swap": {"mutation_operator": "swap"},
        "GA_pop40_mut0p50": {"population_size": 40, "mutation_rate": 0.50},
        "GA_pop40_mut0p85": {"population_size": 40, "mutation_rate": 0.85},
        "GA_pop60_mut0p60": {"population_size": 60, "mutation_rate": 0.60},
        "GA_pop60_tourn5_mut0p75": {
            "population_size": 60, "tournament_size": 5, "mutation_rate": 0.75,
        },
        "GA_pop80_elite1_mut0p60": {
            "population_size": 80, "elite_count": 1, "mutation_rate": 0.60,
        },
        "GA_pop40_mut0p85_swap": {
            "population_size": 40, "mutation_rate": 0.85,
            "mutation_operator": "swap",
        },
        "GA_pop40_tourn5_mut0p65": {
            "population_size": 40, "tournament_size": 5,
            "mutation_rate": 0.65,
        },
        "GA_pop60_mut0p9_cross1p0": {
            "population_size": 60, "mutation_rate": 0.90,
            "crossover_rate": 1.0,
        },
    }
    return {
        "SA": {
            label: replace(sa, **changes)
            for label, changes in sa_changes.items()
        },
        "GA": {
            label: replace(ga, **changes)
            for label, changes in ga_changes.items()
        },
    }


def recorded_seeds(base: int, size: int, runs: int) -> tuple[int, ...]:
    """Return distinct, explicit independent-run seed labels for a size."""
    if runs <= 0 or size <= 0:
        raise ValueError("size and runs must be positive")
    return tuple(base + 1000 * size + index for index in range(1, runs + 1))


def _csv_write(path: Path, records: list[dict[str, Any]]) -> None:
    """Write bounded experiment outputs with deterministic column ordering."""
    if not records:
        raise ValueError("No rows to export")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _summaries(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarise independent runs and normalize within algorithm and size."""
    by_key: dict[tuple[str, str, int, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["stage"], row["algorithm"], row["city_count"], row["config_id"]
        )
        by_key.setdefault(key, []).append(row)
    summaries = []
    for (stage, algorithm, city_count, name), group in sorted(by_key.items()):
        dists = [float(row["best_distance"]) for row in group]
        times = [float(row["elapsed_seconds"]) for row in group]
        summaries.append({
            "stage": stage,
            "algorithm": algorithm,
            "city_count": city_count,
            "config_id": name,
            "runs": len(group),
            "mean_best_distance": statistics.mean(dists),
            "stdev_best_distance": (
                statistics.stdev(dists) if len(dists) > 1 else 0.0
            ),
            "median_best_distance": statistics.median(dists),
            "min_best_distance": min(dists),
            "mean_seconds": statistics.mean(times),
        })
    return summaries


def _ranks(
    summaries: list[dict[str, Any]], stage: str
) -> list[dict[str, Any]]:
    """Equal-size-weighted normalized quality score; lower is better.

    Normalize by the *same-stage* baseline mean for each problem size. This
    avoids letting 50-city route lengths dominate 30-city tuning. Mean is
    intentionally the primary target; robustness and cost remain secondary.
    """
    scoped = [s for s in summaries if s["stage"] == stage]
    baselines = {
        (s["algorithm"], s["city_count"]): s["mean_best_distance"]
        for s in scoped
        if s["config_id"] == f"{s['algorithm']}_baseline"
    }
    per_config: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for s in scoped:
        per_config.setdefault((s["algorithm"], s["config_id"]), []).append(s)
    rankings = []
    for (algorithm, config_id), values in sorted(per_config.items()):
        if len(values) != len(SIZES):
            raise ValueError(
                "Each configuration must run at both specified sizes"
            )
        ratios = [
            s["mean_best_distance"] / baselines[(algorithm, s["city_count"])]
            for s in values
        ]
        rankings.append({
            "stage": stage,
            "algorithm": algorithm,
            "config_id": config_id,
            "normalized_mean": statistics.mean(ratios),
            "mean_relative_improvement_pct": (
                100 * (1 - statistics.mean(ratios))
            ),
            "mean_run_seconds": statistics.mean(
                s["mean_seconds"] for s in values
            ),
            "worst_size_ratio": max(ratios),
            "std_city30": next(
                s["stdev_best_distance"] for s in values
                if s["city_count"] == 30
            ),
            "std_city50": next(
                s["stdev_best_distance"] for s in values
                if s["city_count"] == 50
            ),
        })
    return sorted(
        rankings,
        key=lambda row: (
            row["algorithm"], row["normalized_mean"], row["config_id"]
        ),
    )


def run_tuning(
    output_dir: Path = DEFAULT_OUTPUT,
    evaluations: int = 12_000,
    screen_runs: int = 3,
    confirm_runs: int = 8,
    shortlist_size: int = 3,
    data_path: Path = DATA_PATH,
) -> dict[str, Any]:
    """Execute a prespecified two-stage TSP tuning protocol and save evidence.

    The selected settings are intended for *later* independent final tests.
    We do not use the previous full-size SA/GA experiments as tuning targets.
    """
    if min(evaluations, screen_runs, confirm_runs, shortlist_size) <= 0:
        raise ValueError("All budgets and repetition counts must be positive")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = Path(data_path)
    data_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
    cities = load_cities(data_path)
    matrices = {size: build_distance_matrix(cities[:size]) for size in SIZES}
    configs = candidate_configs(evaluations)
    all_rows: list[dict[str, Any]] = []
    representative: dict[tuple[str, str], tuple[Any, int]] = {}
    seed_rule = "seed_base + 1000 * city_count + 1-based run number"

    def run_batch(
        stage: str, algorithm: str, names: list[str],
        number: int, seed_base: int,
    ) -> None:
        """Run each named candidate on the fixed problem sizes and seeds."""
        for config_id in names:
            config = configs[algorithm][config_id]
            print(
                f"{stage}: {algorithm} {config_id} "
                f"({number} × {len(SIZES)} runs)", flush=True,
            )
            for size in SIZES:
                matrix = matrices[size]
                for index, seed in enumerate(
                    recorded_seeds(seed_base, size, number), start=1
                ):
                    if algorithm == "SA":
                        result = simulated_annealing(matrix, config, seed)
                    else:
                        result = genetic_algorithm(matrix, config, seed)
                    validate_closed_route(
                        close_route(result.best_route, size), size
                    )
                    recalculated = tour_length(result.best_route, matrix)
                    if abs(recalculated - result.best_distance) > 1e-8:
                        raise RuntimeError(
                            "Inconsistent objective function result"
                        )
                    if result.evaluations != evaluations:
                        raise RuntimeError("Incorrect evaluation budget")
                    all_rows.append({
                        "stage": stage, "algorithm": algorithm,
                        "city_count": size, "config_id": config_id,
                        "run_number": index, "seed": seed,
                        "best_distance": result.best_distance,
                        "elapsed_seconds": result.elapsed_seconds,
                        "evaluations": result.evaluations,
                        "config_json": json.dumps(
                            asdict(config), sort_keys=True
                        ),
                    })
                    if stage == "confirmation" and size == 50:
                        key = (algorithm, config_id)
                        current = representative.get(key)
                        if (
                            current is None
                            or result.best_distance < current[0].best_distance
                        ):
                            representative[key] = (result, seed)

    for alg in ("SA", "GA"):
        run_batch(
            "screening", alg, list(configs[alg]),
            screen_runs, SEED_BASE_SCREEN,
        )
    screening_summary = _summaries(all_rows)
    screening_ranks = _ranks(screening_summary, "screening")
    shortlist: dict[str, list[str]] = {}
    for alg in ("SA", "GA"):
        top = [
            s["config_id"] for s in screening_ranks
            if s["algorithm"] == alg
        ][:shortlist_size]
        baseline = f"{alg}_baseline"
        shortlist[alg] = list(dict.fromkeys([*top, baseline]))
        print(f"CONFIRM {alg} shortlist: {shortlist[alg]}", flush=True)
        run_batch(
            "confirmation", alg, shortlist[alg],
            confirm_runs, SEED_BASE_CONFIRM,
        )

    summaries = _summaries(all_rows)
    screen_rank = _ranks(summaries, "screening")
    confirm_rank = _ranks(summaries, "confirmation")
    winners = {
        alg: next(
            r for r in confirm_rank if r["algorithm"] == alg
        )["config_id"]
        for alg in ("SA", "GA")
    }
    for alg, config_id in winners.items():
        best, seed = representative[(alg, config_id)]
        export_route_csv(
            best.best_route, cities[:50],
            output_dir / f"{alg.lower()}_tuned_best_route_50.csv",
        )
        if alg == "SA":
            history = [
                {"evaluations": item.evaluations,
                 "best_distance": item.best_distance,
                 "temperature": item.temperature}
                for item in best.history
            ]
        else:
            history = [
                {"evaluations": item.evaluations,
                 "best_distance": item.best_distance}
                for item in best.history
            ]
        _csv_write(
            output_dir / f"{alg.lower()}_tuned_best_trace_50.csv", history
        )
        print(
            f"WINNER {alg}: {config_id} seed={seed} "
            f"best={best.best_distance:.4f}", flush=True,
        )

    _csv_write(output_dir / "all_tuning_runs.csv", all_rows)
    _csv_write(output_dir / "tuning_summary.csv", summaries)
    _csv_write(output_dir / "screening_rankings.csv", screen_rank)
    _csv_write(output_dir / "confirmation_rankings.csv", confirm_rank)
    settings = {alg: {"config_id": name, **asdict(configs[alg][name])}
                for alg, name in winners.items()}
    manifest = {
        "purpose": (
            "Development-only two-stage hyperparameter tuning; "
            "NOT final 30-run comparison"
        ),
        "data_file": "data/cities.csv", "dataset_sha256": data_hash,
        "objective": (
            "src.tsp.tour_length, Euclidean closed tour, fixed first city"
        ),
        "subset_rule": "first N records; N in (30, 50)",
        "sizes": SIZES, "evaluations_per_run": evaluations,
        "algorithm_candidate_counts": {
            alg: len(configs[alg]) for alg in configs
        },
        "screening_runs_per_configuration_and_size": screen_runs,
        "confirmation_runs_per_configuration_and_size": confirm_runs,
        "screening_seed_base": SEED_BASE_SCREEN,
        "confirmation_seed_base": SEED_BASE_CONFIRM,
        "seed_rule": seed_rule, "shortlist_size": shortlist_size,
        "shortlists": shortlist,
        "selection_criterion": (
            "Across the two tuning problem sizes, choose the lowest average "
            "mean route length / same-algorithm same-stage baseline mean; "
            "use mean route quality as primary criterion and evaluate "
            "std/runtime separately"
        ),
        "baseline_configs": {alg: asdict(configs[alg][f"{alg}_baseline"])
                             for alg in configs},
        "selected": settings, "candidate_configs": {
            alg: {name: asdict(c) for name, c in configs[alg].items()}
            for alg in configs
        },
        "python": platform.python_version(), "platform": platform.platform(),
        "independence_caution": (
            "Repeated trials are independent runs with distinct seeds; shared "
            "numeric seeds across configs control randomness but do not make "
            "GA and SA trajectories paired observations."
        ),
        "holdout_warning": (
            "Both screening and confirmation are tuning data. For the final "
            "assessment comparison, use new disjoint seeds and 30 runs for "
            "each algorithm at city sizes 10,20,30,40,50. Do not report "
            "confirmation results as unbiased final algorithm performance."
        ),
    }
    (output_dir / "tuning_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "selected_configs.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    """Provide a reproducible command-line tuning entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--evaluations", type=int, default=12_000)
    parser.add_argument("--screen-runs", type=int, default=3)
    parser.add_argument("--confirm-runs", type=int, default=8)
    parser.add_argument("--shortlist-size", type=int, default=3)
    arguments = parser.parse_args()
    result = run_tuning(arguments.output, arguments.evaluations,
                        arguments.screen_runs, arguments.confirm_runs,
                        arguments.shortlist_size)
    print("Final tuned configs:", json.dumps(result["selected"], indent=2))


if __name__ == "__main__":
    main()
