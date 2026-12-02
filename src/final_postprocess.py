"""Rebuild statistics, best tours and manifest from saved trials.

The source Step 5 runner saves all final run records before inferential
analysis. This module can reconstruct downstream products if their
rendering fails, without rerunning expensive evaluation trials. It
independently recalculates every best route's objective from its seed.

Run: python -m src.final_postprocess
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from src.final_evaluation import (
    FINAL_SEED_BASE,
    GA_SEED_OFFSET,
    SIZES,
    analyze,
    exact_tsp_held_karp,
    load_configs,
    write_csv,
)
from src.genetic_algorithm import genetic_algorithm
from src.simulated_annealing import simulated_annealing
from src.tsp import (
    build_distance_matrix,
    close_route,
    export_route_csv,
    load_cities,
    tour_length,
    validate_closed_route,
)


def rebuild(project_root: Path, output_dir: Path | None = None) -> None:
    """Regenerate, validate and cite archived 300-run Step 5 results."""
    output_dir = output_dir or project_root / "results" / "final"
    with (output_dir / "final_runs.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        rows = list(csv.DictReader(file))
    with (output_dir / "final_convergence.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        traces = list(csv.DictReader(file))
    if len(rows) != 300:
        raise ValueError(f"Expected 300 final runs; got {len(rows)}")
    seen = set()
    order_tally = {"SA_first": 0, "GA_first": 0}
    for row in rows:
        key = (
            int(row["city_count"]),
            row["algorithm"],
            int(row["run_number"]),
        )
        if key in seen:
            raise ValueError("Duplicate run record")
        seen.add(key)
        if int(row["evaluations"]) != 12000:
            raise ValueError("Mismatched objective budget")
        size, alg, run = key
        expected_seed = (
            FINAL_SEED_BASE + 1000 * size + run
            + (GA_SEED_OFFSET if alg == "GA" else 0)
        )
        if int(row["seed"]) != expected_seed:
            raise ValueError("Unexpected final seed")
        if int(row["execution_order"]) == 1:
            order_tally[f"{alg}_first"] += 1
    for size in SIZES:
        for alg in ("SA", "GA"):
            if sum((int(r["city_count"]) == size and r["algorithm"] == alg)
                   for r in rows) != 30:
                raise ValueError("Missing trial(s) at one city size")
    if len(traces) != 300 * 121:
        raise ValueError("Expected exactly 121 trace checkpoints per trial")

    summaries, comparisons = analyze(rows)
    write_csv(output_dir / "final_summary.csv", summaries)
    write_csv(output_dir / "final_statistics.csv", comparisons)

    cities = load_cities(project_root / "data" / "cities.csv")
    frozen_path = project_root / "results" / "tuning" / "selected_configs.json"
    sa_config, ga_config, frozen = load_configs(frozen_path)
    for size in SIZES:
        subset = cities[:size]
        matrix = build_distance_matrix(subset)
        for alg in ("SA", "GA"):
            best_record = min(
                (r for r in rows if int(r["city_count"]) == size
                 and r["algorithm"] == alg),
                key=lambda r: float(r["best_distance"]),
            )
            seed = int(best_record["seed"])
            result = (
                simulated_annealing(matrix, sa_config, seed)
                if alg == "SA"
                else genetic_algorithm(matrix, ga_config, seed)
            )
            if not math.isclose(
                result.best_distance, float(best_record["best_distance"]),
                abs_tol=1e-8
            ):
                raise AssertionError(
                    f"Could not reproduce best {size}-city {alg} route"
                )
            validate_closed_route(close_route(result.best_route, size), size)
            if not math.isclose(
                tour_length(result.best_route, matrix),
                result.best_distance, abs_tol=1e-8
            ):
                raise AssertionError(
                    "Shared objective did not reproduce route length"
                )
            export_route_csv(
                result.best_route, subset,
                output_dir / f"best_route_{alg.lower()}_{size}.csv"
            )

    ds = project_root / "data" / "cities.csv"
    exact_ten = exact_tsp_held_karp(build_distance_matrix(cities[:10]))
    manifest = {
        "purpose": (
            "Independent held-out 30-run final SA/GA comparison"
        ),
        "processed_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "data/cities.csv",
        "dataset_sha256": hashlib.sha256(ds.read_bytes()).hexdigest(),
        "objective": "src.tsp.tour_length; closed symmetric Euclidean tour",
        "subset_method": "First N original CSV records; N=10,20,30,40,50",
        "fixed_start": "City_1, zero-based index 0",
        "frozen_config_file": "results/tuning/selected_configs.json",
        "frozen_config_sha256": hashlib.sha256(
            frozen_path.read_bytes()
        ).hexdigest(),
        "configurations": frozen,
        "runs_per_algorithm_size": 30,
        "sizes": list(SIZES),
        "evaluation_budget_per_run": sa_config.max_evaluations,
        "final_seed_base": FINAL_SEED_BASE,
        "ga_seed_offset": GA_SEED_OFFSET,
        "seed_rule": (
            "base + 1000*N + run_number + (0 SA; 2000000 GA)"
        ),
        "order_randomization": (
            "seeded shuffle: base + 3000000 + 1000*N + run_number"
        ),
        "execution_order_tallies": order_tally,
        "total_runs": len(rows),
        "total_evaluations": len(rows) * sa_config.max_evaluations,
        "convergence_record_count": len(traces),
        "primary_endpoint": (
            "Best-so-far closed-tour length at 12000 evaluations"
        ),
        "primary_test": (
            "Independent Welch two-sided t-tests; Holm correction"
        ),
        "degenerate_case_handling": (
            "Identical constant outcomes: descriptively equal "
            "(t=0, p=1, CI=[0,0]); true t is undefined"
        ),
        "sensitivity": "Mann-Whitney U test (unadjusted), Cliff's delta",
        "confidence_intervals": (
            "Individual, unadjusted Welch 95% CI (GA - SA mean)"
        ),
        "exact_10_city_optimum": exact_ten,
        "exact_method": "Held-Karp dynamic programming, 10 cities only",
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "platform": platform.platform(),
        "limitations": [
            "50-city optimum and 20-40 city optima are unknown",
            "Equal fitness evaluation budgets do not imply equal runtimes",
            "Runtime values are implementation- and environment-dependent",
            "One dataset with nested first-N subsets",
            "No natural pairing between algorithm runs",
            "Tuning seeds (Step 4) are disjoint from final held-out seeds",
            "95% individual CIs have no simultaneous multiplicity adjustment",
        ],
    }
    (output_dir / "final_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"Recovered all derived products from {len(rows)} stored final runs")
    for size in SIZES:
        s = [r for r in summaries if r["city_count"] == size]
        c = next(r for r in comparisons if r["city_count"] == size)
        print(
            f"{size} cities: SA {s[0]['mean_route']:.2f}, "
            f"GA {s[1]['mean_route']:.2f}, "
            f"Holm p={c['holm_p']:.5g}"
        )


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    rebuild(args.root)


if __name__ == "__main__":
    main()
