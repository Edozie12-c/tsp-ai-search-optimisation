"""Unit and small end-to-end tests of Step 5 methodology and outputs."""

import csv
import math
import tempfile
import unittest
from pathlib import Path

from src.final_evaluation import (
    analyze,
    analyze,
    cliffs_delta,
    exact_tsp_held_karp,
    holm_adjust,
    load_configs,
    run_final,
    welch_ci_difference,
)
from src.tsp import (
    build_distance_matrix, load_cities, tour_length, validate_closed_route
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FinalEvaluationTests(unittest.TestCase):
    def test_frozen_configs_match_budget(self):
        sa, ga, original = load_configs(
            PROJECT_ROOT / "results/tuning/selected_configs.json"
        )
        self.assertEqual(sa.max_evaluations, ga.max_evaluations)
        self.assertEqual(sa.max_evaluations, 12000)
        self.assertEqual(original["GA"]["population_size"], 40)

    def test_holm_adjustment(self):
        self.assertEqual(
            [round(x, 3) for x in holm_adjust([0.04, 0.001, 0.03])],
            [0.06, 0.003, 0.06],
        )
        self.assertEqual(holm_adjust([1, 1]), [1, 1])

    def test_cliffs_delta_direction(self):
        self.assertEqual(cliffs_delta([1, 2, 3], [4, 5, 6]), -1)
        self.assertEqual(cliffs_delta([4, 5, 6], [1, 2, 3]), 1)
        self.assertEqual(cliffs_delta([1, 2], [1, 2]), 0)

    def test_welch_ci_direction(self):
        difference, low, high = welch_ci_difference([1, 2, 3], [4, 5, 6])
        self.assertAlmostEqual(difference, 3.0)
        self.assertLess(low, difference)
        self.assertGreater(high, difference)

    def test_exact_10_city_reference(self):
        cities = load_cities(PROJECT_ROOT / "data/cities.csv")
        optimum = exact_tsp_held_karp(build_distance_matrix(cities[:10]))
        self.assertAlmostEqual(optimum, 290.3067737918128, places=8)

    def test_full_runner_smoke_uses_shared_distance(self):
        with tempfile.TemporaryDirectory() as temporary:
            rows, summaries, stats = run_final(
                PROJECT_ROOT, Path(temporary), runs=2,
                seed_base=400000012, sizes=(10,),
            )
            self.assertEqual(len(rows), 4)
            self.assertEqual(summaries, [])
            self.assertEqual(stats, [])
            self.assertEqual({r["evaluations"] for r in rows}, {12000})
            self.assertEqual({r["algorithm"] for r in rows}, {"SA", "GA"})
            self.assertTrue(
                (Path(temporary) / "best_route_sa_10.csv").exists()
            )
            self.assertTrue(
                (Path(temporary) / "best_route_ga_10.csv").exists()
            )

    def test_final_record_completeness_and_statistical_consistency(self):
        """Validate final rows are held out and summary p-values match."""
        final_dir = PROJECT_ROOT / "results/final"
        with (final_dir / "final_runs.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 300)
        self.assertEqual(len(set(int(r["seed"]) for r in rows)), 300)
        self.assertEqual({int(r["evaluations"]) for r in rows}, {12000})
        means, comparisons = analyze(rows)
        self.assertEqual(len(means), 10)
        self.assertEqual(len(comparisons), 5)
        by_size = {r["city_count"]: r for r in comparisons}
        self.assertFalse(by_size[30]["significant_holm_05"])
        self.assertTrue(by_size[40]["significant_holm_05"])
        self.assertTrue(by_size[50]["significant_holm_05"])
        self.assertEqual(by_size[10]["holm_p"], 1.0)

    def test_final_exported_routes_are_complete_and_recalculate(self):
        """Check all ten best exported closed tours against raw fitness."""
        final_dir = PROJECT_ROOT / "results/final"
        cities = load_cities(PROJECT_ROOT / "data/cities.csv")
        with (final_dir / "final_runs.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        for size in (10, 20, 30, 40, 50):
            matrix = build_distance_matrix(cities[:size])
            by_name = {
                city.name: index for index, city in enumerate(cities[:size])
            }
            for algorithm in ("SA", "GA"):
                route_path = (
                    final_dir / f"best_route_{algorithm.lower()}_{size}.csv"
                )
                with route_path.open(newline="") as handle:
                    names = [row["City"] for row in csv.DictReader(handle)]
                indices = tuple(by_name[name] for name in names)
                validate_closed_route(indices, size)
                recomputed = tour_length(indices[:-1], matrix)
                minimum = min(
                    float(r["best_distance"]) for r in rows
                    if int(r["city_count"]) == size
                    and r["algorithm"] == algorithm
                )
                self.assertAlmostEqual(recomputed, minimum, places=7)


if __name__ == "__main__":
    unittest.main()
