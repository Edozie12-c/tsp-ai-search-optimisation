"""Tests for GA validity, reproducibility, and shared objective functions."""

from __future__ import annotations

import csv
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

from src.ga_experiments import run_experiment
from src.genetic_algorithm import (
    GeneticConfig,
    genetic_algorithm,
    mutate_route,
    order_crossover,
    random_route,
)
from src.tsp import (
    build_distance_matrix,
    close_route,
    load_cities,
    tour_length,
    validate_closed_route,
    validate_route,
)


PROJECT = Path(__file__).resolve().parents[1]


class TestPermutationOperators(unittest.TestCase):
    """Ensure operators never introduce missing, duplicate, or start cities."""

    def test_random_population_is_valid(self) -> None:
        rng = random.Random(2026)
        for size in (3, 4, 10, 20, 30, 40, 50):
            for _ in range(100):
                candidate = random_route(size, rng)
                validate_route(candidate, size)
                validate_closed_route(close_route(candidate, size), size)

    def test_order_crossover_10000_offspring(self) -> None:
        rng = random.Random(731)
        for size in (3, 4, 10, 20, 30, 40, 50):
            for _ in range(1500):
                p1 = random_route(size, rng)
                p2 = random_route(size, rng)
                child = order_crossover(p1, p2, rng)
                validate_route(child, size)
                self.assertEqual(child[0], 0)
                self.assertEqual(len(set(child)), size)
                self.assertEqual(set(child), set(p1))

    def test_crossover_does_not_modify_parents(self) -> None:
        rng = random.Random(7)
        parent_a = [0, 1, 2, 3, 4, 5, 6]
        parent_b = [0, 6, 5, 4, 3, 2, 1]
        order_crossover(parent_a, parent_b, rng)
        self.assertEqual(parent_a, [0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(parent_b, [0, 6, 5, 4, 3, 2, 1])

    def test_mutations_10000_offspring(self) -> None:
        rng = random.Random(37)
        for size in (3, 4, 10, 20, 30, 40, 50):
            for operator in ("inversion", "swap"):
                for _ in range(750):
                    route = random_route(size, rng)
                    child = mutate_route(route, rng, operator)
                    validate_route(child, size)
                    self.assertEqual(route[0], child[0])
                    self.assertEqual(set(route), set(child))

    def test_operator_invalid_inputs_are_rejected(self) -> None:
        rng = random.Random(5)
        with self.assertRaises(ValueError):
            order_crossover((0, 1, 2), (0, 1, 1), rng)
        with self.assertRaises(ValueError):
            order_crossover((0, 1, 2), (0, 1, 2, 3), rng)
        with self.assertRaises(ValueError):
            mutate_route((0, 1, 1), rng)
        with self.assertRaises(ValueError):
            mutate_route((0, 1, 2), rng, "shuffle")
        with self.assertRaises(ValueError):
            random_route(2, rng)


class TestGeneticAlgorithm(unittest.TestCase):
    """Verify seeded searches, numerical correctness, and edge cases."""

    @classmethod
    def setUpClass(cls) -> None:
        cities = load_cities(PROJECT / "data" / "cities.csv")
        cls.distances = build_distance_matrix(cities[:15])

    def test_exact_budget_and_shared_distance(self) -> None:
        config = GeneticConfig(
            max_evaluations=357, population_size=40,
            tournament_size=3, elite_count=2, trace_interval=50
        )
        result = genetic_algorithm(self.distances, config, seed=41)
        self.assertEqual(result.evaluations, 357)
        validate_route(result.best_route, len(self.distances))
        self.assertTrue(
            math.isclose(
                result.best_distance,
                tour_length(result.best_route, self.distances),
                abs_tol=1e-9,
            )
        )
        self.assertEqual(result.history[-1].evaluations, 357)
        self.assertEqual(result.history[0].evaluations, 1)
        self.assertLessEqual(
            result.best_distance, result.initial_best_distance
        )
        self.assertEqual(result.generations, 9)

    def test_repeated_seed_reproducible(self) -> None:
        config = GeneticConfig(max_evaluations=450, population_size=30)
        left = genetic_algorithm(self.distances, config, 1923)
        right = genetic_algorithm(self.distances, config, 1923)
        self.assertEqual(left.best_route, right.best_route)
        self.assertEqual(left.best_distance, right.best_distance)
        self.assertEqual(left.history, right.history)
        self.assertEqual(left.crossover_events, right.crossover_events)
        self.assertEqual(left.mutation_events, right.mutation_events)
        # Elapsed time can differ and is intentionally not compared.

    def test_convergence_nonincreasing(self) -> None:
        result = genetic_algorithm(
            self.distances,
            GeneticConfig(max_evaluations=410, population_size=40,
                          trace_interval=25),
            seed=20,
        )
        values = [point.best_distance for point in result.history]
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))

    def test_no_crossover_or_mutation_runs(self) -> None:
        result = genetic_algorithm(
            self.distances,
            GeneticConfig(
                max_evaluations=201, population_size=20,
                crossover_rate=0, mutation_rate=0,
                elite_count=0,
            ),
            seed=1,
        )
        self.assertEqual(result.crossover_events, 0)
        self.assertEqual(result.mutation_events, 0)
        self.assertEqual(result.evaluations, 201)
        validate_route(result.best_route, len(self.distances))

    def test_minimum_population_budget(self) -> None:
        result = genetic_algorithm(
            self.distances,
            GeneticConfig(max_evaluations=4, population_size=4),
            seed=3,
        )
        self.assertEqual(result.evaluations, 4)
        self.assertEqual(result.generations, 0)
        self.assertEqual(result.history[-1].evaluations, 4)

    def test_invalid_matrix_and_seed(self) -> None:
        config = GeneticConfig(max_evaluations=40, population_size=20)
        with self.assertRaises(ValueError):
            genetic_algorithm([[0.0, 1.0], [1.0, 0.0]], config, 0)
        with self.assertRaises(ValueError):
            genetic_algorithm(self.distances, config, True)
        with self.assertRaises(ValueError):
            genetic_algorithm(self.distances, config, "bad")
        with self.assertRaises(ValueError):
            genetic_algorithm([[0., 1., 2.], [1., 0., 3.],
                               [2., 4., 0.]], config, 0)

    def test_experiment_exports_correct_closed_tours(self) -> None:
        """Small integration experiment exercises metadata and route export."""
        source = PROJECT / "data" / "cities.csv"
        cities = load_cities(source)
        config = GeneticConfig(max_evaluations=35, population_size=10)
        with tempfile.TemporaryDirectory() as temp_dir:
            rows, summaries = run_experiment(
                cities, sizes=(10, 20), runs=2, config=config,
                output_dir=temp_dir, dataset_path=source,
            )
            self.assertEqual(len(rows), 4)
            self.assertEqual(len(summaries), 2)
            self.assertTrue(all(row["evaluations"] == 35 for row in rows))
            with (Path(temp_dir) / "ga_runs.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 4)
            settings = json.loads(
                (Path(temp_dir) / "ga_manifest.json").read_text()
            )
            self.assertEqual(settings["sizes"], [10, 20])
            for size in (10, 20):
                path = Path(temp_dir) / f"ga_best_route_{size}.csv"
                with path.open(encoding="utf-8", newline="") as stream:
                    route_rows = list(csv.DictReader(stream))
                self.assertEqual(len(route_rows), size + 1)
                self.assertEqual(route_rows[0]["City"], "City_1")
                self.assertEqual(route_rows[-1]["City"], "City_1")

    def test_invalid_config(self) -> None:
        for overrides in (
            {"population_size": 3},
            {"max_evaluations": 5, "population_size": 10},
            {"tournament_size": 1},
            {"tournament_size": 101},
            {"elite_count": 100},
            {"elite_count": -1},
            {"crossover_rate": 1.2},
            {"mutation_rate": float("nan")},
            {"mutation_operator": "scramble"},
            {"trace_interval": 0},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    GeneticConfig(**overrides)


if __name__ == "__main__":
    unittest.main()
