"""Tests of simulated annealing operators, bookkeeping and reproducibility."""

import math
import random
import unittest
from pathlib import Path

from src.simulated_annealing import (
    AnnealingConfig,
    acceptance_probability,
    propose_neighbor,
    simulated_annealing,
)
from src.tsp import (
    build_distance_matrix,
    close_route,
    load_cities,
    tour_length,
    validate_closed_route,
    validate_route,
)


ROOT = Path(__file__).resolve().parents[1]


class TestAnnealing(unittest.TestCase):
    """Exercise the real dataset and deliberately small synthetic cases."""

    @classmethod
    def setUpClass(cls):
        cls.cities = load_cities(ROOT / "data" / "cities.csv")
        cls.distances = build_distance_matrix(cls.cities)

    def test_acceptance_probability(self):
        self.assertEqual(acceptance_probability(-5, 1), 1)
        self.assertEqual(acceptance_probability(0, 1), 1)
        self.assertAlmostEqual(
            acceptance_probability(5, 2), math.exp(-2.5)
        )
        self.assertGreater(
            acceptance_probability(10, 100),
            acceptance_probability(10, 1),
        )

    def test_invalid_acceptance_parameters(self):
        for temperature in (0, -1, float("nan")):
            with self.subTest(temperature=temperature):
                with self.assertRaises(ValueError):
                    acceptance_probability(1, temperature)
        with self.assertRaises(ValueError):
            acceptance_probability(float("inf"), 1)

    def test_config_validation(self):
        for kwargs in (
            {"max_evaluations": 2},
            {"max_evaluations": True},
            {"initial_temperature": 0},
            {"initial_temperature": float("inf")},
            {"final_temperature": 100, "initial_temperature": 10},
            {"neighbourhood": "wrong"},
            {"trace_interval": 0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    AnnealingConfig(**kwargs)

    def test_geometric_cooling_factor(self):
        config = AnnealingConfig(
            max_evaluations=1000,
            initial_temperature=80,
            final_temperature=0.5,
        )
        self.assertLess(config.cooling_factor, 1)
        self.assertAlmostEqual(
            80 * config.cooling_factor ** (config.max_evaluations - 2),
            0.5,
        )

    def test_neighborhood_preserves_a_valid_route(self):
        original = tuple(range(50))
        for operator in ("2opt", "swap"):
            rng = random.Random(456)
            for _ in range(250):
                candidate = propose_neighbor(original, rng, operator)
                validate_route(candidate, 50)
                self.assertEqual(candidate[0], 0)
                self.assertEqual(len(candidate), 50)

    def test_neighborhood_2opt_reversal_and_swap(self):
        original = (0, 1, 2, 3, 4)
        two_opt = propose_neighbor(original, random.Random(5), "2opt")
        swap = propose_neighbor(original, random.Random(5), "swap")
        self.assertEqual(two_opt[0], 0)
        self.assertEqual(swap[0], 0)
        self.assertEqual(sorted(two_opt), list(range(5)))
        self.assertEqual(sorted(swap), list(range(5)))

    def test_real_dataset_returns_valid_closed_tour(self):
        config = AnnealingConfig(max_evaluations=2000, trace_interval=200)
        result = simulated_annealing(self.distances, config, seed=1234)
        validate_route(result.best_route, 50)
        validate_closed_route(close_route(result.best_route, 50), 50)
        self.assertEqual(result.evaluations, config.max_evaluations)
        self.assertAlmostEqual(
            result.best_distance,
            tour_length(result.best_route, self.distances),
        )
        self.assertLessEqual(result.best_distance, result.initial_distance)
        self.assertGreaterEqual(
            result.proposals_accepted, result.uphill_moves_accepted
        )
        self.assertGreater(result.elapsed_seconds, 0)

    def test_all_observed_best_distances_are_nonincreasing(self):
        result = simulated_annealing(
            self.distances,
            AnnealingConfig(max_evaluations=1000, trace_interval=73),
            seed=9,
        )
        bests = [point.best_distance for point in result.history]
        self.assertTrue(all(a >= b for a, b in zip(bests, bests[1:])))
        self.assertEqual(result.history[0].evaluations, 1)
        self.assertEqual(result.history[-1].evaluations, 1000)
        self.assertAlmostEqual(
            result.history[-1].best_distance, result.best_distance
        )

    def test_seed_reproduces_exact_search_path_not_wall_clock(self):
        config = AnnealingConfig(max_evaluations=1000, trace_interval=31)
        first = simulated_annealing(self.distances, config, seed=2026)
        second = simulated_annealing(self.distances, config, seed=2026)
        self.assertEqual(first.best_route, second.best_route)
        self.assertEqual(first.best_distance, second.best_distance)
        self.assertEqual(first.history, second.history)
        self.assertEqual(first.proposals_accepted, second.proposals_accepted)

    def test_custom_initial_route_is_used(self):
        route = tuple(range(50))
        result = simulated_annealing(
            self.distances,
            AnnealingConfig(max_evaluations=100),
            seed=888,
            initial_route=route,
        )
        self.assertAlmostEqual(
            result.initial_distance, tour_length(route, self.distances)
        )
        self.assertLessEqual(result.best_distance, result.initial_distance)

    def test_swap_neighborhood_runs(self):
        result = simulated_annealing(
            self.distances,
            AnnealingConfig(max_evaluations=150, neighbourhood="swap"),
            seed=123,
        )
        validate_route(result.best_route, 50)

    def test_reject_invalid_input_matrix_and_route(self):
        config = AnnealingConfig(max_evaluations=100)
        with self.assertRaisesRegex(ValueError, "square"):
            simulated_annealing([[0, 1, 1], [1, 0], [1, 1, 0]], config, 1)
        bad = [row[:] for row in self.distances]
        bad[0][1] = -1
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            simulated_annealing(bad, config, 1)
        with self.assertRaises(ValueError):
            simulated_annealing(self.distances, config, 1, tuple(range(49)))
        with self.assertRaises(ValueError):
            simulated_annealing(self.distances, config, seed=True)


if __name__ == "__main__":
    unittest.main()
