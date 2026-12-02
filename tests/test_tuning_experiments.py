"""Checks for audited SA/GA tuning methodology and recorded outputs."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.genetic_algorithm import GeneticConfig
from src.simulated_annealing import AnnealingConfig
from src.tsp import load_cities
from src.tuning_experiments import (
    DATA_PATH,
    SEED_BASE_CONFIRM,
    SEED_BASE_SCREEN,
    candidate_configs,
    recorded_seeds,
    run_tuning,
    _ranks,
)


class TuningProtocolTests(unittest.TestCase):
    """Verify budgets, finite candidate sets and complete output contract."""

    def test_candidate_lists_are_fixed_and_labeled(self) -> None:
        """Check expected, unique names and config object types."""
        grid = candidate_configs(12_000)
        self.assertEqual(len(grid["SA"]), 15)
        self.assertEqual(len(grid["GA"]), 23)
        self.assertEqual(len(set(grid["SA"])), 15)
        self.assertEqual(len(set(grid["GA"])), 23)
        self.assertIsInstance(grid["SA"]["SA_baseline"], AnnealingConfig)
        self.assertIsInstance(grid["GA"]["GA_baseline"], GeneticConfig)

    def test_exact_budget_across_candidates(self) -> None:
        """Every candidate must use the requested objective-call budget."""
        for configs in candidate_configs(800).values():
            for config in configs.values():
                self.assertEqual(config.max_evaluations, 800)

    def test_seed_splits_are_disjoint(self) -> None:
        """Screening and confirmation must not reuse numerical seeds."""
        for size in (30, 50):
            first = recorded_seeds(SEED_BASE_SCREEN, size, 16)
            second = recorded_seeds(SEED_BASE_CONFIRM, size, 16)
            self.assertEqual(len(set(first)), 16)
            self.assertEqual(len(set(second)), 16)
            self.assertTrue(set(first).isdisjoint(second))

    def test_baseline_id_is_not_confused_with_other_names(self) -> None:
        """A candidate ending in baseline must not hijack normalization."""
        data = [
            {
                "stage": "screening",
                "algorithm": "SA",
                "city_count": size,
                "config_id": name,
                "mean_best_distance": value,
                "mean_seconds": 0.1,
                "stdev_best_distance": 1.0,
            }
            for size, true_base, swap_base in (
                (30, 100.0, 300.0),
                (50, 200.0, 500.0),
            )
            for name, value in (
                ("SA_baseline", true_base),
                ("SA_swap_baseline", swap_base),
            )
        ]
        ranked = _ranks(data, "screening")
        baseline = next(
            row for row in ranked if row["config_id"] == "SA_baseline"
        )
        swap = next(
            row for row in ranked if row["config_id"] == "SA_swap_baseline"
        )
        self.assertAlmostEqual(baseline["normalized_mean"], 1.0)
        self.assertGreater(swap["normalized_mean"], 1.0)

    def test_invalid_seeds_are_rejected(self) -> None:
        """Seed helper requires positive city and run counts."""
        with self.assertRaises(ValueError):
            recorded_seeds(1, 0, 4)
        with self.assertRaises(ValueError):
            recorded_seeds(1, 30, 0)

    def test_dataset_matches_assessment(self) -> None:
        """Check that the shared city file still has fifty records."""
        self.assertEqual(len(load_cities(DATA_PATH)), 50)

    def test_end_to_end_tiny_tuning(self) -> None:
        """Smoke test output files, summaries and seed/fitness checks."""
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            manifest = run_tuning(
                folder,
                evaluations=200,
                screen_runs=1,
                confirm_runs=1,
                shortlist_size=1,
            )
            self.assertEqual(set(manifest["selected"]), {"SA", "GA"})
            self.assertEqual(manifest["evaluations_per_run"], 200)
            selected = json.loads(
                (folder / "selected_configs.json").read_text()
            )
            self.assertEqual(set(selected), {"SA", "GA"})
            for algo in ("sa", "ga"):
                self.assertTrue(
                    (folder / f"{algo}_tuned_best_route_50.csv").exists()
                )
                with (
                    folder / f"{algo}_tuned_best_route_50.csv"
                ).open(newline="", encoding="utf-8") as handle:
                    closed = list(csv.DictReader(handle))
                self.assertEqual(len(closed), 51)
                self.assertEqual(closed[0]["City"], closed[-1]["City"])
            with (folder / "all_tuning_runs.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(rows)
            self.assertTrue(all(int(row["evaluations"]) == 200
                                for row in rows))


if __name__ == "__main__":
    unittest.main()
