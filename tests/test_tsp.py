"""Unit tests for TSP dataset loading, distances and tour validity."""

import csv
import math
import tempfile
import unittest
from pathlib import Path

from src.tsp import (
    build_distance_matrix,
    close_route,
    euclidean_distance,
    export_route_csv,
    load_cities,
    route_city_names,
    tour_length,
    validate_closed_route,
    validate_route,
)


ROOT = Path(__file__).resolve().parents[1]


class TestTspFoundation(unittest.TestCase):
    """Check the actual supplied dataset and representative invalid routes."""

    @classmethod
    def setUpClass(cls):
        cls.cities = load_cities(ROOT / "data" / "cities.csv")
        cls.matrix = build_distance_matrix(cls.cities)

    def test_dataset_contains_exactly_50_unique_cities(self):
        self.assertEqual(len(self.cities), 50)
        self.assertEqual(len({city.name for city in self.cities}), 50)
        self.assertEqual(self.cities[0].name, "City_1")
        self.assertEqual(self.cities[-1].name, "City_50")

    def test_coordinates_are_finite(self):
        for city in self.cities:
            self.assertTrue(math.isfinite(city.x))
            self.assertTrue(math.isfinite(city.y))

    def test_euclidean_distance_known_pair(self):
        self.assertAlmostEqual(
            euclidean_distance(self.cities[0], self.cities[1]),
            50.17136010935256,
            places=10,
        )

    def test_distance_matrix_is_symmetric_and_zero_on_diagonal(self):
        self.assertEqual(len(self.matrix), 50)
        for i in range(50):
            self.assertEqual(len(self.matrix[i]), 50)
            self.assertEqual(self.matrix[i][i], 0.0)
            for j in range(i + 1, 50):
                self.assertGreater(self.matrix[i][j], 0.0)
                self.assertAlmostEqual(self.matrix[i][j], self.matrix[j][i])

    def test_valid_open_and_closed_tour(self):
        route = tuple(range(50))
        validate_route(route, 50)
        closed = close_route(route, 50)
        validate_closed_route(closed, 50)
        self.assertEqual(len(closed), 51)
        self.assertEqual(closed[0], closed[-1])
        self.assertEqual(route_city_names(route, self.cities)[-1], "City_1")

    def test_example_baseline_includes_return_edge(self):
        route = tuple(range(50))
        expected = math.fsum(
            euclidean_distance(self.cities[i], self.cities[(i + 1) % 50])
            for i in range(50)
        )
        self.assertAlmostEqual(tour_length(route, self.matrix), expected)
        self.assertAlmostEqual(expected, 2663.9638330914204, places=8)

    def test_invalid_routes_are_rejected(self):
        invalid_routes = [
            tuple(range(49)),                    # missing a city
            (0, 1, 2, 2, *range(4, 50)),         # duplicated city, missing 3
            (1, 0, *range(2, 50)),               # incorrect start
            (0, *range(1, 49), 50),             # out-of-range index
            (0, *range(1, 49), True),           # bool is not a city index
        ]
        for route in invalid_routes:
            with self.subTest(route=route):
                with self.assertRaises(ValueError):
                    validate_route(route, 50)

    def test_open_route_must_not_be_passed_to_closed_validator(self):
        with self.assertRaises(ValueError):
            validate_closed_route(tuple(range(50)), 50)

    def test_closed_route_must_return_to_start(self):
        broken = (*range(50), 1)
        with self.assertRaisesRegex(ValueError, "return to the starting"):
            validate_closed_route(broken, 50)

    def test_triangle_example_counts_return_edge(self):
        from src.tsp import City
        cities = [City("A", 0.0, 0.0), City("B", 3.0, 0.0),
                  City("C", 3.0, 4.0)]
        distances = build_distance_matrix(cities)
        self.assertEqual(tour_length((0, 1, 2), distances), 12.0)

    def test_export_contains_start_and_end(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = export_route_csv(
                tuple(range(50)), self.cities, Path(tmpdir) / "route.csv"
            )
            with output.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 51)
            self.assertEqual(rows[0]["City"], "City_1")
            self.assertEqual(rows[-1]["City"], "City_1")
            self.assertEqual(rows[-1]["Step"], "51")

    def test_invalid_duplicate_identifier_in_csv(self):
        text = "City,X,Y\nA,1,2\nA,3,4\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "invalid.csv"
            path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_cities(path)

    def test_invalid_nonfinite_coordinate_in_csv(self):
        text = "City,X,Y\nA,1,2\nB,nan,4\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "invalid.csv"
            path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                load_cities(path)


if __name__ == "__main__":
    unittest.main()
