"""Reusable, dependency-free TSP data handling and route validation.

A solution is a permutation of 0-based city indices. A route of N cities
contains exactly N indices; the return to the starting city is implicit in
``tour_length`` and explicit in ``close_route`` / exported route files.

Distances use Euclidean geometry on the supplied 2-D coordinates, and are
measured in coordinate units (not necessarily kilometres).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class City:
    """A labelled location in a two-dimensional Euclidean plane."""

    name: str
    x: float
    y: float


def load_cities(csv_path: str | Path) -> list[City]:
    """Load an ordered list of cities from a CSV with City, X and Y columns.

    Raises:
        FileNotFoundError: If the input file is missing.
        ValueError: If columns, identifiers or coordinates are invalid.
    """
    cities: list[City] = []
    known_names: set[str] = set()

    with Path(csv_path).open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or set(reader.fieldnames) != {
            "City", "X", "Y"
        }:
            raise ValueError("CSV must have exactly the columns: City, X, Y")

        for line_number, row in enumerate(reader, start=2):
            if None in row or any(
                value is None for value in row.values()
            ):
                raise ValueError(f"Malformed CSV row at line {line_number}")

            name = row["City"].strip()
            if not name:
                raise ValueError(
                    f"Empty city identifier at line {line_number}"
                )
            if name in known_names:
                raise ValueError(f"Duplicate city identifier: {name}")

            try:
                x = float(row["X"])
                y = float(row["Y"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid coordinates for {name} at line {line_number}"
                ) from exc
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"Non-finite coordinates for {name}")

            cities.append(City(name=name, x=x, y=y))
            known_names.add(name)

    if len(cities) < 2:
        raise ValueError("At least two cities are required")
    return cities


def euclidean_distance(city_a: City, city_b: City) -> float:
    """Return the straight-line distance between two cities."""
    return math.hypot(city_a.x - city_b.x, city_a.y - city_b.y)


def build_distance_matrix(cities: Sequence[City]) -> list[list[float]]:
    """Build a symmetric N-by-N Euclidean distance matrix."""
    n_cities = len(cities)
    if n_cities < 2:
        raise ValueError("At least two cities are required")

    distances = [[0.0] * n_cities for _ in range(n_cities)]
    for i in range(n_cities):
        for j in range(i + 1, n_cities):
            distance = euclidean_distance(cities[i], cities[j])
            distances[i][j] = distance
            distances[j][i] = distance
    return distances


def validate_route(
    route: Sequence[int], n_cities: int, start_index: int = 0
) -> None:
    """Validate an *open representation* of a closed TSP tour.

    ``route`` must list every index from 0 to n_cities-1 exactly once, with
    the specified starting city first. The closing return edge is implicit.

    Raises:
        ValueError: If the route is malformed or violates TSP constraints.
    """
    if n_cities < 2:
        raise ValueError("At least two cities are required")
    if not isinstance(start_index, int) or isinstance(start_index, bool):
        raise ValueError("Starting city index must be an integer")
    if not 0 <= start_index < n_cities:
        raise ValueError("Starting city index is out of range")
    if len(route) != n_cities:
        raise ValueError(
            f"Route must have {n_cities} unique city indices; got {len(route)}"
        )
    if any(not isinstance(i, int) or isinstance(i, bool) for i in route):
        raise ValueError("All route entries must be integer city indices")
    if route[0] != start_index:
        raise ValueError(f"Route must start at city index {start_index}")
    if set(route) != set(range(n_cities)):
        raise ValueError("Route must visit every city exactly once")


def close_route(
    route: Sequence[int], n_cities: int, start_index: int = 0
) -> tuple[int, ...]:
    """Return a validated, explicitly closed tour (N + 1 indices)."""
    validate_route(route, n_cities, start_index)
    return (*route, route[0])


def validate_closed_route(
    route: Sequence[int], n_cities: int, start_index: int = 0
) -> None:
    """Validate a displayed or exported tour with its repeated start/end."""
    if len(route) != n_cities + 1:
        raise ValueError("Closed route must contain N + 1 city indices")
    if route[-1] != route[0]:
        raise ValueError("Closed route must return to the starting city")
    validate_route(route[:-1], n_cities, start_index)


def tour_length(
    route: Sequence[int], distance_matrix: Sequence[Sequence[float]]
) -> float:
    """Return total tour distance, INCLUDING the edge from last to first.

    The input ``route`` must be a permutation, not an explicitly closed list.
    """
    n_cities = len(distance_matrix)
    validate_route(route, n_cities)
    if any(len(row) != n_cities for row in distance_matrix):
        raise ValueError("Distance matrix must be square")
    return math.fsum(
        distance_matrix[route[i]][route[(i + 1) % n_cities]]
        for i in range(n_cities)
    )


def route_city_names(
    route: Sequence[int], cities: Sequence[City]
) -> list[str]:
    """Convert a permutation to city names, including the return to start."""
    closed = close_route(route, len(cities))
    return [cities[index].name for index in closed]


def export_route_csv(
    route: Sequence[int], cities: Sequence[City], output_path: str | Path
) -> Path:
    """Write a closed tour as CSV, one city visit per row, including return."""
    names = route_city_names(route, cities)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Step", "City"])
        writer.writerows(enumerate(names, start=1))
    return destination
