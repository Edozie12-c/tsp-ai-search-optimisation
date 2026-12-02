"""Reproducible simulated annealing for the symmetric Euclidean TSP.

This module reuses the tested permutation representation and objective function
from :mod:`src.tsp`. The first city remains fixed at index 0. A 2-opt proposal
reverses a consecutive sequence; swap exchanges two non-starting cities.

Every initial tour and every proposed tour is evaluated with ``tour_length``.
The ``max_evaluations`` argument sets a candidate objective-evaluation budget
that can be matched to a future genetic algorithm's evaluation count.

The source records a best-so-far trajectory and never claims global optimality.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Literal, Sequence

from src.tsp import tour_length, validate_route


Neighbourhood = Literal["2opt", "swap"]


@dataclass(frozen=True)
class AnnealingConfig:
    """Control a fixed-budget simulated annealing run.

    Geometric cooling interpolates between ``initial_temperature`` and
    ``final_temperature`` over the prescribed number of proposals.
    """

    max_evaluations: int = 12_000
    initial_temperature: float = 80.0
    final_temperature: float = 0.05
    neighbourhood: Neighbourhood = "2opt"
    trace_interval: int = 100

    def __post_init__(self) -> None:
        """Reject configuration values that invalidate an experiment."""
        if (
            isinstance(self.max_evaluations, bool)
            or not isinstance(self.max_evaluations, int)
            or self.max_evaluations < 3
        ):
            raise ValueError("max_evaluations must be an integer >= 3")
        for name, value in (
            ("initial_temperature", self.initial_temperature),
            ("final_temperature", self.final_temperature),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be finite and positive")
            if value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.final_temperature > self.initial_temperature:
            raise ValueError("final_temperature must not exceed initial")
        if self.neighbourhood not in ("2opt", "swap"):
            raise ValueError("neighbourhood must be '2opt' or 'swap'")
        if (
            isinstance(self.trace_interval, bool)
            or not isinstance(self.trace_interval, int)
            or self.trace_interval < 1
        ):
            raise ValueError("trace_interval must be a positive integer")

    @property
    def cooling_factor(self) -> float:
        """Multiplicative temperature factor for each proposal step."""
        return (
            self.final_temperature / self.initial_temperature
        ) ** (1.0 / (self.max_evaluations - 2))


@dataclass(frozen=True)
class TracePoint:
    """One sampled observation in the annealing search trajectory."""

    evaluations: int
    temperature: float
    current_distance: float
    best_distance: float


@dataclass(frozen=True)
class AnnealingResult:
    """Complete result of one seeded run, including best-so-far history."""

    seed: int | None
    best_route: tuple[int, ...]
    best_distance: float
    initial_distance: float
    final_distance: float
    evaluations: int
    proposals_accepted: int
    uphill_moves_accepted: int
    elapsed_seconds: float
    history: tuple[TracePoint, ...]

    @property
    def acceptance_rate(self) -> float:
        """Fraction of proposed solutions accepted (initial excluded)."""
        return self.proposals_accepted / (self.evaluations - 1)


def _check_matrix(distances: Sequence[Sequence[float]]) -> int:
    """Check square, symmetric, finite and nonnegative input distances."""
    n_cities = len(distances)
    if n_cities < 3:
        raise ValueError("Simulated annealing requires at least three cities")
    for i, row in enumerate(distances):
        if len(row) != n_cities:
            raise ValueError("Distance matrix must be square")
        for j, distance in enumerate(row):
            if not isinstance(distance, (int, float)):
                raise ValueError("Distances must be numeric")
            if not math.isfinite(distance) or distance < 0:
                raise ValueError("Distances must be finite and nonnegative")
            if i == j and not math.isclose(distance, 0, abs_tol=1e-10):
                raise ValueError("Distance matrix diagonal must be zero")
            if j < i and not math.isclose(
                distance, distances[j][i], rel_tol=1e-10, abs_tol=1e-10
            ):
                raise ValueError("Distance matrix must be symmetric")
    return n_cities


def propose_neighbor(
    route: Sequence[int], rng: random.Random, neighbourhood: Neighbourhood
) -> tuple[int, ...]:
    """Create a valid move while keeping the starting city fixed at zero.

    ``2opt`` reverses the inclusive slice between two positions; ``swap``
    exchanges two positions. Neither operator changes the number of cities.
    A supplied route should already be validated by the calling algorithm.
    """
    n_cities = len(route)
    if n_cities < 3:
        raise ValueError("At least three cities are needed for a neighbour")
    if neighbourhood not in ("2opt", "swap"):
        raise ValueError("Unsupported neighbourhood operator")
    i, j = sorted(rng.sample(range(1, n_cities), 2))
    neighbour = list(route)
    if neighbourhood == "2opt":
        neighbour[i : j + 1] = reversed(neighbour[i : j + 1])
    else:
        neighbour[i], neighbour[j] = neighbour[j], neighbour[i]
    return tuple(neighbour)


def acceptance_probability(delta: float, temperature: float) -> float:
    """Return Metropolis probability of accepting an objective increase.

    Non-worsening moves always have probability 1. The input must have a
    strictly positive, finite temperature.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not math.isfinite(delta):
        raise ValueError("delta must be finite")
    return 1.0 if delta <= 0 else math.exp(-delta / temperature)


def simulated_annealing(
    distances: Sequence[Sequence[float]],
    config: AnnealingConfig,
    seed: int | None,
    initial_route: Sequence[int] | None = None,
) -> AnnealingResult:
    """Find a short closed tour without promising an optimal solution.

    The first objective evaluation is the initial tour. Each subsequent
    proposal uses exactly one additional objective evaluation. The RNG is
    local to this invocation, so equal seeds reproduce equal search paths.

    Args:
        distances: Symmetric, square matrix in common distance units.
        config: Fixed budget, temperatures, operator and history interval.
        seed: Integer random seed (recorded for reproducibility).
        initial_route: Optional fixed-start permutation; otherwise shuffle.

    Returns:
        AnnealingResult containing the best valid tour and sampled trace.
    """
    n_cities = _check_matrix(distances)
    if not isinstance(config, AnnealingConfig):
        raise TypeError("config must be an AnnealingConfig")
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int)
    ):
        raise ValueError("seed must be an integer or None")

    if initial_route is not None:
        validate_route(initial_route, n_cities)

    begin = time.perf_counter()
    rng = random.Random(seed)
    if initial_route is None:
        positions = list(range(1, n_cities))
        rng.shuffle(positions)
        current_route = (0, *positions)
    else:
        current_route = tuple(initial_route)

    current_distance = tour_length(current_route, distances)
    initial_distance = current_distance
    best_route = current_route
    best_distance = current_distance
    accepted = 0
    uphill_accepted = 0
    history = [
        TracePoint(
            evaluations=1,
            temperature=float(config.initial_temperature),
            current_distance=current_distance,
            best_distance=best_distance,
        )
    ]

    ratio = config.final_temperature / config.initial_temperature
    for evaluation in range(2, config.max_evaluations + 1):
        fraction = (evaluation - 2) / (config.max_evaluations - 2)
        temperature = config.initial_temperature * ratio**fraction
        candidate_route = propose_neighbor(
            current_route, rng, config.neighbourhood
        )
        candidate_distance = tour_length(candidate_route, distances)
        delta = candidate_distance - current_distance
        if rng.random() < acceptance_probability(delta, temperature):
            current_route = candidate_route
            current_distance = candidate_distance
            accepted += 1
            if delta > 0:
                uphill_accepted += 1
            if current_distance < best_distance:
                best_distance = current_distance
                best_route = current_route

        if (
            evaluation % config.trace_interval == 0
            or evaluation == config.max_evaluations
        ):
            history.append(
                TracePoint(
                    evaluations=evaluation,
                    temperature=temperature,
                    current_distance=current_distance,
                    best_distance=best_distance,
                )
            )

    elapsed_seconds = time.perf_counter() - begin
    # Final sanity check: best route satisfies every city visit constraint.
    validate_route(best_route, n_cities)
    return AnnealingResult(
        seed=seed,
        best_route=tuple(best_route),
        best_distance=best_distance,
        initial_distance=initial_distance,
        final_distance=current_distance,
        evaluations=config.max_evaluations,
        proposals_accepted=accepted,
        uphill_moves_accepted=uphill_accepted,
        elapsed_seconds=elapsed_seconds,
        history=tuple(history),
    )
