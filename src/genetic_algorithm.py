"""Genetic Algorithm for a symmetric Euclidean travelling-salesman problem.

The solver deliberately shares the *same* zero-based, fixed-start permutation
representation, distance matrix and full cyclic objective used by Simulated
Annealing in ``src.tsp``. Index zero remains at the front of every individual;
all other indices occur exactly once. The return edge is counted by
``src.tsp.tour_length`` and appended only for export or display.

Selection: tournament. Recombination: order crossover (OX) on the permutation
excluding index zero. Mutation: inversion or swap of non-starting positions.
Replacement: generational with elitism and exact fitness-evaluation budget.

No optimality guarantee is made. No cached or estimated fitness is counted as
an evaluation: one unit means one actual call to the shared ``tour_length``.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Literal, Sequence

from src.tsp import tour_length, validate_route


MutationOperator = Literal["inversion", "swap"]


@dataclass(frozen=True)
class GeneticConfig:
    """Parameters for a single seeded, fixed-budget Genetic Algorithm run."""

    max_evaluations: int = 12_000
    population_size: int = 100
    tournament_size: int = 3
    elite_count: int = 2
    crossover_rate: float = 0.90
    mutation_rate: float = 0.25
    mutation_operator: MutationOperator = "inversion"
    trace_interval: int = 100

    def __post_init__(self) -> None:
        """Check all settings before any candidate is evaluated."""
        for name in (
            "max_evaluations", "population_size", "tournament_size",
            "elite_count", "trace_interval",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.population_size < 4:
            raise ValueError("population_size must be >= 4")
        if self.max_evaluations < self.population_size:
            raise ValueError("max_evaluations must be >= population_size")
        if not 2 <= self.tournament_size <= self.population_size:
            raise ValueError(
                "tournament_size must be between 2 and population_size"
            )
        if not 0 <= self.elite_count < self.population_size:
            raise ValueError("elite_count must be in [0, population_size)")
        if self.trace_interval < 1:
            raise ValueError("trace_interval must be >= 1")
        for name in ("crossover_rate", "mutation_rate"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if self.mutation_operator not in ("inversion", "swap"):
            raise ValueError("mutation_operator must be 'inversion' or 'swap'")


@dataclass(frozen=True)
class GeneticTracePoint:
    """Best-so-far solution after the indicated fitness evaluation."""

    evaluations: int
    best_distance: float


@dataclass(frozen=True)
class GeneticResult:
    """One seeded run, including a monotonically nonincreasing trace."""

    seed: int | None
    best_route: tuple[int, ...]
    best_distance: float
    initial_best_distance: float
    evaluations: int
    generations: int
    crossover_events: int
    mutation_events: int
    elapsed_seconds: float
    history: tuple[GeneticTracePoint, ...]


@dataclass(frozen=True)
class _Individual:
    """A TSP permutation and its once-computed shared objective value."""

    route: tuple[int, ...]
    length: float


def _check_matrix(distances: Sequence[Sequence[float]]) -> int:
    """Validate a finite, nonnegative, symmetric distance matrix."""
    n = len(distances)
    if n < 3:
        raise ValueError("Genetic Algorithm requires at least three cities")
    for i, row in enumerate(distances):
        if len(row) != n:
            raise ValueError("Distance matrix must be square")
        for j, distance in enumerate(row):
            if (
                isinstance(distance, bool)
                or not isinstance(distance, (float, int))
            ):
                raise ValueError("Distances must be numeric")
            if not math.isfinite(distance) or distance < 0:
                raise ValueError("Distances must be finite and nonnegative")
            if i == j and not math.isclose(distance, 0.0, abs_tol=1e-10):
                raise ValueError("Distance matrix diagonal must be zero")
            if j < i and not math.isclose(
                distance, distances[j][i], rel_tol=1e-10, abs_tol=1e-10
            ):
                raise ValueError("Distance matrix must be symmetric")
    return n


def random_route(n_cities: int, rng: random.Random) -> tuple[int, ...]:
    """Construct a random permutation beginning with fixed city index 0."""
    if (
        isinstance(n_cities, bool)
        or not isinstance(n_cities, int)
        or n_cities < 3
    ):
        raise ValueError("n_cities must be an integer >= 3")
    remaining = list(range(1, n_cities))
    rng.shuffle(remaining)
    return (0, *remaining)


def order_crossover(
    parent_a: Sequence[int],
    parent_b: Sequence[int],
    rng: random.Random,
) -> tuple[int, ...]:
    """Return an order-crossover child with fixed start and no repeated genes.

    Copy an inclusive segment from parent A. Visit parent B cyclically after
    the segment and fill the free positions cyclically with its unused genes.
    The first city is never part of the crossover operation.

    Parent inputs are validated so an accidental malformed candidate cannot
    silently contaminate the evolutionary population.
    """
    if len(parent_a) != len(parent_b):
        raise ValueError("Parents must have equal lengths")
    n = len(parent_a)
    validate_route(parent_a, n)
    validate_route(parent_b, n)

    a, b = parent_a[1:], parent_b[1:]
    width = n - 1
    left, right = sorted(rng.sample(range(width), 2))
    child: list[int | None] = [None] * width
    child[left : right + 1] = a[left : right + 1]
    used = set(a[left : right + 1])

    remaining = [
        gene
        for offset in range(width)
        if (gene := b[(right + 1 + offset) % width]) not in used
    ]
    slots = [
        position
        for offset in range(width)
        if child[position := (right + 1 + offset) % width] is None
    ]
    for position, gene in zip(slots, remaining):
        child[position] = gene

    if any(gene is None for gene in child):
        raise RuntimeError("Order crossover did not fill all city positions")
    offspring = (0, *(int(gene) for gene in child))
    validate_route(offspring, n)
    return offspring


def mutate_route(
    route: Sequence[int],
    rng: random.Random,
    operator: MutationOperator = "inversion",
) -> tuple[int, ...]:
    """Apply permutation-safe inversion or swap, preserving the first city."""
    n = len(route)
    validate_route(route, n)
    if n < 3:
        raise ValueError("Mutation requires at least three cities")
    if operator not in ("inversion", "swap"):
        raise ValueError("Unsupported mutation operator")
    left, right = sorted(rng.sample(range(1, n), 2))
    offspring = list(route)
    if operator == "inversion":
        offspring[left : right + 1] = reversed(offspring[left : right + 1])
    else:
        offspring[left], offspring[right] = offspring[right], offspring[left]
    return tuple(offspring)


def tournament_select(
    population: Sequence[_Individual], size: int, rng: random.Random
) -> tuple[int, ...]:
    """Select the best competitor of a randomly drawn tournament."""
    if not 1 <= size <= len(population):
        raise ValueError("Invalid tournament size")
    indices = rng.sample(range(len(population)), size)
    winner = min(indices, key=lambda index: population[index].length)
    return population[winner].route


def genetic_algorithm(
    distances: Sequence[Sequence[float]],
    config: GeneticConfig,
    seed: int | None,
) -> GeneticResult:
    """Optimise a valid closed tour using an exact objective-evaluation budget.

    Initialisation evaluates ``population_size`` random permutations. Each
    newly created offspring is evaluated exactly once. Elite survivors keep
    their already-computed fitness, so they consume no additional evaluations.

    The last generation may be shorter than population_size if the evaluation
    budget ends mid-generation. The best-ever valid tour is always returned.
    """
    n = _check_matrix(distances)
    if not isinstance(config, GeneticConfig):
        raise TypeError("config must be a GeneticConfig")
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int)
    ):
        raise ValueError("seed must be an integer or None")

    started = time.perf_counter()
    rng = random.Random(seed)
    evaluated = 0
    best_route: tuple[int, ...] | None = None
    best_distance = math.inf
    trace: list[GeneticTracePoint] = []

    def evaluate(route: tuple[int, ...]) -> _Individual:
        """Evaluate and record exactly one shared tour_length invocation."""
        nonlocal evaluated, best_distance, best_route
        distance = tour_length(route, distances)
        evaluated += 1
        if distance < best_distance:
            best_distance = distance
            best_route = route
        if (
            evaluated == 1
            or evaluated % config.trace_interval == 0
            or evaluated == config.max_evaluations
        ):
            trace.append(GeneticTracePoint(evaluated, best_distance))
        return _Individual(route, distance)

    population = [
        evaluate(random_route(n, rng))
        for _ in range(config.population_size)
    ]
    initial_best = best_distance
    crossover_events = 0
    mutation_events = 0
    generations = 0

    while evaluated < config.max_evaluations:
        generations += 1
        survivors = sorted(population, key=lambda item: item.length)[
            : config.elite_count
        ]
        next_generation = list(survivors)
        new_slots = config.population_size - config.elite_count
        slots_to_fill = min(new_slots, config.max_evaluations - evaluated)

        for _ in range(slots_to_fill):
            parent_a = tournament_select(
                population, config.tournament_size, rng
            )
            if rng.random() < config.crossover_rate:
                parent_b = tournament_select(
                    population, config.tournament_size, rng
                )
                child = order_crossover(parent_a, parent_b, rng)
                crossover_events += 1
            else:
                child = parent_a
            if rng.random() < config.mutation_rate:
                child = mutate_route(child, rng, config.mutation_operator)
                mutation_events += 1
            next_generation.append(evaluate(child))

        population = next_generation

    assert best_route is not None
    validate_route(best_route, n)
    return GeneticResult(
        seed=seed,
        best_route=best_route,
        best_distance=best_distance,
        initial_best_distance=initial_best,
        evaluations=evaluated,
        generations=generations,
        crossover_events=crossover_events,
        mutation_events=mutation_events,
        elapsed_seconds=time.perf_counter() - started,
        history=tuple(trace),
    )
