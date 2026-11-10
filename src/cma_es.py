"""Fixed-budget CMA-ES with whole-candidate rejection at the box boundary."""

from dataclasses import asdict, dataclass
from time import perf_counter

import cma
import numpy as np

from .benchmarks import BENCHMARKS
from .measurements import measure_candidate
from .results import RunResult, allocate_history


# ----- Initial centre and population -----

@dataclass(frozen=True)
class CMASettings:
    population_size: int = 6
    initial_step_fraction: float = 0.3  # Fraction of each coordinate's box width.

    def __post_init__(self):
        if self.population_size < 3:
            raise ValueError("Use at least three candidates per generation")
        if not np.isfinite(self.initial_step_fraction) or self.initial_step_fraction <= 0:
            raise ValueError("Initial step fraction must be positive and finite")


def make_cma_start(benchmark, rng, settings=CMASettings()):
    """Draw one centre and a feasible first population to share across repeat counts."""
    lower, upper = np.asarray(BENCHMARKS[benchmark].bounds).T
    center = rng.uniform(lower, upper)
    step = settings.initial_step_fraction * (upper - lower)
    points = []
    while len(points) < settings.population_size:
        x = center + step * rng.standard_normal(len(center))
        if np.all((lower <= x) & (x <= upper)):
            points.append(x)
    return center, np.asarray(points)


def sample_population(strategy):
    """Redraw only infeasible members, using the current generation's Gaussian."""
    points = strategy.ask()
    for i, x in enumerate(points):
        while not np.all((0 <= x) & (x <= 1)):
            x = strategy.ask(1)[0]
        points[i] = x
    return points


# ----- One complete CMA-ES run -----

def run_cma_es(
    benchmark, *, measurement_budget, readings_per_candidate, noise_family, noise_sd,
    initial_center, initial_points, search_seed, noise_seed, first_readings=None,
    settings=CMASettings(),
) -> RunResult:
    """Start from the supplied physical coordinates. Record one update per generation."""
    started = perf_counter()
    problem = BENCHMARKS[benchmark]
    lower, upper = np.asarray(problem.bounds).T
    width = upper - lower
    initial_center = np.asarray(initial_center, dtype=float)
    initial_points = np.asarray(initial_points, dtype=float)
    population_size = settings.population_size
    if initial_center.shape != lower.shape or initial_points.shape != (population_size, len(lower)):
        raise ValueError("Supply one centre and a complete initial population")
    if not np.all((lower <= initial_center) & (initial_center <= upper)):
        raise ValueError("Initial centre must lie in the benchmark domain")
    if not np.all((lower <= initial_points) & (initial_points <= upper)):
        raise ValueError("Initial population must lie in the benchmark domain")
    if first_readings is not None and np.shape(first_readings) != (population_size,):
        raise ValueError("Supply one first reading per initial candidate")

    r = readings_per_candidate
    generation_cost = population_size * r
    if generation_cost <= 0 or measurement_budget % generation_cost:
        raise ValueError("Budget must pay for a whole number of complete CMA-ES generations")
    counts = np.arange(generation_cost, measurement_budget + 1, generation_cost)
    history = allocate_history(measurement_budget, r, len(lower), counts)
    history["generation"] = np.repeat(np.arange(1, len(counts) + 1), population_size)

    search_rng = np.random.default_rng(search_seed)
    noise_rng = np.random.default_rng(noise_seed)
    strategy = cma.CMAEvolutionStrategy(
        (initial_center - lower) / width, settings.initial_step_fraction,
        {"popsize": population_size, "randn": lambda *shape: search_rng.standard_normal(shape),
         "verbose": -9, "verb_log": 0},
    )
    points = history["points"]
    for update in range(len(counts)):
        start = update * population_size
        end = start + population_size
        if update == 0:
            # Open pycma's first ask/tell cycle; the paired start supplies the actual candidates.
            strategy.ask()
            population = (initial_points - lower) / width
            points[start:end] = initial_points
        else:
            population = sample_population(strategy)
            points[start:end] = lower + np.asarray(population) * width

        for j in range(population_size):
            i = start + j
            shared = first_readings[j] if update == 0 and first_readings is not None else None
            history["readings"][i], history["mean_loss"][i] = measure_candidate(
                problem.objective, points[i], readings_per_candidate=r, noise_family=noise_family,
                noise_sd=noise_sd, rng=noise_rng, first_reading=shared,
            )

        losses = history["mean_loss"][start:end]
        # The supplied feasible first population already has the intended step lengths.
        strategy.tell(population, losses, check_points=False)
        best_overall = points[np.argmin(history["mean_loss"][:end])]
        best_recent = points[start + np.argmin(losses)]
        history["recommendations"][update] = [best_overall, best_recent, lower + strategy.mean * width]

    metadata = {
        "optimizer": "cma_es",
        "benchmark": benchmark,
        "measurement_budget": int(measurement_budget),
        "readings_per_candidate": int(r),
        "noise_family": noise_family,
        "noise_sd": float(noise_sd),
        "search_seed": int(search_seed),
        "noise_seed": int(noise_seed),
        "initial_center": initial_center.tolist(),
        "initial_points": initial_points.tolist(),
        "first_readings": None if first_readings is None else np.asarray(first_readings).tolist(),
        "optimizer_settings": asdict(settings),
        "recommendation_rules": ["best_measured", "best_in_generation", "updated_center"],
        "elapsed_seconds": perf_counter() - started,
    }
    return RunResult(metadata, history)
