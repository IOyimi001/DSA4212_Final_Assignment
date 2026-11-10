"""Noise-free objectives in the original benchmark coordinates."""

from collections.abc import Callable
from dataclasses import dataclass


# ----- Objective functions -----

def shifted_sphere(x):
    """Return the shifted-sphere loss at the point (x1, x2)."""
    x1, x2 = x
    return (x1 - 0.4)**2 + (x2 + 0.3)**2


def six_hump_camel(x):
    """Return the six-hump camel loss at the point (x1, x2)."""
    x1, x2 = x
    return (4 - 2.1 * x1**2 + x1**4 / 3) * x1**2 + x1 * x2 + 4 * (x2**2 - 1) * x2**2


# ----- Domains and reference minima -----

@dataclass(frozen=True)
class Benchmark:
    """Bounds are (lower, upper) pairs, one per coordinate."""

    objective: Callable
    bounds: tuple[tuple[float, float], ...]
    minimizers: tuple[tuple[float, float], ...]
    minimum_loss: float


BENCHMARKS = {
    "shifted_sphere": Benchmark(
        objective=shifted_sphere,
        bounds=((-1.0, 1.0), (-1.0, 1.0)),
        minimizers=((0.4, -0.3),),
        minimum_loss=0.0,
    ),
    "six_hump_camel": Benchmark(
        objective=six_hump_camel,
        bounds=((-3.0, 3.0), (-2.0, 2.0)),
        minimizers=((0.0898420137, -0.7126564033), (-0.0898420137, 0.7126564033)),
        minimum_loss=-1.031628453489877,
    ),
}
