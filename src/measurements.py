"""Noisy readings of a single candidate, shared by BO and CMA-ES."""

from collections.abc import Callable

import numpy as np


# ----- Candidate measurements -----

def measure_candidate(
    objective: Callable,
    x,
    *,
    readings_per_candidate: int,
    noise_family: str,
    noise_sd: float,
    rng: np.random.Generator,
    first_reading: float | None = None,
) -> tuple[np.ndarray, float]:
    """Return all readings and their mean, including any supplied first reading.

    noise_sd is the SD of one reading for either "gaussian" or "student_t"
    noise. Set it to zero for the noise-free control.
    """
    if readings_per_candidate < 1:
        raise ValueError("readings_per_candidate must be at least 1")
    if not np.isfinite(noise_sd) or noise_sd < 0:
        raise ValueError("noise_sd must be finite and non-negative")
    if noise_family not in ("gaussian", "student_t"):
        raise ValueError("noise_family must be 'gaussian' or 'student_t'")

    readings = np.empty(readings_per_candidate)
    start = 0
    if first_reading is not None:
        readings[0] = first_reading
        start = 1

    n_new = readings_per_candidate - start
    if n_new > 0:
        readings[start:] = objective(x)
        if noise_sd > 0:
            if noise_family == "gaussian":
                errors = rng.normal(0.0, noise_sd, size=n_new)
            else:
                # A standard t with five degrees of freedom has variance 5/3.
                errors = noise_sd * np.sqrt(3 / 5) * rng.standard_t(df=5, size=n_new)
            readings[start:] += errors

    return readings, float(readings.mean())
