"""Sequential Bayesian optimization with fixed measurement repeats."""

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist
from scipy.special import ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

from .benchmarks import BENCHMARKS
from .measurements import measure_candidate
from .results import RunResult, allocate_history


# ----- GP and acquisition settings -----

@dataclass(frozen=True)
class BOSettings:
    initial_length_scale: float = 0.15
    length_scale_bounds: tuple[float, float] = (0.02, 2.0)
    initial_signal_variance: float = 1.0
    signal_variance_bounds: tuple[float, float] = (0.05, 20.0)
    search_starts: int = 10
    duplicate_tolerance: float = 1e-4
    jitter: float = 1e-10


def fit_gp(X_unit, mean_loss, noise_sd, readings_per_candidate, settings):
    """Fit in normalized coordinates. Predictions are in standardized loss units."""
    loss_center = float(np.mean(mean_loss))
    loss_scale = float(np.std(mean_loss)) or 1.0  # Constant observed losses.
    targets = (np.asarray(mean_loss) - loss_center) / loss_scale
    noise_variance = (noise_sd / loss_scale)**2 / readings_per_candidate

    kernel = ConstantKernel(settings.initial_signal_variance, settings.signal_variance_bounds)
    kernel *= Matern(settings.initial_length_scale, settings.length_scale_bounds, nu=2.5)
    gp = GaussianProcessRegressor(kernel=kernel, alpha=noise_variance + settings.jitter,
                                  normalize_y=False)
    gp.fit(X_unit, targets)
    return gp, loss_center, loss_scale


# ----- Search the normalized box -----

def expected_improvement(gp, X_unit, reference):
    """Expected improvement in the latent loss for a minimization problem."""
    mean, sd = gp.predict(X_unit, return_std=True)
    gain = reference - mean
    ei = np.maximum(gain, 0.0)
    uncertain = sd > 0
    z = gain[uncertain] / sd[uncertain]
    density = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    ei[uncertain] = gain[uncertain] * ndtr(z) + sd[uncertain] * density
    return np.maximum(ei, 0.0)


def search_box(score, starts, visited=None, tolerance=0.0):
    """Maximize a vectorized score, keeping the starts as fallback candidates."""
    bounds = [(0.0, 1.0)] * starts.shape[1]
    corners = [[0, 0], [0, 1], [1, 0], [1, 1]]
    candidates = [*corners, *starts]
    for start in starts:
        fit = minimize(lambda x: -score(x[None, :])[0], start,
                       method="L-BFGS-B", bounds=bounds)
        if fit.success and np.all(np.isfinite(fit.x)):
            candidates.append(fit.x)

    candidates = np.asarray(candidates)
    if visited is not None:
        distance = cdist(candidates, visited).min(axis=1)
        candidates = candidates[distance > tolerance]
    if not len(candidates):
        raise ValueError("No eligible candidate found in the acquisition search")
    return candidates[np.argmax(score(candidates))]


def choose_next_point(gp, X_unit, reference, rng, settings):
    starts = rng.uniform(size=(settings.search_starts, X_unit.shape[1]))
    return search_box(lambda X: expected_improvement(gp, X, reference),
                      starts, visited=X_unit, tolerance=settings.duplicate_tolerance)


def recommend_points(gp, points, lower, upper, mean_loss, predicted, rng, settings):
    """Return the three recommendations in the benchmark's original coordinates."""
    best_measured = points[np.argmin(mean_loss)]
    best_visited = points[np.argmin(predicted)]
    starts = rng.uniform(size=(settings.search_starts, len(lower)))
    # Include the best visited point so it is always eligible for rule 3.
    starts[0] = (best_visited - lower) / (upper - lower)
    best_unit = search_box(lambda X: -gp.predict(X), starts)
    best_domain = lower + best_unit * (upper - lower)
    return np.array([best_measured, best_visited, best_domain])


# ----- One complete BO run -----

def run_bo(
    benchmark, *, measurement_budget, readings_per_candidate, noise_family, noise_sd,
    initial_points, search_seed, noise_seed, first_readings=None, settings=BOSettings(),
) -> RunResult:
    """Start from explicit physical coordinates. Seeds control search and new noise."""
    started = perf_counter()
    problem = BENCHMARKS[benchmark]
    lower, upper = np.asarray(problem.bounds).T
    initial_points = np.asarray(initial_points, dtype=float)
    n_initial = len(initial_points)
    if initial_points.shape != (n_initial, len(lower)) or not n_initial:
        raise ValueError("initial_points must contain one or more coordinate pairs")
    if not np.all((lower <= initial_points) & (initial_points <= upper)):
        raise ValueError("Initial points must lie in the benchmark domain")
    if settings.search_starts < 1 or settings.duplicate_tolerance < 0:
        raise ValueError("Use at least one search start and a non-negative tolerance")
    if np.any(pdist((initial_points - lower) / (upper - lower)) <= settings.duplicate_tolerance):
        raise ValueError("Initial points must satisfy the BO duplicate tolerance")
    if first_readings is not None and np.shape(first_readings) != (n_initial,):
        raise ValueError("Supply one first reading per initial location")
    r = readings_per_candidate
    if r < 1:
        raise ValueError("readings_per_candidate must be positive")
    counts = np.arange(n_initial * r, measurement_budget + 1, r)
    history = allocate_history(measurement_budget, r, len(lower), counts)
    for field in ("loss_center", "loss_scale", "length_scale", "signal_variance"):
        history[field] = np.empty(len(counts))

    search_rng, recommendation_rng = np.random.default_rng(search_seed).spawn(2)
    noise_rng = np.random.default_rng(noise_seed)
    points = history["points"]
    points[:n_initial] = initial_points
    for i in range(len(points)):
        shared = first_readings[i] if first_readings is not None and i < n_initial else None
        history["readings"][i], history["mean_loss"][i] = measure_candidate(
            problem.objective, points[i], readings_per_candidate=r, noise_family=noise_family,
            noise_sd=noise_sd, rng=noise_rng, first_reading=shared,
        )
        n = i + 1
        if n < n_initial:
            continue

        X_unit = (points[:n] - lower) / (upper - lower)
        losses = history["mean_loss"][:n]
        gp, center, scale = fit_gp(X_unit, losses, noise_sd, r, settings)
        predicted = gp.predict(X_unit)
        update = n - n_initial
        history["loss_center"][update] = center
        history["loss_scale"][update] = scale
        history["length_scale"][update] = gp.kernel_.k2.length_scale
        history["signal_variance"][update] = gp.kernel_.k1.constant_value
        history["recommendations"][update] = recommend_points(
            gp, points[:n], lower, upper, losses, predicted, recommendation_rng, settings,
        )

        if n < len(points):
            next_unit = choose_next_point(gp, X_unit, predicted.min(), search_rng, settings)
            points[n] = lower + next_unit * (upper - lower)

    metadata = {
        "optimizer": "bo",
        "benchmark": benchmark,
        "measurement_budget": int(measurement_budget),
        "readings_per_candidate": int(r),
        "noise_family": noise_family,
        "noise_sd": float(noise_sd),
        "search_seed": int(search_seed),
        "noise_seed": int(noise_seed),
        "initial_points": initial_points.tolist(),
        "first_readings": None if first_readings is None else np.asarray(first_readings).tolist(),
        "optimizer_settings": {
            **asdict(settings),
            "length_scale_bounds": list(settings.length_scale_bounds),
            "signal_variance_bounds": list(settings.signal_variance_bounds),
        },
        "recommendation_rules": ["best_measured", "best_visited_gp_mean", "best_domain_gp_mean"],
        "elapsed_seconds": perf_counter() - started,
    }
    return RunResult(metadata, history)
