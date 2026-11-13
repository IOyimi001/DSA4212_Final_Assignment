"""Run the selected BO and CMA-ES comparisons and save each completed run."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import pdist

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.benchmarks import BENCHMARKS
from src.bo import BOSettings, run_bo
from src.cma_es import CMASettings, make_cma_start, run_cma_es
from src.measurements import measure_candidate
from src.results import load_run, save_run


# ----- Experiment settings -----

benchmarks = ("shifted_sphere", "six_hump_camel")
# Each condition specifies the error family, noise level and BO signal-variance caps.
high_gaussian = (("gaussian", "high", (100, 20)),)
remaining_conditions = (
    ("gaussian", "low", (100,)),
    ("student_t", "high", (100,)),
    ("student_t", "low", (100,)),
    ("gaussian", "zero", (100,)),  # One shared control with zero measurement noise.
)
measurement_budget = 720            # Both 360 and 720 are complete updates at every r below.
repeat_counts = (1, 2, 3, 4, 5, 6, 10, 12)
replicate_ids = range(1, 21)        # Matched replicates 001–020; reuse completed runs.
master_seed = 4212
results_dir = project_root / "results"

bo_settings = BOSettings()
cma_settings = CMASettings()
n_initial_bo = 6

# SD of an individual reading, in the original loss units.
noise_levels = {
    "shifted_sphere": {"zero": 0.0, "low": 0.031905, "high": 0.127620},
    "six_hump_camel": {"zero": 0.0, "low": 0.229783, "high": 0.919131},
}


# ----- Paired starts and reproducible seeds -----

def seed_pair(replicate, method_id, repeats):
    """A key depends on the run identity, so changing loop order preserves seeds."""
    key = np.random.SeedSequence([master_seed, replicate, method_id, repeats])
    return tuple(int(seed) for seed in key.generate_state(2))


def prepare_start(benchmark, method, start_seed, first_noise_seed, family, noise_sd):
    problem = BENCHMARKS[benchmark]
    rng = np.random.default_rng(start_seed)
    if method == "cma_es":
        center, points = make_cma_start(benchmark, rng, cma_settings)
        start = {"initial_center": center}
    else:
        lower, upper = np.asarray(problem.bounds).T
        unit_points = rng.uniform(size=(n_initial_bo, len(lower)))
        while np.any(pdist(unit_points) <= bo_settings.duplicate_tolerance):
            unit_points = rng.uniform(size=unit_points.shape)
        points = lower + unit_points * (upper - lower)
        start = {}

    first_noise_rng = np.random.default_rng(first_noise_seed)
    first_readings = []
    for x in points:
        _, loss = measure_candidate(problem.objective, x, readings_per_candidate=1,
                                    noise_family=family, noise_sd=noise_sd, rng=first_noise_rng)
        first_readings.append(loss)
    return dict(start, initial_points=points, first_readings=first_readings)


# ----- Completed-run checks -----

def check_run(result, budget, repeats):
    history = result.history
    if history["readings"].shape != (budget // repeats, repeats):
        raise ValueError("Unexpected number of candidates or readings per candidate")
    if history["measurement_count"][-1] != budget or history["update_count"][-1] != budget:
        raise ValueError("Final candidate and recommendation must reach the budget")
    if result.settings["optimizer"] == "cma_es":
        per_generation = cma_settings.population_size * repeats
        expected = np.arange(per_generation, budget + 1, per_generation)
        np.testing.assert_array_equal(history["update_count"], expected)


# ----- Run the selected comparisons -----

def run_comparison(budget, output_dir, counts=None, conditions=high_gaussian):
    if counts is None:
        counts = repeat_counts
    for family, level, caps in conditions:
        for benchmark in benchmarks:
            run_benchmark(benchmark, budget, output_dir, counts, family, level, caps)


def run_benchmark(benchmark, budget, output_dir, counts, family, noise_level, bo_caps):
    noise_sd = noise_levels[benchmark][noise_level]
    condition = "noise_free" if noise_level == "zero" else f"{family}_{noise_level}"
    relative_group = Path(f"budget_{budget}") / benchmark / condition
    group_dir = Path(output_dir) / relative_group

    for r in counts:
        if r < 1 or budget < r * n_initial_bo or budget % (r * cma_settings.population_size):
            raise ValueError(f"Budget {budget} cannot cover the BO start and whole CMA generations at r={r}")

    print(f"Benchmark: {benchmark}, budget {budget}, {condition}", flush=True)
    experiments = [("cma_es", 1, run_cma_es, cma_settings, group_dir)]
    for cap in bo_caps:
        settings = replace(bo_settings, signal_variance_bounds=(bo_settings.signal_variance_bounds[0], cap))
        # Retain the original cap-20 folder convention at every budget.
        cap_dir = group_dir if cap == 20 else Path(output_dir) / f"bo_cap_{cap:g}" / relative_group
        experiments.append(("bo", 2, run_bo, settings, cap_dir))

    for replicate in replicate_ids:
        for method, method_id, run, settings, destination in experiments:
            start_seed, first_noise_seed = seed_pair(replicate, method_id, repeats=0)
            start = prepare_start(benchmark, method, start_seed, first_noise_seed, family, noise_sd)
            for r in counts:
                search_seed, noise_seed = seed_pair(replicate, method_id, repeats=r)
                run_dir = destination / f"{method}_r{r}" / f"seed_{replicate:03d}"
                labels = dict(replicate_id=replicate, master_seed=master_seed,
                              start_seed=start_seed, first_noise_seed=first_noise_seed,
                              noise_level=noise_level)
                if run_dir.exists():
                    saved = load_run(run_dir)
                    # JSON represents tuple bounds as lists.
                    options = {k: list(v) if isinstance(v, tuple) else v
                               for k, v in asdict(settings).items()}
                    expected = dict(labels, optimizer=method, benchmark=benchmark,
                                    measurement_budget=budget, readings_per_candidate=r,
                                    noise_family=family, noise_sd=noise_sd, search_seed=search_seed,
                                    noise_seed=noise_seed, optimizer_settings=options)
                    if any(saved.settings.get(k) != v for k, v in expected.items()):
                        raise ValueError(f"Existing run has different settings: {run_dir}")
                    for key, value in start.items():
                        np.testing.assert_array_equal(saved.settings[key], value)
                    check_run(saved, budget, r)
                    print(f"Already complete: {run_dir}", flush=True)
                    continue

                label = f"BO cap {settings.signal_variance_bounds[1]:g}" if method == "bo" else "CMA-ES"
                print(f"Starting {label}, r={r}, replicate {replicate}", flush=True)
                result = run(benchmark, measurement_budget=budget, readings_per_candidate=r,
                             noise_family=family, noise_sd=noise_sd, search_seed=search_seed,
                             noise_seed=noise_seed, settings=settings, **start)
                result.settings.update(labels)
                check_run(result, budget, r)
                save_run(run_dir, result)
                print(f"Saved in {result.settings['elapsed_seconds']:.1f} s: {run_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=measurement_budget)
    parser.add_argument("--repeats", type=int, nargs="+", default=repeat_counts)
    noise_group = parser.add_mutually_exclusive_group()
    noise_group.add_argument("--remaining-noise", action="store_true",
                            help="Run low Gaussian, both Student-t levels and the noise-free control at BO cap 100.")
    noise_group.add_argument("--all-noise", action="store_true",
                            help="Run all five noise conditions with CMA-ES and BO at cap 100.")
    args = parser.parse_args()
    conditions = remaining_conditions if args.remaining_noise else high_gaussian
    if args.all_noise:
        conditions = (("gaussian", "high", (100,)),) + remaining_conditions
    run_comparison(args.budget, results_dir, args.repeats, conditions)
