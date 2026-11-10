"""Replay saved BO runs with a higher signal-variance bound."""

from pathlib import Path
import sys

import numpy as np

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.bo import BOSettings, run_bo
from src.results import load_run, save_run


# ----- Experiment settings -----

relative_group = Path("budget_180/shifted_sphere/gaussian_high")
baseline_dir = project_root / "results" / relative_group
upper_bound = 100
output_dir = project_root / "results" / f"bo_cap_{upper_bound}" / relative_group
repeat_counts = (1, 2, 3, 5)


def replay(seed, r):
    slot = Path(f"bo_r{r}") / f"seed_{seed:03d}"
    baseline = load_run(baseline_dir / slot)
    original = baseline.settings
    options = original["optimizer_settings"].copy()
    options["signal_variance_bounds"] = [options["signal_variance_bounds"][0], upper_bound]
    expected = dict(original, optimizer_settings=options)
    expected.pop("elapsed_seconds")
    target = output_dir / slot

    if target.exists():
        result = load_run(target)
    else:
        result = run_bo(
            original["benchmark"], measurement_budget=original["measurement_budget"],
            readings_per_candidate=r, noise_family=original["noise_family"], noise_sd=original["noise_sd"],
            initial_points=original["initial_points"], first_readings=original["first_readings"],
            search_seed=original["search_seed"], noise_seed=original["noise_seed"], settings=BOSettings(**options),
        )
        for name in ("replicate_id", "master_seed", "start_seed", "first_noise_seed", "noise_level"):
            result.settings[name] = original[name]

    assert {k: v for k, v in result.settings.items() if k != "elapsed_seconds"} == expected
    n = len(original["initial_points"])
    np.testing.assert_array_equal(result.history["readings"][:n], baseline.history["readings"][:n])
    np.testing.assert_array_equal(result.history["update_count"], baseline.history["update_count"])
    assert result.history["readings"].size == original["measurement_budget"]
    if not target.exists():
        save_run(target, result)


if __name__ == "__main__":
    # Optional positional IDs allow independent subsets to run in parallel.
    seeds = [int(s) for s in sys.argv[1:]] if sys.argv[1:] else range(1, 21)
    for seed in seeds:
        for r in repeat_counts:
            replay(seed, r)
        print(f"Completed replicate {seed:03d}", flush=True)
