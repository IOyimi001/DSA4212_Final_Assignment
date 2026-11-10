"""Compare final BO recommendations on the same saved camel observations."""

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.benchmarks import BENCHMARKS
from src.bo import BOSettings, fit_gp, recommend_points
from src.results import load_run


# ----- Fixed-history comparison -----

def compare_final_caps():
    """Return one row per repeat count, seed, and cap. Regrets use original loss units."""
    benchmark = "six_hump_camel"
    problem = BENCHMARKS[benchmark]
    group = project_root / "results" / "bo_cap_100" / "budget_180" / benchmark / "gaussian_high"
    lower, upper = np.asarray(problem.bounds).T
    rows = []

    for r in (1, 2, 3, 5):
        for seed in range(1, 21):
            run = load_run(group / f"bo_r{r}" / f"seed_{seed:03d}")
            h, s = run.history, run.settings
            assert s["benchmark"] == benchmark and s["replicate_id"] == seed
            assert s["readings_per_candidate"] == r and h["update_count"][-1] == 180
            assert s["optimizer_settings"]["signal_variance_bounds"][1] == 100
            points, losses = h["points"], h["mean_loss"]
            X_unit = (points - lower) / (upper - lower)

            for cap in (20, 100, 400):
                if cap == 100:
                    recommendations = h["recommendations"][-1]
                    signal_variance = h["signal_variance"][-1]
                    optimizer_warning = None  # Original fits saved parameters and recommendations.
                else:
                    options = s["optimizer_settings"].copy()
                    options["signal_variance_bounds"] = (options["signal_variance_bounds"][0], cap)
                    settings = BOSettings(**options)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", ConvergenceWarning)
                        gp, _, _ = fit_gp(X_unit, losses, s["noise_sd"], r, settings)
                    optimizer_warning = any("lbfgs failed" in str(w.message).lower() for w in caught)
                    signal_variance = gp.kernel_.k1.constant_value

                    # Replay the starts used to find the final whole-domain recommendation.
                    rng = np.random.default_rng(s["search_seed"]).spawn(2)[1]
                    previous_updates = len(h["update_count"]) - 1
                    rng.uniform(size=(previous_updates, settings.search_starts, X_unit.shape[1]))
                    recommendations = recommend_points(
                        gp, points, lower, upper, losses, gp.predict(X_unit), rng, settings,
                    )

                regret = problem.objective(recommendations.T) - problem.minimum_loss
                rows.append({"r": r, "seed": seed, "cap": cap, "visited_regret": regret[1],
                             "domain_regret": regret[2], "signal_variance": signal_variance,
                             "at_upper_bound": np.isclose(np.log(signal_variance), np.log(cap)),
                             "optimizer_warning": optimizer_warning})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    results = compare_final_caps()
    print("Median final simple regret for the lowest GP mean over the box")
    print(results.pivot_table(index="r", columns="cap", values="domain_regret", aggfunc="median")
          .to_string(float_format="{:.5f}".format))
