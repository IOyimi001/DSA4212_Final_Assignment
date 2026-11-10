"""Measurement and recommendation histories shared by BO and CMA-ES."""

from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


# ----- Common run record -----

@dataclass
class RunResult:
    settings: dict
    history: dict[str, np.ndarray]


def allocate_history(measurement_budget, readings_per_candidate, dimension, update_counts):
    """Candidate rows and recommendation rows have separate measurement counts."""
    if readings_per_candidate < 1 or measurement_budget < 1:
        raise ValueError("Budget and readings per candidate must be positive")
    n_candidates, remainder = divmod(measurement_budget, readings_per_candidate)
    if remainder:
        raise ValueError("Budget must pay for a whole number of candidates")
    update_counts = np.asarray(update_counts, dtype=int)
    if not len(update_counts) or update_counts[-1] != measurement_budget:
        raise ValueError("Budget must end on a complete optimizer update")

    return {
        "points": np.empty((n_candidates, dimension)),
        "readings": np.empty((n_candidates, readings_per_candidate)),
        "mean_loss": np.empty(n_candidates),
        "measurement_count": readings_per_candidate * np.arange(1, n_candidates + 1),
        "update_count": update_counts,
        # Axes: optimizer update, recommendation rule (1–3), coordinate.
        "recommendations": np.empty((len(update_counts), 3, dimension)),
    }


# ----- Save and load a completed run -----

def save_run(run_dir, result: RunResult):
    """Publish both files together in a new directory, preserving earlier runs."""
    run_dir = Path(run_dir)
    if run_dir.exists():
        raise FileExistsError(run_dir)
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run_dir.parent, prefix=".saving-") as staging:
        staging = Path(staging)
        with (staging / "settings.json").open("w", encoding="utf-8") as f:
            json.dump(result.settings, f, indent=2, allow_nan=False)
            f.write("\n")
        np.savez_compressed(staging / "history.npz", **result.history)
        staging.rename(run_dir)


def load_run(run_dir) -> RunResult:
    """Read the settings and named numerical arrays for one completed run."""
    run_dir = Path(run_dir)
    with (run_dir / "settings.json").open(encoding="utf-8") as f:
        settings = json.load(f)
    with np.load(run_dir / "history.npz", allow_pickle=False) as archive:
        history = {name: archive[name] for name in archive.files}
    return RunResult(settings, history)
