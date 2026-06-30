from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def simulate_cir_paths(
    kappa: float,
    theta: float,
    sigma: float,
    r0: float,
    horizon: float,
    n_steps: int,
    n_paths: int,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate CIR short-rate paths using Euler-Maruyama with non-negative enforcement."""
    if horizon <= 0.0:
        raise ValueError("Horizon must be positive.")
    if n_steps <= 0:
        raise ValueError("Number of time steps must be positive.")
    if n_paths <= 0:
        raise ValueError("Number of paths must be positive.")
    if sigma < 0.0:
        raise ValueError("Volatility sigma must be non-negative.")

    rng = np.random.default_rng(seed)
    dt = float(horizon) / float(n_steps)
    times = np.linspace(0.0, horizon, n_steps + 1, dtype=float)
    paths = np.empty((n_paths, n_steps + 1), dtype=float)
    paths[:, 0] = float(r0)

    for step in range(1, n_steps + 1):
        prev = paths[:, step - 1]
        variance = np.maximum(prev, 0.0)
        dw = rng.normal(loc=0.0, scale=np.sqrt(dt), size=n_paths)
        drift = kappa * (theta - prev) * dt
        diffusion = sigma * np.sqrt(variance) * dw
        next_rate = prev + drift + diffusion
        paths[:, step] = np.maximum(next_rate, 0.0)

    logger.info(
        "Simulated %d CIR paths over %d steps and horizon=%.2f years.",
        n_paths,
        n_steps,
        horizon,
    )
    return times, paths


def monte_carlo_summary_dataframe(paths: np.ndarray, times: np.ndarray) -> pd.DataFrame:
    """Create summary statistics for Monte Carlo simulated CIR paths."""
    if paths.ndim != 2 or times.ndim != 1:
        raise ValueError("Paths must be 2D and times must be 1D arrays.")
    mean_path = np.mean(paths, axis=0)
    median_path = np.median(paths, axis=0)
    p05 = np.percentile(paths, 5, axis=0)
    p95 = np.percentile(paths, 95, axis=0)
    summary = pd.DataFrame(
        {
            "time": times,
            "mean_rate": mean_path,
            "median_rate": median_path,
            "p05_rate": p05,
            "p95_rate": p95,
        }
    )
    terminal = paths[:, -1]
    summary.loc[:, "terminal_mean"] = terminal.mean()
    summary.loc[:, "terminal_std"] = terminal.std(ddof=1)
    summary.loc[:, "terminal_min"] = terminal.min()
    summary.loc[:, "terminal_max"] = terminal.max()
    return summary
