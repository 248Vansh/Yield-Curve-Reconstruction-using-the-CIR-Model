from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    project_root: Path = Path(__file__).resolve().parent.parent
    data_file: Path = project_root / "data" / "treasury.csv"
    output_dir: Path = project_root / "outputs"
    n_monte_carlo_paths: int = 5000
    monte_carlo_steps: int = 200
    monte_carlo_horizon: float = 10.0
    monte_carlo_seed: int = 123
    bootstrap_coupon_frequency: int = 2
