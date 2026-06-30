from __future__ import annotations

from pathlib import Path
import logging
from typing import Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MATURITY_LABELS = [
    "1 mo",
    "2 mo",
    "3 mo",
    "4 mo",
    "6 mo",
    "1 yr",
    "2 yr",
    "3 yr",
    "5 yr",
    "7 yr",
    "10 yr",
    "20 yr",
    "30 yr",
]

MATURITY_YEARS = {
    "1 mo": 1.0 / 12.0,
    "2 mo": 2.0 / 12.0,
    "3 mo": 3.0 / 12.0,
    "4 mo": 4.0 / 12.0,
    "6 mo": 6.0 / 12.0,
    "1 yr": 1.0,
    "2 yr": 2.0,
    "3 yr": 3.0,
    "5 yr": 5.0,
    "7 yr": 7.0,
    "10 yr": 10.0,
    "20 yr": 20.0,
    "30 yr": 30.0,
}


def load_latest_treasury_curve(
    csv_path: Path | str,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load the latest available Treasury zero-coupon yield curve from CSV.

    The file is expected to contain a header row with maturity labels such as
    "1 mo", "3 mo", "1 yr", "10 yr" and a date column named "date".

    Args:
        csv_path: Path to a Treasury CSV file.

    Returns:
        A tuple containing maturities in years, market yields in decimal form,
        and a DataFrame describing the chosen term structure.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Treasury data file not found: {csv_path}")

    df = pd.read_csv(csv_path, parse_dates=["date"], dayfirst=False)
    available = [c for c in MATURITY_LABELS if c in df.columns]
    if not available:
        raise ValueError("Treasury file does not contain expected maturity labels.")

    df = df[["date"] + available].copy()
    numeric_columns = [c for c in available if df[c].notna().any()]
    if not numeric_columns:
        raise ValueError("Treasury file contains no numeric yield columns.")

    df[numeric_columns] = df[numeric_columns].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=numeric_columns, how="any")
    if df.empty:
        raise ValueError("Treasury file contains no complete records after cleaning.")

    df = df.sort_values("date")
    latest = df.iloc[-1].copy()
    valid_columns = [c for c in numeric_columns if not np.isnan(latest[c])]
    if not valid_columns:
        raise ValueError("Latest Treasury observation has no valid yields.")

    maturities = np.array([MATURITY_YEARS[c] for c in valid_columns], dtype=float)
    market_yields = latest[valid_columns].astype(float).to_numpy(dtype=float) / 100.0
    data = pd.DataFrame(
        {
            "maturity_years": maturities,
            "market_yield": market_yields,
            "label": valid_columns,
        }
    )
    data["market_yield_bp"] = data["market_yield"] * 10000.0

    logger.info(
        "Loaded Treasury curve for %s with %d maturities.",
        latest["date"].date(),
        len(maturities),
    )
    return maturities, market_yields, data
