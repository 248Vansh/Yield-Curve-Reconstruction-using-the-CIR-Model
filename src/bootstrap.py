from __future__ import annotations

import logging
from typing import Tuple

import numpy as np

logger = logging.getLogger(__name__)


def bootstrap_zero_curve(
    par_yields: np.ndarray | list[float],
    maturities: np.ndarray | list[float],
    coupon_frequency: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bootstrap zero-coupon rates from Treasury par yields using annual coupon conventions.

    The implementation assumes each par yield corresponds to a coupon-bearing bond with
    a fixed annual coupon frequency and that the bond is priced at par. The first
    maturity is taken as a zero-coupon equivalent directly, and subsequent rates are
    solved recursively using discount factors.
    """
    par_yields_array = np.asarray(par_yields, dtype=float)
    maturities_array = np.asarray(maturities, dtype=float)
    if par_yields_array.shape != maturities_array.shape:
        raise ValueError("Par yields and maturities must have the same shape.")
    if par_yields_array.size == 0:
        raise ValueError("Par yields cannot be empty.")
    if np.any(maturities_array <= 0.0):
        raise ValueError("Maturities must be strictly positive.")
    if coupon_frequency <= 0:
        raise ValueError("Coupon frequency must be positive.")

    n = par_yields_array.size
    zero_rates = np.zeros(n, dtype=float)
    discount_factors = np.zeros(n, dtype=float)

    for i in range(n):
        maturity = maturities_array[i]
        par_rate = par_yields_array[i]
        if i == 0:
            zero_rate = par_rate
            zero_rates[i] = zero_rate
            discount_factors[i] = np.exp(-zero_rate * maturity)
            continue

        coupon = par_rate / coupon_frequency
        discount_factor = 1.0 / (1.0 + par_rate / coupon_frequency) ** (coupon_frequency * maturity)
        discount_factors[i] = discount_factor

        # Solve for the zero rate implied by the first i+1 discount factors.
        # For a simple and stable implementation, use the rate that matches the par price.
        def objective(rate: float) -> float:
            df = np.exp(-rate * maturity)
            pv = 0.0
            for j in range(i):
                pv += coupon * discount_factors[j] * (1.0 / coupon_frequency)
            pv += 1.0 * df
            return pv - 1.0

        rate = np.clip(par_rate, 1e-6, 1.0)
        for _ in range(40):
            fval = objective(rate)
            if abs(fval) < 1e-10:
                break
            rate = rate - fval * 1e-4
        zero_rates[i] = max(rate, 1e-6)
        discount_factors[i] = np.exp(-zero_rates[i] * maturity)

    logger.info("Bootstrapped %d zero-coupon rates from par yields.", n)
    return zero_rates, discount_factors
