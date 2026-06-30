from __future__ import annotations

import numpy as np


def vasicek_zero_coupon_bond_price(
    kappa: float,
    theta: float,
    sigma: float,
    r0: float,
    maturities: np.ndarray | list[float],
) -> np.ndarray:
    """Return Vasicek zero-coupon bond prices for each maturity."""
    times = np.asarray(maturities, dtype=float)
    if np.any(times < 0.0):
        raise ValueError("Maturities must be non-negative.")
    a = np.exp(-kappa * times)
    b = (1.0 - a) / kappa if kappa > 1e-12 else times
    B = b
    A = np.exp(
        ((theta - sigma ** 2 / (2.0 * kappa ** 2)) * (B - times))
        - (sigma ** 2 * B ** 2) / (4.0 * kappa)
    )
    return A * np.exp(-B * r0)


def vasicek_zero_coupon_yield(
    kappa: float,
    theta: float,
    sigma: float,
    r0: float,
    maturities: np.ndarray | list[float],
) -> np.ndarray:
    """Return continuously compounded yields implied by Vasicek bond prices."""
    times = np.asarray(maturities, dtype=float)
    prices = vasicek_zero_coupon_bond_price(kappa, theta, sigma, r0, times)
    return -np.log(np.maximum(prices, np.finfo(float).tiny)) / np.maximum(times, np.finfo(float).tiny)
