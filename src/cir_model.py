from __future__ import annotations

import numpy as np
from typing import Sequence


def _cir_gamma(kappa: float, sigma: float) -> float:
    return np.sqrt(max(kappa ** 2 + 2.0 * sigma ** 2, 0.0))


def cir_zero_coupon_coefficients(
    kappa: float,
    theta: float,
    sigma: float,
    maturities: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute A(T) and B(T) coefficients for the CIR zero-coupon bond formula."""
    maturities_array = np.asarray(maturities, dtype=float)
    if np.any(maturities_array < 0.0):
        raise ValueError("Maturities must be non-negative.")

    gamma = _cir_gamma(kappa, sigma)
    time_term = maturities_array

    exp_gamma_t = np.exp(gamma * time_term)
    exp_term = np.exp((kappa + gamma) * time_term / 2.0)
    numerator = 2.0 * gamma * exp_term
    denominator = (kappa + gamma) * (exp_gamma_t - 1.0) + 2.0 * gamma

    denominator = np.where(denominator <= 0.0, np.finfo(float).tiny, denominator)
    B = np.where(time_term == 0.0, 0.0, 2.0 * (exp_gamma_t - 1.0) / denominator)
    power = (2.0 * kappa * theta) / max(sigma ** 2, np.finfo(float).tiny)
    A = np.exp(power * np.log(np.where(time_term == 0.0, 1.0, numerator / denominator)))
    A = np.where(time_term == 0.0, 1.0, A)
    return A, B


def cir_zero_coupon_bond_price(
    kappa: float,
    theta: float,
    sigma: float,
    r0: float,
    maturities: Sequence[float],
) -> np.ndarray:
    """Return CIR zero-coupon bond prices for each maturity."""
    A, B = cir_zero_coupon_coefficients(kappa, theta, sigma, maturities)
    return A * np.exp(-B * r0)


def cir_zero_coupon_yield(
    kappa: float,
    theta: float,
    sigma: float,
    r0: float,
    maturities: Sequence[float],
) -> np.ndarray:
    """Return continuously compounded yields implied by CIR zero-coupon bond prices."""
    maturities_array = np.asarray(maturities, dtype=float)
    prices = cir_zero_coupon_bond_price(kappa, theta, sigma, r0, maturities_array)
    yields = np.empty_like(prices)
    with np.errstate(divide="ignore", invalid="ignore"):
        yields = -np.log(np.maximum(prices, np.finfo(float).tiny)) / np.maximum(maturities_array, np.finfo(float).tiny)
    yields = np.where(maturities_array == 0.0, r0, yields)
    return yields
