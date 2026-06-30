from __future__ import annotations

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Optional

import numpy as np
from scipy.optimize import minimize

from .cir_model import cir_zero_coupon_yield

logger = logging.getLogger(__name__)


@dataclass
class CalibrationResult:
    kappa: float
    theta: float
    sigma: float
    r0: float
    rmse: float
    mae: float
    max_error: float
    r_squared: float
    residuals: np.ndarray
    fitted_yields: np.ndarray
    success: bool
    message: str
    nfev: int
    nit: int
    history: np.ndarray
    method: str
    convergence: bool
    execution_time_seconds: float
    covariance: Optional[np.ndarray]
    std_errors: np.ndarray
    confidence_intervals: np.ndarray


def _approximate_covariance(
    result: np.ndarray,
    residuals: np.ndarray,
    maturities: np.ndarray,
    max_steps: int = 100,
) -> Optional[np.ndarray]:
    if residuals.size < 4:
        return None
    step = 1e-4
    base = np.array(result, dtype=float)
    jacobian = np.zeros((residuals.size, 4))
    for idx in range(4):
        delta = np.zeros(4, dtype=float)
        delta[idx] = step
        plus = base + delta
        minus = base - delta
        p_model = cir_zero_coupon_yield(plus[0], plus[1], plus[2], plus[3], maturities)
        m_model = cir_zero_coupon_yield(minus[0], minus[1], minus[2], minus[3], maturities)
        jacobian[:, idx] = (p_model - m_model) / (2.0 * step)
    gram = jacobian.T @ jacobian
    if np.linalg.det(gram) <= 0.0:
        return None
    sigma2 = np.sum(residuals ** 2) / max(residuals.size - 4, 1)
    covariance = sigma2 * np.linalg.inv(gram)
    return covariance


def calibrate_cir(
    maturities: np.ndarray,
    market_yields: np.ndarray,
    initial_guess: tuple[float, float, float, float] | None = None,
    bounds: tuple[tuple[float, float], ...] | None = None,
) -> CalibrationResult:
    """Calibrate the CIR model parameters to market zero yields."""
    maturities_array = np.asarray(maturities, dtype=float)
    market_yields_array = np.asarray(market_yields, dtype=float)
    if maturities_array.ndim != 1 or market_yields_array.ndim != 1:
        raise ValueError("Maturities and market yields must be one-dimensional arrays.")
    if maturities_array.shape != market_yields_array.shape:
        raise ValueError("Maturities and market yields must have the same shape.")

    if initial_guess is None:
        initial_guess = (
            0.7,
            max(0.01, market_yields_array[0] if market_yields_array.size > 0 else 0.01),
            0.1,
            max(0.001, market_yields_array[0] if market_yields_array.size > 0 else 0.01),
        )
    if bounds is None:
        bounds = (
            (1e-6, 50.0),
            (1e-6, 2.0),
            (1e-6, 2.0),
            (1e-6, 1.0),
        )

    history: list[np.ndarray] = []

    def objective(params: np.ndarray) -> float:
        kappa, theta, sigma, r0 = params
        if np.any(params <= 0.0):
            return 1e6 + np.sum(np.maximum(-params, 0.0) ** 2.0) * 1e6
        modeled = cir_zero_coupon_yield(kappa, theta, sigma, r0, maturities_array)
        residuals = modeled - market_yields_array
        return float(np.sqrt(np.mean(residuals ** 2.0)))

    def callback(xk: np.ndarray) -> None:
        history.append(np.copy(xk))

    logger.info("Starting CIR calibration with initial guess=%s", initial_guess)
    start_time = time.perf_counter()
    result = minimize(
        objective,
        np.array(initial_guess, dtype=float),
        bounds=bounds,
        method="L-BFGS-B",
        callback=callback,
        options={"maxiter": 2000, "ftol": 1e-12},
    )

    if not result.success:
        logger.warning("First calibration attempt failed: %s", result.message)
        fallback_guess = (
            0.3,
            max(0.01, market_yields_array.mean()),
            0.2,
            max(0.001, market_yields_array[0]),
        )
        result = minimize(
            objective,
            np.array(fallback_guess, dtype=float),
            bounds=bounds,
            method="L-BFGS-B",
            callback=callback,
            options={"maxiter": 2000, "ftol": 1e-12},
        )

    fitted_yields = cir_zero_coupon_yield(
        result.x[0], result.x[1], result.x[2], result.x[3], maturities_array
    )
    residuals = fitted_yields - market_yields_array
    ss_res = np.sum(residuals ** 2.0)
    ss_tot = np.sum((market_yields_array - np.mean(market_yields_array)) ** 2.0)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")
    rmse = float(np.sqrt(np.mean(residuals ** 2.0)))
    mae = float(np.mean(np.abs(residuals)))
    max_error = float(np.max(np.abs(residuals)))

    history_array = np.vstack(history) if history else np.empty((0, 4), dtype=float)
    covariance = _approximate_covariance(result.x, residuals, maturities_array)
    if covariance is not None:
        variances = np.diag(covariance)
        std_errors = np.sqrt(np.maximum(variances, 0.0))
        confidence_intervals = np.column_stack((result.x - 1.96 * std_errors, result.x + 1.96 * std_errors))
    else:
        std_errors = np.full(4, np.nan)
        confidence_intervals = np.full((4, 2), np.nan)
    execution_time_seconds = time.perf_counter() - start_time
    return CalibrationResult(
        kappa=float(result.x[0]),
        theta=float(result.x[1]),
        sigma=float(result.x[2]),
        r0=float(result.x[3]),
        rmse=rmse,
        mae=mae,
        max_error=max_error,
        r_squared=r_squared,
        residuals=residuals,
        fitted_yields=fitted_yields,
        success=result.success,
        message=result.message,
        nfev=result.nfev if hasattr(result, "nfev") else -1,
        nit=result.nit if hasattr(result, "nit") else -1,
        history=history_array,
        method="L-BFGS-B",
        convergence=bool(result.success),
        execution_time_seconds=execution_time_seconds,
        covariance=covariance,
        std_errors=std_errors,
        confidence_intervals=confidence_intervals,
    )
