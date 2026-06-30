from __future__ import annotations

from pathlib import Path
import logging
import sys

import numpy as np
import pandas as pd

from src.bootstrap import bootstrap_zero_curve
from src.calibration import calibrate_cir
from src.cir_model import cir_zero_coupon_bond_price, cir_zero_coupon_yield
from src.config import ProjectConfig
from src.data_loader import load_latest_treasury_curve
from src.monte_carlo import monte_carlo_summary_dataframe, simulate_cir_paths
from src.vasicek_model import vasicek_zero_coupon_bond_price, vasicek_zero_coupon_yield
from src.visualization import (
    plot_convergence_diagnostics,
    plot_discount_factor_curve,
    plot_market_vs_reconstructed,
    plot_market_vs_reconstructed_plotly,
    plot_monte_carlo_paths,
    plot_parameter_sensitivity,
    plot_residuals,
    plot_zero_coupon_price_curve,
    plot_zero_coupon_yield_curve, 
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("YieldCurve-CIR")

CONFIG = ProjectConfig()
OUTPUT_DIR = CONFIG.output_dir
DATA_FILE = CONFIG.data_file


def write_numerical_results(
    output_dir: Path,
    data: pd.DataFrame,
    calibration: dict[str, float],
    residuals: np.ndarray,
    summary_df: pd.DataFrame,
    bootstrap_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_dir / "market_curve.csv", index=False)
    bootstrap_df.to_csv(output_dir / "bootstrapped_zero_rates.csv", index=False)
    pd.DataFrame([calibration]).to_csv(output_dir / "calibrated_parameters.csv", index=False)
    pd.DataFrame(
        {
            "maturity_years": data["maturity_years"].to_numpy(),
            "market_yield": data["market_yield"].to_numpy(),
            "modeled_yield": data["modeled_yield"].to_numpy(),
            "residual": residuals,
        }
    ).to_csv(output_dir / "yield_fit.csv", index=False)
    summary_df.to_csv(output_dir / "monte_carlo_summary.csv", index=False)
    sensitivity_df.to_csv(output_dir / "sensitivity_results.csv", index=False)
    comparison_df.to_csv(output_dir / "model_comparison.csv", index=False)
    logger.info("Saved numerical results to %s", output_dir)


def print_calibration_summary(calibration_result, data: pd.DataFrame) -> None:
    logger.info("Calibration status: %s", "success" if calibration_result.success else "failure")
    logger.info("Optimization method: %s", calibration_result.method)
    logger.info("Convergence: %s", calibration_result.convergence)
    logger.info("Optimization iterations=%d, function evaluations=%d", calibration_result.nit, calibration_result.nfev)
    logger.info("Termination message: %s", calibration_result.message)
    logger.info("Execution time (s): %.6f", calibration_result.execution_time_seconds)
    logger.info(
        "Fitted parameters: kappa=%.6f, theta=%.6f, sigma=%.6f, r0=%.6f",
        calibration_result.kappa,
        calibration_result.theta,
        calibration_result.sigma,
        calibration_result.r0,
    )
    logger.info("Approximate 95%% confidence intervals: %s", np.array2string(calibration_result.confidence_intervals, precision=6))
    logger.info("RMSE=%.6f, MAE=%.6f, Max abs error=%.6f", calibration_result.rmse, calibration_result.mae, calibration_result.max_error)
    logger.info("R-squared=%.6f", calibration_result.r_squared)
    logger.info("Residual mean=%.6e, residual std=%.6e", np.mean(calibration_result.residuals), np.std(calibration_result.residuals, ddof=1))
    logger.info("Market maturities: %s", np.array2string(data["maturity_years"].to_numpy(), precision=2))
    logger.info("Market yields (%%): %s", np.array2string(data["market_yield"].to_numpy() * 100.0, precision=3))
    logger.info("Modeled yields (%%): %s", np.array2string(calibration_result.fitted_yields * 100.0, precision=3))


def run() -> None:
    maturities, market_yields, curve_data = load_latest_treasury_curve(DATA_FILE)
    par_yields = np.array([0.035, 0.038, 0.042, 0.046, 0.048])
    bootstrapped_zero_rates, discount_factors = bootstrap_zero_curve(
        par_yields,
        maturities[:5],
        coupon_frequency=CONFIG.bootstrap_coupon_frequency,
    )
    bootstrap_df = pd.DataFrame(
        {
            "maturity_years": maturities[:5],
            "par_yield": par_yields,
            "bootstrapped_zero_rate": bootstrapped_zero_rates,
            "discount_factor": discount_factors,
        }
    )
    calibration_result = calibrate_cir(maturities[:5], bootstrapped_zero_rates)
    model_yields = calibration_result.fitted_yields
    bond_prices = cir_zero_coupon_bond_price(
        calibration_result.kappa,
        calibration_result.theta,
        calibration_result.sigma,
        calibration_result.r0,
        maturities[:5],
    )
    logger.info("Zero-coupon bond prices: %s", np.array2string(bond_prices, precision=6))

    curve_data = curve_data.iloc[:5].copy()
    curve_data["modeled_yield"] = model_yields
    curve_data["modeled_price"] = bond_prices
    curve_data["residual"] = calibration_result.residuals
    curve_data["bootstrapped_zero_rate"] = bootstrapped_zero_rates

    print_calibration_summary(calibration_result, curve_data)

    plot_market_vs_reconstructed(
        maturities[:5],
        bootstrapped_zero_rates,
        model_yields,
        OUTPUT_DIR / "market_vs_reconstructed.png",
    )
    plot_market_vs_reconstructed_plotly(
        maturities[:5],
        bootstrapped_zero_rates,
        model_yields,
        OUTPUT_DIR / "market_vs_reconstructed.html",
    )
    plot_residuals(
        maturities[:5],
        calibration_result.residuals,
        OUTPUT_DIR / "residuals.png",
    )
    plot_convergence_diagnostics(
        calibration_result.history,
        OUTPUT_DIR / "convergence_diagnostics.png",
    )
    plot_zero_coupon_yield_curve(
        maturities[:5],
        bootstrapped_zero_rates,
        OUTPUT_DIR / "zero_coupon_yield_curve.png",
    )
    plot_discount_factor_curve(
        maturities[:5],
        discount_factors,
        OUTPUT_DIR / "discount_factor_curve.png",
    )
    plot_zero_coupon_price_curve(
        maturities[:5],
        bond_prices,
        OUTPUT_DIR / "zero_coupon_price_curve.png",
    )

    sensitivity_df = plot_parameter_sensitivity(
        (
            calibration_result.kappa,
            calibration_result.theta,
            calibration_result.sigma,
            calibration_result.r0,
        ),
        maturities[:5],
        OUTPUT_DIR,
    )

    times, paths = simulate_cir_paths(
        calibration_result.kappa,
        calibration_result.theta,
        calibration_result.sigma,
        calibration_result.r0,
        horizon=CONFIG.monte_carlo_horizon,
        n_steps=CONFIG.monte_carlo_steps,
        n_paths=CONFIG.n_monte_carlo_paths,
        seed=CONFIG.monte_carlo_seed,
    )
    plot_monte_carlo_paths(times, paths, OUTPUT_DIR / "monte_carlo_paths.png")
    summary_df = monte_carlo_summary_dataframe(paths, times)

    vasicek_prices = vasicek_zero_coupon_bond_price(
        calibration_result.kappa * 0.9,
        calibration_result.theta,
        calibration_result.sigma * 1.1,
        calibration_result.r0,
        maturities[:5],
    )
    vasicek_yields = vasicek_zero_coupon_yield(
        calibration_result.kappa * 0.9,
        calibration_result.theta,
        calibration_result.sigma * 1.1,
        calibration_result.r0,
        maturities[:5],
    )
    comparison_df = pd.DataFrame(
        {
            "model": ["CIR", "Vasicek"],
            "rmse": [calibration_result.rmse, np.sqrt(np.mean((vasicek_yields - bootstrapped_zero_rates) ** 2))],
            "mae": [calibration_result.mae, np.mean(np.abs(vasicek_yields - bootstrapped_zero_rates))],
            "r_squared": [calibration_result.r_squared, 1.0 - np.sum((vasicek_yields - bootstrapped_zero_rates) ** 2) / np.sum((bootstrapped_zero_rates - np.mean(bootstrapped_zero_rates)) ** 2)],
        }
    )

    write_numerical_results(
        OUTPUT_DIR,
        curve_data,
        {
            "kappa": calibration_result.kappa,
            "theta": calibration_result.theta,
            "sigma": calibration_result.sigma,
            "r0": calibration_result.r0,
            "rmse": calibration_result.rmse,
            "mae": calibration_result.mae,
            "max_error": calibration_result.max_error,
            "r_squared": calibration_result.r_squared,
            "method": calibration_result.method,
            "execution_time_seconds": calibration_result.execution_time_seconds,
        },
        calibration_result.residuals,
        summary_df,
        bootstrap_df,
        sensitivity_df,
        comparison_df,
    )
    logger.info("Completed CIR yield curve reconstruction and saved outputs to %s", OUTPUT_DIR)


if __name__ == "__main__":
    run()
