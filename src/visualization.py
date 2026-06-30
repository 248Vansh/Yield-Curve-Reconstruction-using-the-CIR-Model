from __future__ import annotations

from pathlib import Path
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .cir_model import cir_zero_coupon_yield

logger = logging.getLogger(__name__)


def ensure_output_dir(output_path: Path | str) -> Path:
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def save_matplotlib_figure(fig: plt.Figure, path: Path | str) -> None:
    output_path = Path(path)
    ensure_output_dir(output_path.parent)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved Matplotlib figure to %s", output_path)


def save_plotly_figure(fig: go.Figure, path: Path | str) -> None:
    output_path = Path(path)
    ensure_output_dir(output_path.parent)
    fig.write_html(str(output_path), include_plotlyjs="cdn")
    logger.info("Saved Plotly figure to %s", output_path)


def plot_market_vs_reconstructed(
    maturities: np.ndarray,
    market_yields: np.ndarray,
    model_yields: np.ndarray,
    output_path: Path | str,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    ax.plot(maturities, market_yields * 100, "o", label="Market yields", color="#003f5c")
    ax.plot(maturities, model_yields * 100, "-", label="CIR reconstructed yields", color="#ff7c43")
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Continuous yield (%)")
    ax.set_title("US Treasury Market vs CIR Reconstructed Zero-Coupon Yield Curve")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    save_matplotlib_figure(fig, output_path)
    return fig


def plot_market_vs_reconstructed_plotly(
    maturities: np.ndarray,
    market_yields: np.ndarray,
    model_yields: np.ndarray,
    output_path: Path | str,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=maturities,
            y=market_yields * 100,
            mode="markers+lines",
            name="Market yields",
            marker=dict(color="#003f5c", size=8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=maturities,
            y=model_yields * 100,
            mode="lines",
            name="CIR reconstructed yields",
            line=dict(color="#ff7c43", width=3),
        )
    )
    fig.update_layout(
        title="Market and CIR Reconstructed Zero-Coupon Yield Curve",
        xaxis_title="Maturity (years)",
        yaxis_title="Continuous yield (%)",
        template="plotly_white",
    )
    save_plotly_figure(fig, output_path)
    return fig


def plot_residuals(
    maturities: np.ndarray,
    residuals: np.ndarray,
    output_path: Path | str,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    ax.scatter(maturities, residuals * 100, color="#58508d", edgecolor="k", alpha=0.8, s=70)
    ax.plot(maturities, residuals * 100, linestyle="-", color="#bc5090", alpha=0.6)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Yield error (basis points)")
    ax.set_title("Residuals for CIR Model Fit to Market Yields")
    ax.grid(True, linestyle="--", alpha=0.35)
    save_matplotlib_figure(fig, output_path)
    return fig


def plot_convergence_diagnostics(
    history: np.ndarray,
    output_path: Path | str,
) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(10, 10), dpi=150)
    if history.size == 0:
        axes[0].text(0.5, 0.5, "No convergence history available.", ha="center", va="center")
        axes[1].axis("off")
    else:
        iterations = np.arange(history.shape[0])
        labels = ["kappa", "theta", "sigma", "r0"]
        for column, label in enumerate(labels):
            axes[0].plot(iterations, history[:, column], marker="o", label=label)
        axes[0].set_ylabel("Parameter value")
        axes[0].set_title("CIR Calibration Parameter Convergence")
        axes[0].legend()
        axes[0].grid(True, linestyle="--", alpha=0.35)
        # objective value may not be available directly, approximate from history
        axes[1].plot(iterations, np.linalg.norm(history - history[-1], axis=1), marker="o", color="#ff6361")
        axes[1].set_xlabel("Iteration")
        axes[1].set_ylabel("Distance to final solution")
        axes[1].set_title("Calibration Convergence Diagnostics")
        axes[1].grid(True, linestyle="--", alpha=0.35)
    save_matplotlib_figure(fig, output_path)
    return fig


def plot_parameter_sensitivity(
    base_params: tuple[float, float, float, float],
    maturities: np.ndarray,
    output_dir: Path | str,
) -> pd.DataFrame:
    kappa, theta, sigma, r0 = base_params
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    parameter_values = {
        "kappa": [max(1e-4, kappa * 0.8), kappa, kappa * 1.2],
        "theta": [max(1e-4, theta * 0.8), theta, theta * 1.2],
        "sigma": [max(1e-4, sigma * 0.8), sigma, sigma * 1.2],
        "r0": [max(1e-4, r0 * 0.8), r0, r0 * 1.2],
    }
    rows: list[dict[str, float]] = []
    for name, values in parameter_values.items():
        fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
        for value in values:
            if name == "kappa":
                y = cir_zero_coupon_yield(value, theta, sigma, r0, maturities)
            elif name == "theta":
                y = cir_zero_coupon_yield(kappa, value, sigma, r0, maturities)
            elif name == "sigma":
                y = cir_zero_coupon_yield(kappa, theta, value, r0, maturities)
            else:
                y = cir_zero_coupon_yield(kappa, theta, sigma, value, maturities)
            ax.plot(maturities, y * 100, label=f"{name}={value:.4f}")
            rows.append({"parameter": name, "value": float(value), "maturity": float(maturities[0]), "yield_pct": float(y[0] * 100.0)})
        ax.set_title(f"Sensitivity of yields to {name}")
        ax.set_xlabel("Maturity (years)")
        ax.set_ylabel("Yield (%)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize="small")
        fig.tight_layout()
        save_matplotlib_figure(fig, output_dir / f"sensitivity_{name}.png")
        plotly_fig = go.Figure()
        for value in values:
            if name == "kappa":
                y = cir_zero_coupon_yield(value, theta, sigma, r0, maturities)
            elif name == "theta":
                y = cir_zero_coupon_yield(kappa, value, sigma, r0, maturities)
            elif name == "sigma":
                y = cir_zero_coupon_yield(kappa, theta, value, r0, maturities)
            else:
                y = cir_zero_coupon_yield(kappa, theta, sigma, value, maturities)
            plotly_fig.add_trace(go.Scatter(x=maturities, y=y * 100, mode="lines", name=f"{name}={value:.4f}"))
        plotly_fig.update_layout(title=f"Sensitivity of yields to {name}", xaxis_title="Maturity (years)", yaxis_title="Yield (%)", template="plotly_white")
        save_plotly_figure(plotly_fig, output_dir / f"sensitivity_{name}.html")
    return pd.DataFrame(rows)


def plot_zero_coupon_yield_curve(
    maturities: np.ndarray,
    zero_rates: np.ndarray,
    output_path: Path | str,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(maturities, zero_rates * 100, marker="o", color="#1f77b4", linewidth=2)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Zero rate (%)")
    ax.set_title("Bootstrapped Zero-Coupon Yield Curve")
    ax.grid(True, linestyle="--", alpha=0.35)
    save_matplotlib_figure(fig, output_path)
    return fig


def plot_discount_factor_curve(
    maturities: np.ndarray,
    discount_factors: np.ndarray,
    output_path: Path | str,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(maturities, discount_factors, marker="o", color="#2ca02c", linewidth=2)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Discount factor")
    ax.set_title("Discount Factor Curve")
    ax.grid(True, linestyle="--", alpha=0.35)
    save_matplotlib_figure(fig, output_path)
    return fig


def plot_zero_coupon_price_curve(
    maturities: np.ndarray,
    bond_prices: np.ndarray,
    output_path: Path | str,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(maturities, bond_prices, marker="o", color="#d62728", linewidth=2)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Zero-coupon bond price")
    ax.set_title("Zero-Coupon Bond Price Curve")
    ax.grid(True, linestyle="--", alpha=0.35)
    save_matplotlib_figure(fig, output_path)
    return fig


def plot_monte_carlo_paths(
    times: np.ndarray,
    paths: np.ndarray,
    output_path: Path | str,
) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(12, 12), dpi=150)
    sample_count = min(30, paths.shape[0])
    for path in paths[:sample_count]:
        axes[0].plot(times, path, color="#15607a", alpha=0.25)
    mean_path = np.mean(paths, axis=0)
    p05 = np.percentile(paths, 5, axis=0)
    p95 = np.percentile(paths, 95, axis=0)
    axes[0].plot(times, mean_path, color="#ff7c43", linewidth=3, label="Mean path")
    axes[0].fill_between(times, p05, p95, color="#ffa600", alpha=0.2, label="5-95 percentile")
    axes[0].set_title("Monte Carlo Simulations of the CIR Short Rate")
    axes[0].set_xlabel("Time (years)")
    axes[0].set_ylabel("Short rate")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.35)

    terminal_rates = paths[:, -1]
    axes[1].hist(terminal_rates, bins=40, color="#58508d", alpha=0.8)
    axes[1].set_title("Terminal Short Rate Distribution")
    axes[1].set_xlabel("Terminal short rate")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    save_matplotlib_figure(fig, output_path)
    return fig
