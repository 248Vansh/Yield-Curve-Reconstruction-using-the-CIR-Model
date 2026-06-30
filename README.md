# YieldCurve-CIR

A production-quality Python project for reconstructing the US Treasury zero-coupon yield curve using the Cox–Ingersoll–Ross (CIR) short-rate model.

## Overview

This repository implements a clean, modular workflow for:

- Loading and validating US Treasury benchmark yield data.
- Converting maturity labels into year fractions.
- Computing analytical CIR zero-coupon bond prices and continuous yields.
- Calibrating CIR parameters `(kappa, theta, sigma, r0)` using SciPy nonlinear optimization.
- Generating model fit diagnostics and publication-quality visualizations.
- Simulating Monte Carlo short-rate scenarios under the calibrated CIR dynamics.

## Folder structure

- `data/` - Treasury data input. Includes `treasury.csv` loaded automatically by `main.py`.
- `src/` - Python package modules for data loading, model math, calibration, simulation, and visualization.
- `notebooks/` - Jupyter notebook analysis and reproducible research narrative.
- `outputs/` - Automatically generated figures, CSV results, and exported diagnostics.
- `main.py` - Project entrypoint for calibration, visualization, and output generation.
- `requirements.txt` - Python package dependencies.

## Installation

1. Create a Python 3.11 environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the main entrypoint:

```bash
python main.py
```

This command:

- Loads `data/treasury.csv`.
- Calibrates the CIR model.
- Prints parameter estimates and numerical diagnostics.
- Saves plots and CSV exports to `outputs/`.

## Methodology

The CIR model is implemented from first principles using the analytical zero-coupon bond pricing formulas:

- Bond price: `P(t,T) = A(T-t) * exp(-B(T-t) * r_t)`
- Continuous yield: `y(T) = -log(P(T))/T`

Calibration minimizes RMSE between observed and modeled continuous zero yields, subject to bounds that ensure numerical stability and economically meaningful parameters.

The Monte Carlo engine simulates the CIR short-rate process with non-negative enforcement and produces path summaries, confidence intervals, and terminal rate distributions.

## Sample outputs

The project generates:

- `outputs/market_vs_reconstructed.png`
- `outputs/market_vs_reconstructed.html`
- `outputs/residuals.png`
- `outputs/convergence_diagnostics.png`
- `outputs/parameter_sensitivity.png`
- `outputs/monte_carlo_paths.png`
- `outputs/calibrated_parameters.csv`
- `outputs/market_curve.csv`
- `outputs/yield_fit.csv`
- `outputs/monte_carlo_summary.csv`

## Future improvements

Potential enhancements include:

- Supporting term structures built from other Treasury release dates.
- Extending calibration to semi-annual/annual coupon bond data.
- Adding stochastic volatility or multi-factor affine models.
- Incorporating Bayesian estimation and parameter uncertainty analysis.
