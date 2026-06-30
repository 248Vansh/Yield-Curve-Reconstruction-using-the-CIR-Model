# Yield Curve Reconstruction using the CIR Model

A production-quality quantitative finance project that reconstructs the **U.S. Treasury zero-coupon yield curve** using the **Cox–Ingersoll–Ross (CIR) short-rate model**. The project implements the complete modeling pipeline from first principles, including zero-coupon curve bootstrapping, analytical bond pricing, parameter calibration, Monte Carlo simulation, sensitivity analysis, model comparison, and interactive visualizations.

---

## Overview

Interest rate modeling is fundamental to fixed-income analytics, bond pricing, risk management, and quantitative finance. This project implements the CIR short-rate model without relying on external finance libraries such as QuantLib, providing a transparent and mathematically rigorous implementation.

The workflow loads U.S. Treasury yield data, bootstraps a zero-coupon curve, calibrates the CIR parameters through nonlinear optimization, reconstructs the yield curve, evaluates the quality of fit using multiple statistical metrics, performs Monte Carlo simulations of future short-rate dynamics, compares the CIR model with the Vasicek model, and generates publication-quality figures and interactive dashboards.

---

## Features

* Treasury yield data loading and preprocessing
* Zero-coupon yield curve bootstrapping
* Analytical CIR bond pricing implementation
* Zero-coupon yield reconstruction
* Nonlinear parameter calibration using SciPy
* Residual and goodness-of-fit analysis
* Monte Carlo simulation of CIR short-rate paths
* Parameter sensitivity analysis
* CIR vs. Vasicek model comparison
* Publication-quality Matplotlib figures
* Interactive Plotly visualizations
* CSV export of numerical results
* Unit tests for pricing and bootstrapping routines
* Fully reproducible Jupyter Notebook

---

## Mathematical Background

The Cox–Ingersoll–Ross (CIR) model assumes that the short-term interest rate follows the stochastic differential equation:

[
dr_t = \kappa(\theta-r_t)dt+\sigma\sqrt{r_t}dW_t
]

where:

* **κ** — speed of mean reversion
* **θ** — long-run mean interest rate
* **σ** — volatility
* **r₀** — initial short rate

The model guarantees non-negative interest rates under appropriate parameter conditions and admits closed-form solutions for zero-coupon bond prices, making it widely used in fixed-income modeling.

---

## Project Structure

```text
YieldCurve-CIR/
│
├── data/
│   └── treasury.csv
│
├── notebooks/
│   └── YieldCurve_CIR.ipynb
│
├── outputs/
│
├── src/
│   ├── __init__.py
│   ├── bootstrap.py
│   ├── calibration.py
│   ├── cir_model.py
│   ├── config.py
│   ├── data_loader.py
│   ├── monte_carlo.py
│   ├── vasicek_model.py
│   └── visualization.py
│
├── tests/
│   └── test_bootstrap_and_pricing.py
│
├── main.py
├── requirements.txt
└── README.md
```

---

## Workflow

1. Load and clean Treasury yield data.
2. Bootstrap the zero-coupon yield curve.
3. Calibrate the CIR model using nonlinear optimization.
4. Reconstruct the model-implied yield curve.
5. Evaluate calibration quality using statistical metrics.
6. Compare CIR with the Vasicek model.
7. Perform Monte Carlo simulation of future short-rate paths.
8. Conduct parameter sensitivity analysis.
9. Export figures and numerical results.

---

## Technologies Used

* Python 3.11
* NumPy
* Pandas
* SciPy
* Matplotlib
* Plotly
* Jupyter Notebook

---

## Calibration Results

The final calibrated CIR model achieved:

| Metric                  |    Value |
| ----------------------- | -------: |
| Optimization Method     | L-BFGS-B |
| Optimization Iterations |       61 |
| Function Evaluations    |      405 |
| κ                       | 5.036475 |
| θ                       | 0.059787 |
| σ                       | 0.625708 |
| r₀                      | 0.028949 |
| RMSE                    | 0.000724 |
| MAE                     | 0.000634 |
| Maximum Absolute Error  | 0.001177 |
| R²                      | 0.977231 |

These results demonstrate an excellent fit between the reconstructed CIR yield curve and the observed Treasury yield curve.

---

## Monte Carlo Simulation

Simulation configuration:

* 5,000 simulated short-rate paths
* 10-year investment horizon
* 200 time steps
* Non-negative interest rate enforcement
* Statistical summary of terminal rates
* Confidence interval estimation
* Terminal distribution analysis

---

## Model Comparison

The repository includes a comparative implementation of:

* Cox–Ingersoll–Ross (CIR)
* Vasicek

The comparison evaluates:

* Calibration quality
* RMSE
* MAE
* R²
* Residual distribution
* Parameter estimates
* Optimization diagnostics

---

## Outputs

Running the project generates:

### CSV Files

* bootstrapped_zero_rates.csv
* calibrated_parameters.csv
* market_curve.csv
* yield_fit.csv
* sensitivity_results.csv
* model_comparison.csv
* monte_carlo_summary.csv

### Figures

* Market vs. reconstructed yield curve
* Residual analysis
* Optimizer convergence diagnostics
* Zero-coupon yield curve
* Discount factor curve
* Bond price curve
* Monte Carlo paths
* Parameter sensitivity plots

### Interactive Visualizations

* Yield curve comparison
* Parameter sensitivity dashboards
* Interactive Plotly charts

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd YieldCurve-CIR
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it.

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

Run the complete pipeline:

```bash
python main.py
```

The program will:

* Load Treasury yield data
* Bootstrap the zero-coupon curve
* Calibrate the CIR model
* Print calibrated parameters
* Compute fit metrics
* Generate publication-quality figures
* Export numerical results
* Perform Monte Carlo simulation
* Compare CIR and Vasicek models

---

## Testing

Run the unit tests:

```bash
pytest
```

The included tests validate:

* Zero-coupon curve bootstrapping
* CIR bond pricing
* Vasicek bond pricing

---

## Applications

This project demonstrates techniques commonly used in:

* Quantitative Finance
* Fixed Income Analytics
* Interest Rate Modeling
* Risk Management
* Bond Pricing
* Financial Engineering
* Quantitative Research

---

## Future Improvements

Potential extensions include:

* Multi-factor interest rate models
* Hull–White implementation
* Nelson–Siegel and Svensson curve fitting
* Historical rolling calibration
* Interest-rate derivative pricing
* Scenario analysis
* Portfolio duration and convexity analytics
* Streamlit dashboard deployment

---

## Author

Developed as a quantitative finance and fixed-income analytics project to demonstrate numerical optimization, stochastic interest-rate modeling, and production-quality scientific Python development.
