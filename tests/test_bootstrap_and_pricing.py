import numpy as np

from src.bootstrap import bootstrap_zero_curve
from src.cir_model import cir_zero_coupon_bond_price, cir_zero_coupon_yield
from src.vasicek_model import vasicek_zero_coupon_bond_price, vasicek_zero_coupon_yield


def test_bootstrap_zero_curve_returns_positive_rates() -> None:
    maturities = np.array([0.25, 0.5, 1.0, 2.0, 5.0])
    par_yields = np.array([0.035, 0.038, 0.042, 0.046, 0.048])
    zero_rates, discount_factors = bootstrap_zero_curve(par_yields, maturities)
    assert zero_rates.shape == maturities.shape
    assert discount_factors.shape == maturities.shape
    assert np.all(zero_rates > 0.0)
    assert np.all(discount_factors > 0.0)
    assert np.all(np.diff(zero_rates) >= -0.02)


def test_cir_pricing_returns_reasonable_values() -> None:
    maturities = np.array([0.5, 1.0, 2.0, 5.0])
    prices = cir_zero_coupon_bond_price(0.5, 0.04, 0.1, 0.03, maturities)
    yields = cir_zero_coupon_yield(0.5, 0.04, 0.1, 0.03, maturities)
    assert prices.shape == maturities.shape
    assert yields.shape == maturities.shape
    assert np.all(prices > 0.0)
    assert np.all(yields > 0.0)


def test_vasicek_pricing_returns_reasonable_values() -> None:
    maturities = np.array([0.5, 1.0, 2.0, 5.0])
    prices = vasicek_zero_coupon_bond_price(0.3, 0.04, 0.02, 0.03, maturities)
    yields = vasicek_zero_coupon_yield(0.3, 0.04, 0.02, 0.03, maturities)
    assert prices.shape == maturities.shape
    assert yields.shape == maturities.shape
    assert np.all(prices > 0.0)
    assert np.all(yields > 0.0)
