"""Unit tests: analytical identities and Monte Carlo / Black-Scholes agreement.

Run with ``pytest`` from the repository root.  These tests double as a
specification of the expected behaviour and guard against regressions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from options_pricer.black_scholes import (  # noqa: E402
    BlackScholesInputs,
    OptionType,
    bs_price,
    bs_greeks,
    put_call_parity_check,
)
from options_pricer.monte_carlo import MonteCarloConfig, MonteCarloEngine  # noqa: E402
from options_pricer.payoffs import (  # noqa: E402
    EuropeanPayoff,
    DigitalPayoff,
    BarrierPayoff,
    BarrierType,
)
from options_pricer.implied_vol import implied_volatility  # noqa: E402


MARKET = BlackScholesInputs(spot=100.0, strike=100.0, maturity=1.0, rate=0.03, volatility=0.2)


def test_put_call_parity() -> None:
    assert put_call_parity_check(MARKET)


def test_known_atm_call_value() -> None:
    # Hull textbook-style benchmark; ATM 1y call ~ 9.41 for these inputs.
    price = float(bs_price(MARKET, OptionType.CALL))
    assert price == pytest.approx(9.413, abs=1e-2)


def test_delta_bounds() -> None:
    call_delta = float(bs_greeks(MARKET, OptionType.CALL)["delta"])
    put_delta = float(bs_greeks(MARKET, OptionType.PUT)["delta"])
    assert 0.0 < call_delta < 1.0
    assert -1.0 < put_delta < 0.0
    # delta_call - delta_put = e^{-qT} = 1 with no dividends.
    assert call_delta - put_delta == pytest.approx(1.0, abs=1e-9)


def test_implied_vol_roundtrip() -> None:
    target_vol = 0.27
    inputs = BlackScholesInputs(100, 110, 0.5, 0.02, target_vol)
    price = float(bs_price(inputs, OptionType.CALL))
    iv = implied_volatility(price, 100, 110, 0.5, 0.02, OptionType.CALL)
    assert iv == pytest.approx(target_vol, abs=1e-6)


def test_mc_matches_black_scholes() -> None:
    engine = MonteCarloEngine(
        MARKET, MonteCarloConfig(n_paths=200_000, n_steps=1, antithetic=True, control_variate=True)
    )
    result = engine.price(EuropeanPayoff(strike=100, option_type=OptionType.CALL))
    analytical = float(bs_price(MARKET, OptionType.CALL))
    # With antithetic + control variate the estimator should be very tight.
    lo, hi = result.confidence_interval_95
    assert lo <= analytical <= hi


def test_variance_reduction_lowers_std_error() -> None:
    cfg_plain = MonteCarloConfig(n_paths=50_000, antithetic=False, control_variate=False)
    cfg_reduced = MonteCarloConfig(n_paths=50_000, antithetic=True, control_variate=True)
    payoff = EuropeanPayoff(strike=100, option_type=OptionType.CALL)
    se_plain = MonteCarloEngine(MARKET, cfg_plain).price(payoff).std_error
    se_reduced = MonteCarloEngine(MARKET, cfg_reduced).price(payoff).std_error
    assert se_reduced < se_plain


def test_digital_within_unit_bounds() -> None:
    engine = MonteCarloEngine(MARKET, MonteCarloConfig(n_paths=100_000))
    result = engine.price(DigitalPayoff(strike=100, cash=1.0, option_type=OptionType.CALL))
    assert 0.0 <= result.price <= 1.0


# --------------------------------------------------------------------------- #
# Edge cases and boundary behaviour
# --------------------------------------------------------------------------- #
def test_near_expiry_converges_to_intrinsic() -> None:
    """As T -> 0 the option value collapses to its intrinsic value."""
    itm = BlackScholesInputs(spot=110, strike=100, maturity=1e-6, rate=0.03, volatility=0.2)
    otm = BlackScholesInputs(spot=90, strike=100, maturity=1e-6, rate=0.03, volatility=0.2)
    assert float(bs_price(itm, OptionType.CALL)) == pytest.approx(10.0, abs=1e-3)
    assert float(bs_price(otm, OptionType.CALL)) == pytest.approx(0.0, abs=1e-3)


def test_zero_volatility_is_discounted_forward_intrinsic() -> None:
    """With sigma = 0 the price is the discounted intrinsic of the forward.

    call = e^{-rT} * max(F - K, 0) with F = S e^{(r-q)T}.
    """
    s, k, t, r = 105.0, 100.0, 1.0, 0.03
    inputs = BlackScholesInputs(s, k, t, r, volatility=1e-9)
    forward = s * np.exp(r * t)
    expected = np.exp(-r * t) * max(forward - k, 0.0)
    assert float(bs_price(inputs, OptionType.CALL)) == pytest.approx(expected, abs=1e-4)


def test_implied_vol_returns_nan_below_intrinsic() -> None:
    """A price below the no-arbitrage floor has no implied vol (returns NaN)."""
    # Intrinsic of a 1y call with S=100, K=80 is ~ S - K e^{-rT} ~ 22.4; quote 5 is impossible.
    iv = implied_volatility(5.0, spot=100, strike=80, maturity=1.0, rate=0.03)
    assert np.isnan(iv)


def test_implied_vol_returns_nan_above_spot_for_call() -> None:
    """A call cannot be worth more than the underlying; such a quote has no IV."""
    iv = implied_volatility(150.0, spot=100, strike=100, maturity=1.0, rate=0.03)
    assert np.isnan(iv)


def test_barrier_in_out_parity() -> None:
    """Knock-in + knock-out = vanilla, path by path (complementary survival).

    Pricing both barriers on the *same* simulated paths must reproduce the
    vanilla European price exactly (up to floating point), because every path
    either breaches the barrier (knock-in) or does not (knock-out).
    """
    market = BlackScholesInputs(100, 100, 1.0, 0.03, 0.25)
    cfg = MonteCarloConfig(n_paths=50_000, n_steps=100, antithetic=True, seed=123)
    barrier, strike = 120.0, 100.0

    # A fresh engine re-seeds its RNG, so each of the three prices is computed
    # on the *same* path set -- exactly what makes the parity hold to machine
    # precision rather than only within Monte Carlo noise.
    ki = MonteCarloEngine(market, cfg).price(
        BarrierPayoff(strike, barrier, BarrierType.UP_AND_IN, OptionType.CALL)
    ).price
    ko = MonteCarloEngine(market, cfg).price(
        BarrierPayoff(strike, barrier, BarrierType.UP_AND_OUT, OptionType.CALL)
    ).price
    vanilla = MonteCarloEngine(market, cfg).price(
        EuropeanPayoff(strike, OptionType.CALL)
    ).price
    assert (ki + ko) == pytest.approx(vanilla, abs=1e-9)


def test_greeks_signs_for_long_call() -> None:
    """A long call has positive gamma and vega, and (typically) negative theta."""
    greeks = bs_greeks(MARKET, OptionType.CALL)
    assert float(greeks["gamma"]) > 0
    assert float(greeks["vega"]) > 0
    assert float(greeks["theta"]) < 0
