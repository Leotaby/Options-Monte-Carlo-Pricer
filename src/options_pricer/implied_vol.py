"""Implied volatility root finding and volatility surface construction.

Implied volatility is the single most-quoted number on an options desk: it is
the volatility that, fed into Black-Scholes, reproduces an observed market
price.  Inverting the (monotone-in-vol) pricing function is a 1-D root-finding
problem; Brent's method is robust and bracket-safe, so we use it as the primary
solver with a vega-based Newton step as a fast warm path.

The :class:`VolSurface` class ingests a market option chain, backs out implied
vols per (strike, maturity), and exposes a smooth interpolant for plotting the
smile/skew and the full implied-volatility surface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .black_scholes import BlackScholesInputs, OptionType, bs_price, bs_greeks
from .utils import get_logger

logger = get_logger(__name__)


def implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: OptionType = OptionType.CALL,
    dividend_yield: float = 0.0,
    vol_bounds: tuple[float, float] = (1e-4, 5.0),
) -> float:
    """Back out Black-Scholes implied volatility from a market price.

    Parameters
    ----------
    market_price:
        Observed option price.
    spot, strike, maturity, rate, dividend_yield:
        Standard Black-Scholes inputs.
    option_type:
        Call or put.
    vol_bounds:
        Search bracket for the volatility root.

    Returns
    -------
    float
        Implied volatility, or ``nan`` if the price is outside no-arbitrage
        bounds (in which case no root exists).
    """

    def objective(vol: float) -> float:
        inputs = BlackScholesInputs(spot, strike, maturity, rate, vol, dividend_yield)
        return float(bs_price(inputs, option_type)) - market_price

    low, high = vol_bounds
    f_low, f_high = objective(low), objective(high)
    if f_low * f_high > 0:
        # Price violates arbitrage bounds for the given bracket -> no root.
        logger.debug(
            "No IV root for K=%.2f T=%.3f price=%.4f (bracket f=%.4f,%.4f)",
            strike,
            maturity,
            market_price,
            f_low,
            f_high,
        )
        return float("nan")
    return float(brentq(objective, low, high, xtol=1e-8, maxiter=200))


@dataclass
class VolSurface:
    """Implied-volatility surface built from a market option chain.

    The expected input is a tidy DataFrame with columns:
    ``strike``, ``maturity``, ``price``, ``option_type`` (``call``/``put``).
    """

    spot: float
    rate: float
    dividend_yield: float = 0.0
    table: Optional[pd.DataFrame] = None

    def fit(self, chain: pd.DataFrame) -> "VolSurface":
        """Compute implied vols for every row of the option chain."""
        required = {"strike", "maturity", "price", "option_type"}
        missing = required - set(chain.columns)
        if missing:
            raise ValueError(f"Option chain missing columns: {sorted(missing)}")

        records = []
        for _, row in chain.iterrows():
            iv = implied_volatility(
                market_price=float(row["price"]),
                spot=self.spot,
                strike=float(row["strike"]),
                maturity=float(row["maturity"]),
                rate=self.rate,
                option_type=OptionType(row["option_type"]),
                dividend_yield=self.dividend_yield,
            )
            records.append(
                {
                    "strike": float(row["strike"]),
                    "maturity": float(row["maturity"]),
                    "moneyness": float(row["strike"]) / self.spot,
                    "log_moneyness": float(np.log(float(row["strike"]) / self.spot)),
                    "implied_vol": iv,
                }
            )
        self.table = pd.DataFrame.from_records(records).dropna(subset=["implied_vol"])
        logger.info(
            "Fitted vol surface: %d valid points across %d maturities",
            len(self.table),
            self.table["maturity"].nunique(),
        )
        return self

    def smile(self, maturity: float) -> pd.DataFrame:
        """Return the implied-vol smile (vs strike) for one maturity slice."""
        if self.table is None:
            raise RuntimeError("Call .fit() before requesting a smile.")
        slice_ = self.table[np.isclose(self.table["maturity"], maturity)]
        return slice_.sort_values("strike").reset_index(drop=True)

    def grid(self, n_strike: int = 40, n_maturity: int = 20) -> tuple[np.ndarray, ...]:
        """Interpolate the surface onto a regular grid for 3-D plotting.

        Uses :func:`scipy.interpolate.griddata` with linear interpolation and a
        nearest-neighbour fallback so the returned ``Z`` grid has no holes.
        """
        from scipy.interpolate import griddata

        if self.table is None:
            raise RuntimeError("Call .fit() before building a grid.")

        k = self.table["strike"].to_numpy()
        t = self.table["maturity"].to_numpy()
        v = self.table["implied_vol"].to_numpy()

        ki = np.linspace(k.min(), k.max(), n_strike)
        ti = np.linspace(t.min(), t.max(), n_maturity)
        kk, tt = np.meshgrid(ki, ti)

        vv = griddata((k, t), v, (kk, tt), method="linear")
        holes = np.isnan(vv)
        if holes.any():
            vv[holes] = griddata((k, t), v, (kk[holes], tt[holes]), method="nearest")
        return kk, tt, vv
