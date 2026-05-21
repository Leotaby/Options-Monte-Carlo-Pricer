"""Closed-form Black-Scholes-Merton pricing and analytical Greeks.

The Black-Scholes model assumes the underlying follows a geometric Brownian
motion with constant volatility and risk-free rate, and that the option is
European (exercisable only at maturity).  Despite its simplifying assumptions
it remains the lingua franca of options desks: it converts a quoted price into
an implied volatility and provides analytical risk sensitivities (Greeks) that
are exact, fast, and ideal as a benchmark for the Monte Carlo engine.

All functions are vectorised over the strike / spot / vol inputs so that an
entire option chain can be priced in a single call.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict

import numpy as np
from scipy.stats import norm


class OptionType(str, Enum):
    """Enumeration of supported vanilla option types."""

    CALL = "call"
    PUT = "put"


@dataclass(frozen=True)
class BlackScholesInputs:
    """Container for Black-Scholes parameters.

    Attributes
    ----------
    spot:
        Current underlying price ``S0``.
    strike:
        Option strike ``K``.
    maturity:
        Time to expiry in years ``T``.
    rate:
        Continuously-compounded risk-free rate ``r``.
    volatility:
        Annualised volatility ``sigma``.
    dividend_yield:
        Continuous dividend yield ``q`` (default 0).
    """

    spot: float
    strike: float
    maturity: float
    rate: float
    volatility: float
    dividend_yield: float = 0.0


def _d1_d2(args: BlackScholesInputs) -> tuple[np.ndarray, np.ndarray]:
    """Return the standard ``d1`` and ``d2`` terms.

    ``d1`` and ``d2`` are the building blocks of every Black-Scholes formula.
    A small floor on ``sigma * sqrt(T)`` avoids division-by-zero at expiry.
    """
    s = np.asarray(args.spot, dtype=float)
    k = np.asarray(args.strike, dtype=float)
    t = np.asarray(args.maturity, dtype=float)
    vol = np.asarray(args.volatility, dtype=float)

    vol_sqrt_t = np.maximum(vol * np.sqrt(t), 1e-12)
    d1 = (np.log(s / k) + (args.rate - args.dividend_yield + 0.5 * vol**2) * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2


def bs_price(args: BlackScholesInputs, option_type: OptionType = OptionType.CALL) -> np.ndarray:
    """Analytical Black-Scholes price for a European call or put.

    Parameters
    ----------
    args:
        Pricing inputs.
    option_type:
        :class:`OptionType.CALL` or :class:`OptionType.PUT`.

    Returns
    -------
    numpy.ndarray
        Option price(s), broadcast across any array-valued inputs.
    """
    d1, d2 = _d1_d2(args)
    s = np.asarray(args.spot, dtype=float)
    k = np.asarray(args.strike, dtype=float)
    disc = np.exp(-args.rate * np.asarray(args.maturity, dtype=float))
    div = np.exp(-args.dividend_yield * np.asarray(args.maturity, dtype=float))

    if option_type == OptionType.CALL:
        price = s * div * norm.cdf(d1) - k * disc * norm.cdf(d2)
    else:
        price = k * disc * norm.cdf(-d2) - s * div * norm.cdf(-d1)
    return price


def bs_greeks(
    args: BlackScholesInputs, option_type: OptionType = OptionType.CALL
) -> Dict[str, np.ndarray]:
    """Analytical first- and second-order Greeks.

    Returns a dictionary with ``delta``, ``gamma``, ``vega``, ``theta`` and
    ``rho``.  Conventions match what a trading desk expects:

    * ``vega``  is per 1 *percentage point* change in volatility (``/100``).
    * ``theta`` is per *calendar day* (``/365``).
    * ``rho``   is per 1 percentage point change in the rate (``/100``).

    These scalings make the numbers directly comparable to the bid/ask ticks a
    market maker reasons about, rather than the raw partial derivatives.
    """
    d1, d2 = _d1_d2(args)
    s = np.asarray(args.spot, dtype=float)
    k = np.asarray(args.strike, dtype=float)
    t = np.asarray(args.maturity, dtype=float)
    vol = np.asarray(args.volatility, dtype=float)
    disc = np.exp(-args.rate * t)
    div = np.exp(-args.dividend_yield * t)
    pdf_d1 = norm.pdf(d1)

    gamma = div * pdf_d1 / (s * np.maximum(vol * np.sqrt(t), 1e-12))
    vega = s * div * pdf_d1 * np.sqrt(t)

    if option_type == OptionType.CALL:
        delta = div * norm.cdf(d1)
        theta = (
            -s * div * pdf_d1 * vol / (2 * np.sqrt(t))
            - args.rate * k * disc * norm.cdf(d2)
            + args.dividend_yield * s * div * norm.cdf(d1)
        )
        rho = k * t * disc * norm.cdf(d2)
    else:
        delta = -div * norm.cdf(-d1)
        theta = (
            -s * div * pdf_d1 * vol / (2 * np.sqrt(t))
            + args.rate * k * disc * norm.cdf(-d2)
            - args.dividend_yield * s * div * norm.cdf(-d1)
        )
        rho = -k * t * disc * norm.cdf(-d2)

    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega / 100.0,      # per 1 vol point
        "theta": theta / 365.0,    # per calendar day
        "rho": rho / 100.0,        # per 1% rate move
    }


def put_call_parity_check(args: BlackScholesInputs, tol: float = 1e-9) -> bool:
    """Sanity check that call - put == discounted forward minus strike.

    Useful as a regression test: ``C - P = S e^{-qT} - K e^{-rT}``.
    """
    call = bs_price(args, OptionType.CALL)
    put = bs_price(args, OptionType.PUT)
    lhs = call - put
    rhs = args.spot * np.exp(-args.dividend_yield * args.maturity) - args.strike * np.exp(
        -args.rate * args.maturity
    )
    return bool(np.all(np.abs(lhs - rhs) < tol))
