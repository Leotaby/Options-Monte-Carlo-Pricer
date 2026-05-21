"""
options_pricer
==============

A compact, production-style toolkit for pricing equity options and analysing
their risk sensitivities.

Modules
-------
black_scholes : Closed-form European pricing and analytical Greeks.
monte_carlo   : Geometric Brownian Motion path simulation with variance
                reduction (antithetic variates, control variates).
payoffs       : Payoff functions for European, Asian, Barrier and Digital
                options used by the Monte Carlo engine.
implied_vol   : Implied-volatility root finding and volatility surface
                construction / interpolation.
visualization : Matplotlib helpers for Greeks, smiles/skews and surfaces.
utils         : Logging configuration and small numerical helpers.

The package is intentionally dependency-light (numpy / scipy / pandas /
matplotlib) so that it is trivial to run on any machine or in CI.
"""

from __future__ import annotations

from .black_scholes import (
    BlackScholesInputs,
    bs_price,
    bs_greeks,
    OptionType,
)
from .monte_carlo import (
    MonteCarloConfig,
    MonteCarloEngine,
    MonteCarloResult,
)
from .implied_vol import implied_volatility, VolSurface

__all__ = [
    "BlackScholesInputs",
    "bs_price",
    "bs_greeks",
    "OptionType",
    "MonteCarloConfig",
    "MonteCarloEngine",
    "MonteCarloResult",
    "implied_volatility",
    "VolSurface",
]

__version__ = "0.1.0"
