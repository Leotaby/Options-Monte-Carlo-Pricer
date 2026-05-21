"""Monte Carlo option pricing engine with variance reduction.

The engine simulates Geometric Brownian Motion (GBM) paths under the
risk-neutral measure and prices any payoff in :mod:`options_pricer.payoffs`.

Two variance-reduction techniques are implemented because reducing estimator
variance for a *fixed* simulation budget is exactly the kind of practical
edge that matters on a derivatives desk:

* **Antithetic variates** -- for every Brownian increment ``Z`` we also use
  ``-Z``.  Because the payoff is monotone in the driving noise, the two
  estimates are negatively correlated and their average has lower variance.
* **Control variates** -- we exploit a correlated instrument whose expectation
  is known in closed form.  For European options the control is the discounted
  terminal price (a martingale, ``E[e^{-rT} S_T] = S_0 e^{-qT}``); the optimal
  control coefficient ``beta*`` is estimated by regression.

The discretisation is the exact GBM solution (log-Euler), which is unbiased for
GBM regardless of step size; the multi-step grid is retained so that
path-dependent payoffs (Asian, Barrier) can be evaluated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .black_scholes import BlackScholesInputs
from .utils import get_logger, standard_error

logger = get_logger(__name__)

Payoff = Callable[[np.ndarray], np.ndarray]


@dataclass
class MonteCarloConfig:
    """Configuration for a Monte Carlo pricing run.

    Attributes
    ----------
    n_paths:
        Number of simulated paths (before antithetic doubling).
    n_steps:
        Number of time steps on the simulation grid.  ``1`` is sufficient for
        path-independent European payoffs; use a finer grid for Asian/Barrier.
    antithetic:
        Enable antithetic variates.
    control_variate:
        Enable the discounted-terminal-price control variate.
    seed:
        RNG seed for reproducibility.
    """

    n_paths: int = 100_000
    n_steps: int = 1
    antithetic: bool = True
    control_variate: bool = False
    seed: Optional[int] = 42


@dataclass
class MonteCarloResult:
    """Result of a Monte Carlo pricing run."""

    price: float
    std_error: float
    n_paths: int
    config: MonteCarloConfig = field(repr=False)

    @property
    def confidence_interval_95(self) -> tuple[float, float]:
        """95% confidence interval for the price estimate."""
        half = 1.96 * self.std_error
        return (self.price - half, self.price + half)


class MonteCarloEngine:
    """Risk-neutral GBM Monte Carlo pricer."""

    def __init__(self, market: BlackScholesInputs, config: MonteCarloConfig | None = None) -> None:
        self.market = market
        self.config = config or MonteCarloConfig()
        self._rng = np.random.default_rng(self.config.seed)

    # ------------------------------------------------------------------ #
    # Path simulation
    # ------------------------------------------------------------------ #
    def simulate_paths(self) -> np.ndarray:
        """Simulate GBM price paths under the risk-neutral measure.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(n_paths_effective, n_steps + 1)`` where column 0
            is the initial spot.  When antithetic sampling is on, the effective
            path count is ``2 * n_paths``.
        """
        m = self.market
        cfg = self.config
        dt = m.maturity / cfg.n_steps
        drift = (m.rate - m.dividend_yield - 0.5 * m.volatility**2) * dt
        diffusion = m.volatility * np.sqrt(dt)

        z = self._rng.standard_normal((cfg.n_paths, cfg.n_steps))
        if cfg.antithetic:
            z = np.concatenate([z, -z], axis=0)

        log_increments = drift + diffusion * z
        log_paths = np.cumsum(log_increments, axis=1)
        paths = m.spot * np.exp(log_paths)

        # Prepend the initial spot so path-dependent payoffs see S0.
        s0_col = np.full((paths.shape[0], 1), m.spot)
        return np.concatenate([s0_col, paths], axis=1)

    # ------------------------------------------------------------------ #
    # Pricing
    # ------------------------------------------------------------------ #
    def price(self, payoff: Payoff) -> MonteCarloResult:
        """Price an arbitrary payoff, applying configured variance reduction."""
        m = self.market
        cfg = self.config
        disc = np.exp(-m.rate * m.maturity)

        paths = self.simulate_paths()
        discounted_payoff = disc * payoff(paths)

        if cfg.control_variate:
            discounted_payoff = self._apply_control_variate(paths, discounted_payoff)

        price = float(discounted_payoff.mean())
        se = standard_error(discounted_payoff)
        logger.info(
            "MC price=%.4f  se=%.4f  paths=%d  antithetic=%s  control=%s",
            price,
            se,
            discounted_payoff.size,
            cfg.antithetic,
            cfg.control_variate,
        )
        return MonteCarloResult(
            price=price, std_error=se, n_paths=discounted_payoff.size, config=cfg
        )

    def _apply_control_variate(
        self, paths: np.ndarray, discounted_payoff: np.ndarray
    ) -> np.ndarray:
        """Apply the discounted-terminal-price control variate.

        We regress the discounted payoff ``Y`` on the control
        ``X = e^{-rT} S_T`` (whose expectation ``S_0 e^{-qT}`` is known) and
        form ``Y - beta*(X - E[X])`` with the variance-minimising
        ``beta* = Cov(Y, X) / Var(X)``.
        """
        m = self.market
        disc = np.exp(-m.rate * m.maturity)
        control = disc * paths[:, -1]
        expected_control = m.spot * np.exp(-m.dividend_yield * m.maturity)

        cov = np.cov(discounted_payoff, control, ddof=1)
        beta = cov[0, 1] / cov[1, 1]
        return discounted_payoff - beta * (control - expected_control)
