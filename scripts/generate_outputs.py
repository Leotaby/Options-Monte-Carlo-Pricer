"""Reproduce every figure and the sample dataset used in the README.

Running ``python scripts/generate_outputs.py`` will:

1. Synthesise a realistic option chain with a volatility skew and save it to
   ``data/sample_option_chain.csv``.
2. Fit an implied-volatility surface and render the smile and 3-D surface.
3. Plot the full Greek profile for a vanilla call.
4. Benchmark Monte Carlo convergence (plain vs variance-reduced) against the
   analytical Black-Scholes price.
5. Price the exotic book (European, Asian, Barrier, Digital) and print a table.

All images are written to ``images/``.  The script is deterministic (fixed
seeds) so the committed figures are exactly reproducible.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from options_pricer.black_scholes import BlackScholesInputs, OptionType, bs_price  # noqa: E402
from options_pricer.monte_carlo import MonteCarloConfig, MonteCarloEngine  # noqa: E402
from options_pricer.payoffs import (  # noqa: E402
    AsianPayoff,
    BarrierPayoff,
    BarrierType,
    DigitalPayoff,
    EuropeanPayoff,
)
from options_pricer.implied_vol import VolSurface  # noqa: E402
from options_pricer import visualization as viz  # noqa: E402
from options_pricer.utils import get_logger  # noqa: E402

logger = get_logger("generate_outputs")

IMAGES = ROOT / "images"
DATA = ROOT / "data"
SPOT, RATE, DIV = 100.0, 0.03, 0.0


def synthesize_option_chain() -> pd.DataFrame:
    """Build a synthetic option chain exhibiting a realistic equity vol skew.

    We model implied vol as a function of log-moneyness and maturity (a
    downward equity skew that flattens with maturity), then convert each vol to
    a Black-Scholes price.  This emulates a market-data snapshot a desk would
    receive, while remaining fully reproducible offline.
    """
    rng = np.random.default_rng(7)
    strikes = np.arange(70, 131, 5, dtype=float)
    maturities = np.array([0.08, 0.25, 0.5, 1.0, 2.0])

    rows = []
    for t in maturities:
        for k in strikes:
            log_m = np.log(k / SPOT)
            # Skew: higher vol for low strikes, term structure flattens skew.
            base = 0.20 + 0.03 * np.sqrt(t)
            skew = -0.35 * log_m / (1 + 2 * t)
            curvature = 0.6 * log_m**2
            iv_true = base + skew + curvature
            iv_true = float(np.clip(iv_true + rng.normal(0, 0.002), 0.05, 1.5))
            opt_type = OptionType.CALL if k >= SPOT else OptionType.PUT
            price = float(
                bs_price(BlackScholesInputs(SPOT, k, t, RATE, iv_true, DIV), opt_type)
            )
            # Drop sub-tick quotes (deep-OTM, short-dated): in practice these
            # prices are below the minimum tick and their implied vols are
            # unreliable, so a desk would discard them from the surface fit.
            if price < 0.05:
                continue
            rows.append(
                {
                    "strike": k,
                    "maturity": round(float(t), 4),
                    "option_type": opt_type.value,
                    "price": round(price, 6),
                    "true_iv": round(iv_true, 4),
                }
            )
    chain = pd.DataFrame(rows)
    DATA.mkdir(parents=True, exist_ok=True)
    chain.to_csv(DATA / "sample_option_chain.csv", index=False)
    logger.info("Wrote %d option-chain rows to data/sample_option_chain.csv", len(chain))
    return chain


def build_surface_plots(chain: pd.DataFrame) -> None:
    surface = VolSurface(spot=SPOT, rate=RATE, dividend_yield=DIV).fit(chain)
    viz.plot_volatility_smile(
        surface, maturities=[0.08, 0.5, 1.0, 2.0], save_path=str(IMAGES / "vol_smile.png")
    )
    viz.plot_vol_surface(surface, save_path=str(IMAGES / "vol_surface.png"))
    logger.info("Saved vol_smile.png and vol_surface.png")


def build_greek_plots() -> None:
    viz.plot_greeks_vs_spot(
        strike=100, maturity=0.5, rate=RATE, volatility=0.25,
        option_type=OptionType.CALL, save_path=str(IMAGES / "greeks_vs_spot.png"),
    )
    logger.info("Saved greeks_vs_spot.png")


def build_convergence_plot() -> None:
    market = BlackScholesInputs(SPOT, 100, 1.0, RATE, 0.2, DIV)
    analytical = float(bs_price(market, OptionType.CALL))
    payoff = EuropeanPayoff(strike=100, option_type=OptionType.CALL)

    counts = np.array([500, 1_000, 5_000, 10_000, 50_000, 100_000, 250_000])
    plain, reduced = [], []
    for n in counts:
        plain.append(
            MonteCarloEngine(market, MonteCarloConfig(int(n), antithetic=False, control_variate=False)).price(payoff).price
        )
        reduced.append(
            MonteCarloEngine(market, MonteCarloConfig(int(n), antithetic=True, control_variate=True)).price(payoff).price
        )
    viz.plot_mc_convergence(
        counts, np.array(plain), np.array(reduced), analytical,
        save_path=str(IMAGES / "mc_convergence.png"),
    )
    logger.info("Saved mc_convergence.png")


def price_exotic_book() -> pd.DataFrame:
    """Price the full exotic book and report price + 95% CI half-width."""
    market = BlackScholesInputs(SPOT, 100, 1.0, RATE, 0.2, DIV)
    # 100k paths (200k after antithetic) on a daily-ish 126-step grid keeps the
    # path matrix well under memory limits while staying accurate for the
    # path-dependent (Asian / Barrier) members of the book.
    cfg = MonteCarloConfig(n_paths=100_000, n_steps=126, antithetic=True)
    engine = MonteCarloEngine(market, cfg)

    book = {
        "European call": EuropeanPayoff(100, OptionType.CALL),
        "European put": EuropeanPayoff(100, OptionType.PUT),
        "Asian call (avg)": AsianPayoff(100, OptionType.CALL),
        "Up-and-out call (B=130)": BarrierPayoff(100, 130, BarrierType.UP_AND_OUT, OptionType.CALL),
        "Down-and-in put (B=80)": BarrierPayoff(100, 80, BarrierType.DOWN_AND_IN, OptionType.PUT),
        "Digital call (cash=1)": DigitalPayoff(100, 1.0, OptionType.CALL),
    }
    rows = []
    for name, payoff in book.items():
        res = engine.price(payoff)
        rows.append(
            {"instrument": name, "mc_price": round(res.price, 4), "ci95_halfwidth": round(1.96 * res.std_error, 4)}
        )
    table = pd.DataFrame(rows)
    table.to_csv(DATA / "exotic_book_prices.csv", index=False)
    logger.info("Exotic book priced:\n%s", table.to_string(index=False))
    return table


def main() -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    chain = synthesize_option_chain()
    build_surface_plots(chain)
    build_greek_plots()
    build_convergence_plot()
    price_exotic_book()
    logger.info("All outputs generated under images/ and data/.")


if __name__ == "__main__":
    main()
