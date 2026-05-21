"""Benchmark Monte Carlo accuracy / cost with and without variance reduction.

For a range of path counts we price the ATM 1y European call three ways
(plain, antithetic only, antithetic + control variate) and record:

* wall-clock runtime,
* Monte Carlo standard error,
* the **variance-reduction ratio** = Var(plain) / Var(reduced) at equal paths,
  which is the multiplicative speed-up in *effective sample size* the technique
  buys you (a ratio of 10x means you'd need ~10x more plain paths to match it).

Results are written to ``data/benchmark.csv`` and printed as a Markdown table
ready to paste into the README.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from options_pricer import BlackScholesInputs, bs_price, OptionType  # noqa: E402
from options_pricer import MonteCarloEngine, MonteCarloConfig  # noqa: E402
from options_pricer.payoffs import EuropeanPayoff  # noqa: E402

MARKET = BlackScholesInputs(spot=100, strike=100, maturity=1.0, rate=0.03, volatility=0.20)
PAYOFF = EuropeanPayoff(strike=100, option_type=OptionType.CALL)
ANALYTICAL = float(bs_price(MARKET, OptionType.CALL))


def _time_price(cfg: MonteCarloConfig) -> tuple[float, float, float]:
    """Return (price, standard_error, runtime_seconds) for one configuration."""
    start = time.perf_counter()
    result = MonteCarloEngine(MARKET, cfg).price(PAYOFF)
    elapsed = time.perf_counter() - start
    return result.price, result.std_error, elapsed


def run() -> pd.DataFrame:
    counts = [1_000, 10_000, 100_000, 500_000]
    rows = []
    for n in counts:
        _, se_plain, t_plain = _time_price(
            MonteCarloConfig(n, antithetic=False, control_variate=False, seed=1)
        )
        price_red, se_red, t_red = _time_price(
            MonteCarloConfig(n, antithetic=True, control_variate=True, seed=1)
        )
        rows.append(
            {
                "paths": n,
                "plain_se": se_plain,
                "reduced_se": se_red,
                "var_reduction_ratio": (se_plain / se_red) ** 2,
                "reduced_price": price_red,
                "abs_error_vs_bs": abs(price_red - ANALYTICAL),
                "plain_runtime_s": t_plain,
                "reduced_runtime_s": t_red,
            }
        )
    df = pd.DataFrame(rows)
    out = ROOT / "data" / "benchmark.csv"
    df.to_csv(out, index=False)
    print(f"Black-Scholes reference price: {ANALYTICAL:.4f}\n")
    _print_markdown(df)
    print(f"\nSaved {out.relative_to(ROOT)}")
    return df


def _print_markdown(df: pd.DataFrame) -> None:
    header = (
        "| Paths | Plain SE | Reduced SE | Variance-reduction ratio | "
        "Reduced price | Abs. error vs BS | Plain runtime | Reduced runtime |"
    )
    sep = "|---|---|---|---|---|---|---|---|"
    print(header)
    print(sep)
    for _, r in df.iterrows():
        print(
            f"| {int(r.paths):,} | {r.plain_se:.4f} | {r.reduced_se:.4f} | "
            f"{r.var_reduction_ratio:.1f}x | {r.reduced_price:.4f} | "
            f"{r.abs_error_vs_bs:.4f} | {r.plain_runtime_s*1000:.0f} ms | "
            f"{r.reduced_runtime_s*1000:.0f} ms |"
        )


if __name__ == "__main__":
    run()
