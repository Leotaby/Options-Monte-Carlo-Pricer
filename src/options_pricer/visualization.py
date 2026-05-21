"""Matplotlib plotting helpers.

All functions accept an optional ``save_path`` and return the Matplotlib
``Figure`` so they compose cleanly inside notebooks and scripts.  A single
house style is applied here so every chart in the repo looks consistent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import matplotlib.pyplot as plt

from .black_scholes import BlackScholesInputs, OptionType, bs_greeks
from .implied_vol import VolSurface

_STYLE = {
    "figure.figsize": (9, 5.5),
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
}


def _apply_style() -> None:
    plt.rcParams.update(_STYLE)


def _save(fig: plt.Figure, save_path: Optional[str]) -> None:
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=140, bbox_inches="tight")


def plot_greeks_vs_spot(
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    spot_range: Optional[Iterable[float]] = None,
    option_type: OptionType = OptionType.CALL,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot delta, gamma, vega and theta as a function of the underlying."""
    _apply_style()
    spots = np.asarray(spot_range if spot_range is not None else np.linspace(0.5 * strike, 1.5 * strike, 200))
    inputs = BlackScholesInputs(spots, strike, maturity, rate, volatility)
    greeks = bs_greeks(inputs, option_type)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [("delta", "Delta"), ("gamma", "Gamma"), ("vega", "Vega (per vol pt)"), ("theta", "Theta (per day)")]
    for ax, (key, title) in zip(axes.ravel(), panels):
        ax.plot(spots, greeks[key], color="#1f4e79", lw=2)
        ax.axvline(strike, color="grey", ls="--", lw=1, alpha=0.7, label="Strike")
        ax.set_title(title)
        ax.set_xlabel("Spot")
        ax.legend(loc="best", fontsize=9)
    fig.suptitle(
        f"{option_type.value.title()} Greeks vs Spot  (K={strike}, T={maturity}y, σ={volatility:.0%})",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, save_path)
    return fig


def plot_volatility_smile(
    surface: VolSurface,
    maturities: Optional[Iterable[float]] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Overlay implied-vol smiles for one or more maturity slices."""
    _apply_style()
    if surface.table is None:
        raise RuntimeError("Fit the surface before plotting its smile.")
    maturities = list(maturities) if maturities is not None else sorted(surface.table["maturity"].unique())

    fig, ax = plt.subplots()
    for t in maturities:
        smile = surface.smile(t)
        ax.plot(smile["strike"], 100 * smile["implied_vol"], marker="o", ms=4, label=f"T = {t:.2f}y")
    ax.axvline(surface.spot, color="grey", ls="--", lw=1, alpha=0.7, label="Spot (ATM)")
    ax.set_xlabel("Strike")
    ax.set_ylabel("Implied volatility (%)")
    ax.set_title("Implied Volatility Smile / Skew")
    ax.legend(title="Maturity")
    _save(fig, save_path)
    return fig


def plot_vol_surface(surface: VolSurface, save_path: Optional[str] = None) -> plt.Figure:
    """Render the implied-vol surface as a 3-D wireframe / surface plot."""
    _apply_style()
    kk, tt, vv = surface.grid()
    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(kk, tt, 100 * vv, cmap="viridis", linewidth=0, antialiased=True, alpha=0.9)
    ax.set_xlabel("Strike")
    ax.set_ylabel("Maturity (y)")
    ax.set_zlabel("Implied vol (%)")
    ax.set_title("Implied Volatility Surface")
    ax.view_init(elev=22, azim=-128)
    fig.colorbar(surf, shrink=0.5, aspect=12, pad=0.1, label="Implied vol (%)")
    _save(fig, save_path)
    return fig


def plot_mc_convergence(
    path_counts: np.ndarray,
    estimates_plain: np.ndarray,
    estimates_reduced: np.ndarray,
    analytical: float,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Compare Monte Carlo convergence with and without variance reduction."""
    _apply_style()
    fig, ax = plt.subplots()
    ax.plot(path_counts, estimates_plain, marker="o", ms=4, label="Plain MC", color="#c0504d")
    ax.plot(path_counts, estimates_reduced, marker="s", ms=4, label="Antithetic + control", color="#1f4e79")
    ax.axhline(analytical, color="black", ls="--", lw=1.5, label=f"Black-Scholes = {analytical:.4f}")
    ax.set_xscale("log")
    ax.set_xlabel("Number of paths (log scale)")
    ax.set_ylabel("Estimated price")
    ax.set_title("Monte Carlo Convergence: Variance Reduction")
    ax.legend()
    _save(fig, save_path)
    return fig
